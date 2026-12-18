import hashlib
from datetime import timedelta

from django.contrib.auth import get_user_model
from django.db import transaction
from django.db.models import Q
from django.utils import timezone
from oauth2_provider.exceptions import FatalClientError
from oauth2_provider.oauth2_validators import Grant, OAuth2Validator
from oauth2_provider.settings import oauth2_settings

from eventyay.api.models import OAuthAccessToken, OAuthApplication, OAuthRefreshToken


class Validator(OAuth2Validator):
    @transaction.atomic
    def save_authorization_code(self, client_id, code, request, *args, **kwargs):
        user = self.get_active_locked_user(getattr(getattr(request, 'user', None), 'pk', None))
        if user is None:
            raise FatalClientError('Inactive user.')
        request.user = user

        application = self.get_active_locked_application(request.client)
        if application is None:
            raise FatalClientError('Inactive application.')
        request.client = application

        if not getattr(request, 'organizers', None) and request.scopes != ['profile']:
            raise FatalClientError('No organizers selected.')

        expires = timezone.now() + timedelta(seconds=oauth2_settings.AUTHORIZATION_CODE_EXPIRE_SECONDS)
        g = Grant(
            application=request.client,
            user=request.user,
            code=code['code'],
            expires=expires,
            redirect_uri=request.redirect_uri,
            scope=' '.join(request.scopes),
        )
        g.save()
        if request.scopes != ['profile']:
            g.organizers.add(*request.organizers.all())

    def validate_code(self, client_id, code, client, request, *args, **kwargs):
        user_id = Grant.objects.filter(code=code, application=client).values_list('user_id', flat=True).first()
        if user_id is None:
            return False

        user = self.get_active_locked_user(user_id)
        if user is None:
            return False

        application = self.get_active_locked_application(client)
        if application is None:
            return False

        try:
            grant = Grant.objects.select_for_update().get(code=code, application=application, user=user)
        except Grant.DoesNotExist:
            return False

        if grant.is_expired():
            return False

        request.client = application
        request.scopes = grant.scope.split(' ')
        request.user = user
        request.organizers = grant.organizers.all()
        return True

    @staticmethod
    def get_active_locked_user(user_id):
        return (
            get_user_model()
            .objects.select_for_update(no_key=True)
            .filter(pk=user_id, is_active=True)
            .first()
        )

    @staticmethod
    def get_active_locked_application(client):
        if client is None or getattr(client, 'pk', None) is None:
            return None
        return (
            OAuthApplication.objects.select_for_update(no_key=True)
            .filter(pk=client.pk, active=True)
            .first()
        )

    def validate_bearer_token(self, token, scopes, request):
        if not super().validate_bearer_token(token, scopes, request):
            return False
        user = getattr(request, 'user', None)
        if (
            user is not None
            and getattr(user, 'pk', None) is not None
            and not get_user_model().objects.filter(pk=user.pk, is_active=True).exists()
        ):
            return False
        return True

    def validate_refresh_token(self, refresh_token, client, request, *args, **kwargs):
        if not super().validate_refresh_token(refresh_token, client, request, *args, **kwargs):
            return False
        refresh_token_instance = getattr(request, 'refresh_token_instance', None)
        if refresh_token_instance is None:
            return False

        user_id = refresh_token_instance.user_id
        user = self.get_active_locked_user(user_id) if user_id is not None else None
        if user_id is not None and user is None:
            return False

        application = self.get_active_locked_application(client)
        if application is None:
            return False

        locked_refresh_token = (
            OAuthRefreshToken.objects.select_for_update()
            .filter(
                pk=refresh_token_instance.pk,
                user_id=user_id,
                application=application,
            )
            .first()
        )
        if locked_refresh_token is None:
            return False

        if not super().validate_refresh_token(refresh_token, client, request, *args, **kwargs):
            return False

        if getattr(request, 'refresh_token_instance', None) is None:
            return False
        if request.refresh_token_instance.pk != locked_refresh_token.pk:
            return False

        request.client = application
        request.user = user
        return True

    @transaction.atomic
    def revoke_token(self, token, token_type_hint, request, *args, **kwargs):
        application = getattr(request, 'client', None)
        if token and application is not None and application.pk is not None:
            checksum = hashlib.sha256(token.encode('utf-8')).hexdigest()
            access_rows = list(
                OAuthAccessToken.objects.filter(
                    token_checksum=checksum,
                    application_id=application.pk,
                )
                .order_by('pk')
                .values('pk', 'user_id', 'source_refresh_token_id')
            )
            refresh_rows = list(
                OAuthRefreshToken.objects.filter(
                    token_checksum=checksum,
                    application_id=application.pk,
                )
                .order_by('pk')
                .values('pk', 'user_id')
            )
            access_ids = {row['pk'] for row in access_rows}
            source_refresh_ids = {
                row['source_refresh_token_id'] for row in access_rows if row['source_refresh_token_id'] is not None
            }
            related_refresh_rows = list(
                OAuthRefreshToken.objects.filter(application_id=application.pk)
                .filter(Q(access_token_id__in=access_ids) | Q(pk__in=source_refresh_ids))
                .order_by('pk')
                .values('pk', 'user_id')
            )
            all_refresh_rows = {row['pk']: row for row in refresh_rows + related_refresh_rows}
            if access_rows or all_refresh_rows:
                user_ids = sorted(
                    {
                        row['user_id']
                        for row in access_rows + list(all_refresh_rows.values())
                        if row['user_id'] is not None
                    }
                )
                _ = list(
                    get_user_model()
                    .objects.select_for_update(no_key=True)
                    .filter(pk__in=user_ids)
                    .order_by('pk')
                    .values_list('pk', flat=True)
                )
                application.__class__.objects.select_for_update(no_key=True).filter(pk=application.pk).first()

                refresh_ids = sorted(all_refresh_rows)
                refresh_tokens = OAuthRefreshToken.objects.filter(
                    pk__in=refresh_ids,
                    application_id=application.pk,
                )
                _ = list(refresh_tokens.select_for_update().order_by('pk').values_list('pk', flat=True))
                access_ids = list(
                    refresh_tokens.exclude(access_token_id__isnull=True).values_list('access_token_id', flat=True)
                )
                access_ids.extend(row['pk'] for row in access_rows)
                access_ids.extend(
                    OAuthAccessToken.objects.filter(source_refresh_token_id__in=refresh_ids).values_list(
                        'pk', flat=True
                    )
                )
                _ = list(
                    OAuthAccessToken.objects.select_for_update()
                    .filter(pk__in=set(access_ids))
                    .order_by('pk')
                    .values_list('pk', flat=True)
                )

        return super().revoke_token(token, token_type_hint, request, *args, **kwargs)

    def _create_access_token(self, expires, request, token, source_refresh_token=None):
        if (
            not getattr(request, 'organizers', None)
            and not getattr(source_refresh_token, 'access_token', None)
            and token['scope'] != 'profile'
        ):
            raise FatalClientError('No organizers selected.')
        if token['scope'] != 'profile':
            if hasattr(request, 'organizers'):
                orgs = list(request.organizers.all())
            else:
                orgs = list(source_refresh_token.access_token.organizers.all())
        access_token = super()._create_access_token(expires, request, token, source_refresh_token=None)
        if token['scope'] != 'profile':
            access_token.organizers.add(*orgs)
        return access_token
