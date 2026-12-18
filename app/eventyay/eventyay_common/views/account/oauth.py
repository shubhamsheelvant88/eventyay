import logging
from datetime import timedelta

from django import forms
from django.contrib import messages
from django.contrib.auth import get_user_model
from django.db import transaction
from django.http import HttpResponseRedirect
from django.utils.timezone import now
from django.urls import reverse_lazy
from django.utils.translation import gettext_lazy as _
from django.views.generic import ListView, DetailView
from django.shortcuts import redirect
from oauth2_provider.scopes import get_scopes_backend
from oauth2_provider.models import get_application_model
from oauth2_provider.views import (
    ApplicationDelete,
    ApplicationDetail,
    ApplicationList,
    ApplicationRegistration,
    ApplicationUpdate,
)
from oauth2_provider.generators import generate_client_secret

from eventyay.api.models import OAuthAccessToken, OAuthApplication, OAuthGrant, OAuthRefreshToken
from eventyay.control.signals import oauth_application_registered

from .common import AccountMenuMixIn


logger = logging.getLogger(__name__)


def revoke_authorized_application_credentials(user_id, application_id):
    with transaction.atomic():
        # Match token issuance's user, application, then credential lock order.
        user = get_user_model().objects.select_for_update(no_key=True).filter(pk=user_id).first()
        if user is None:
            return
        application = (
            OAuthApplication.objects.select_for_update(no_key=True)
            .filter(pk=application_id)
            .first()
        )
        if application is None:
            return

        access_tokens = OAuthAccessToken.objects.filter(user=user, application=application)
        refresh_tokens = OAuthRefreshToken.objects.filter(user=user, application=application)
        grants = OAuthGrant.objects.filter(user=user, application=application)

        _ = list(access_tokens.select_for_update().order_by('pk').values_list('pk', flat=True))
        _ = list(refresh_tokens.select_for_update().order_by('pk').values_list('pk', flat=True))
        _ = list(grants.select_for_update().order_by('pk').values_list('pk', flat=True))

        refresh_tokens.update(revoked=now(), access_token=None)
        access_tokens.delete()
        grants.delete()


class OAuthAuthorizedAppListView(AccountMenuMixIn, ListView):
    template_name = 'eventyay_common/account/authorized-apps.html'
    context_object_name = 'tokens'

    def get_queryset(self):
        return (
            OAuthAccessToken.objects.filter(user=self.request.user)
            .select_related('application')
            .prefetch_related('organizers')
        )

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        all_scopes = get_scopes_backend().get_all_scopes()
        for t in ctx['tokens']:
            t.scopes_descriptions = [all_scopes[scope] for scope in t.scopes]
        return ctx


class OAuthAuthorizedAppRevokeView(DetailView):
    template_name = 'eventyay_common/account/authorized-app-revoke.html'
    success_url = reverse_lazy('eventyay_common:account.oauth.authorized-apps')

    def get_queryset(self):
        return OAuthAccessToken.objects.filter(user=self.request.user)

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        ctx['application'] = self.get_object().application
        return ctx

    def post(self, request, *args, **kwargs):
        o = self.get_object()
        revoke_authorized_application_credentials(request.user.pk, o.application_id)

        messages.success(request, _('Access for the selected application has been revoked.'))
        return redirect(self.success_url)


class OAuthOwnAppListView(AccountMenuMixIn, ApplicationList):
    template_name = 'eventyay_common/account/own-apps.html'

    def get_queryset(self):
        return super().get_queryset().filter(active=True)


class OAuthApplicationRegistrationView(AccountMenuMixIn, ApplicationRegistration):
    template_name = 'eventyay_common/account/oauth-app-register.html'

    def get_form_class(self):
        return forms.modelform_factory(get_application_model(), fields=('name', 'redirect_uris'))

    def form_valid(self, form):
        form.instance.client_type = 'confidential'
        form.instance.authorization_grant_type = 'authorization-code'
        oauth_application_registered.send(sender=self.request, user=self.request.user, application=form.instance)
        response = super().form_valid(form)
        messages.success(self.request, _('The application has been registered.'))
        return response

    def form_invalid(self, form):
        messages.error(self.request, _('The application could not be registered. See below for details.'))
        return super().form_invalid(form)


class ApplicationUpdateForm(forms.ModelForm):
    class Meta:
        model = OAuthApplication
        fields = ('name', 'client_id', 'client_secret', 'redirect_uris')

    def clean_client_id(self):
        return self.instance.client_id

    def clean_client_secret(self):
        return self.instance.client_secret

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields['client_id'].widget.attrs['readonly'] = True
        self.fields['client_secret'].widget.attrs['readonly'] = True


class OAuthApplicationUpdateView(AccountMenuMixIn, ApplicationUpdate):
    template_name = 'eventyay_common/account/oauth-app-update.html'

    def get_form_class(self):
        return ApplicationUpdateForm

    def get_queryset(self):
        return super().get_queryset().filter(active=True)

    def form_valid(self, form):
        response = super().form_valid(form)
        messages.success(self.request, _('Your changes have been saved.'))
        return response

    def form_invalid(self, form):
        messages.error(self.request, _('Your changes could not be saved. See below for details.'))
        return super().form_invalid(form)


class OAuthApplicationRollView(ApplicationDetail):
    template_name = 'eventyay_common/account/oauth-app-rollkeys.html'

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        obj = self.get_object()
        confirm_message = _('Are you sure you want to generate a new client secret for the application {code}?')
        ctx['confirm_message'] = confirm_message.format(code=f'<strong>{obj}</strong>')
        return ctx

    def post(self, request, *args, **kwargs):
        self.object = self.get_object()
        self.object.client_secret = generate_client_secret()
        self.object.save()
        messages.success(request, _('A new client secret has been generated and is now effective.'))
        return HttpResponseRedirect(self.object.get_absolute_url())

    def get_queryset(self):
        return super().get_queryset().filter(active=True)


class OAuthApplicationDeleteView(ApplicationDelete):
    template_name = 'eventyay_common/account/oauth-app-delete.html'
    success_url = reverse_lazy('eventyay_common:account.oauth.own-apps')

    def get_queryset(self):
        return super().get_queryset().filter(active=True)

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        obj = self.get_object()
        confirm_message = _('Are you sure you want to delete the application {code} permanently?')
        ctx['confirm_message'] = confirm_message.format(code=f'<strong>{obj}</strong>')
        return ctx

    def form_valid(self, form):
        # DeleteView.post() calls form_valid(), not delete(), since Django 4.0.
        # Without this Django hard-deletes the app, which fails with ProtectedError
        # once a LogEntry references it.
        return self.delete(self.request, *self.args, **self.kwargs)

    def delete(self, request, *args, **kwargs):
        # The application row is kept, so its LogEntry references stay intact.
        self.object = self.get_object()
        revoked_at = now()
        with transaction.atomic():
            self.object = OAuthApplication.objects.select_for_update(no_key=True).get(pk=self.object.pk)
            # Revoke issued credentials so reactivating the application cannot restore them.
            # Locking the application first serializes token issuance with this revocation.
            access_tokens = OAuthAccessToken.objects.filter(application=self.object)
            access_tokens.filter(expires__gt=revoked_at).update(
                expires=revoked_at - timedelta(hours=1),
            )
            access_tokens.update(source_refresh_token=None)

            refresh_tokens = OAuthRefreshToken.objects.filter(application=self.object)
            refresh_tokens.filter(revoked__isnull=True).update(revoked=revoked_at)
            refresh_tokens.update(access_token=None)

            OAuthGrant.objects.filter(application=self.object).delete()
            self.object.active = False
            self.object.save(update_fields=['active'])
        messages.success(request, _('The application has been deleted.'))
        return HttpResponseRedirect(self.success_url)
