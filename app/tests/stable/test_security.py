"""
Regression tests for the OAuth / device-API / voucher security fixes in PR #8257.

These live under ``app/tests/stable/`` so they are collected by the CI test
run (see ``[tool.pytest.ini_options]`` in ``app/pyproject.toml`` and the path
instructions referenced by the automated reviews).

NOTE: this module is self-contained (it defines its own fixtures) because the
``organizer``/``event``/``subevent`` fixtures in ``app/tests/tickets/api/
conftest.py`` are directory-scoped and are not shared with ``app/tests/stable``.
"""

import base64
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Event as ThreadingEvent
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import quote

import pytest
from django.core.exceptions import ValidationError
from django.db import DatabaseError, close_old_connections, connection
from django.http import HttpResponse
from django.test import RequestFactory
from django.utils.crypto import get_random_string
from django.utils.timezone import now
from django_scopes import scope, scopes_disabled
from oauth2_provider.exceptions import FatalClientError
from oauth2_provider.oauth2_validators import OAuth2Validator
from oauth2_provider.views import TokenView as OAuthToolkitTokenView
from rest_framework.test import APIClient

from eventyay.api.auth.permission import (
    AnyAuthenticatedClientPermission,
    EventPermission,
    ProfilePermission,
)
from eventyay.api.models import OAuthAccessToken, OAuthApplication, OAuthGrant, OAuthRefreshToken
from eventyay.api.oauth import Validator
from eventyay.api.serializers.organizer import DeviceSerializer
from eventyay.api.views.oauth import TokenView
from eventyay.base.models import Device, Event, Organizer, Team, User
from eventyay.base.models.vouchers import Voucher
from eventyay.eventyay_common.views.account.oauth import OAuthApplicationDeleteView
from eventyay.control.views.users import UserAnonymizeView, UserEditView

REDIRECT_URI = 'https://pretalx.com'


@pytest.fixture
def client():
    return APIClient()


@pytest.fixture
def organizer():
    return Organizer.objects.create(name='Dummy', slug='dummy')


@pytest.fixture
def admin_team(organizer):
    return Team.objects.create(
        organizer=organizer,
        can_change_teams=True,
        name='Admin team',
        all_events=True,
        can_create_events=True,
    )


@pytest.fixture
def admin_user(admin_team):
    u = User.objects.create_user('dummy@dummy.dummy', 'dummy')
    admin_team.members.add(u)
    return u


@pytest.fixture
def application():
    secret = get_random_string(32)
    app = OAuthApplication.objects.create(
        name='pretalx',
        redirect_uris=REDIRECT_URI,
        client_type='confidential',
        client_secret=secret,
        authorization_grant_type='authorization-code',
    )
    return app, secret


def basic_auth(client_id, secret):
    return 'Basic ' + base64.b64encode(('%s:%s' % (client_id, secret)).encode()).decode()


def authorize_and_get_code(client, application, organizer, scope='read write'):
    """Run the consent flow and return the authorization code (a Grant row)."""
    app, secret = application
    client.login(email='dummy@dummy.dummy', password='dummy')
    resp = client.get(
        '/api/v1/oauth/authorize?client_id=%s&redirect_uri=%s&response_type=code' % (app.client_id, quote(REDIRECT_URI))
    )
    assert resp.status_code == 200
    resp = client.post(
        '/api/v1/oauth/authorize',
        data={
            'organizers': str(organizer.pk),
            'redirect_uri': REDIRECT_URI,
            'scope': scope,
            'client_id': app.client_id,
            'response_type': 'code',
            'allow': 'Authorize',
        },
    )
    assert resp.status_code == 302
    assert resp['Location'].startswith('https://pretalx.com?code=')
    code = resp['Location'].split('=')[1]
    client.logout()
    return code


def exchange_code(client, application, code):
    app, secret = application
    return client.post(
        '/api/v1/oauth/token',
        data={
            'code': code,
            'redirect_uri': REDIRECT_URI,
            'grant_type': 'authorization_code',
        },
        HTTP_AUTHORIZATION=basic_auth(app.client_id, secret),
    )


def wait_for_postgres_lock_wait(backend_pid, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with connection.cursor() as cursor:
            cursor.execute('SELECT wait_event_type FROM pg_stat_activity WHERE pid = %s', [backend_pid])
            row = cursor.fetchone()
        if row and row[0] == 'Lock':
            return
        time.sleep(0.01)
    pytest.fail(f'Backend {backend_pid} did not block on a PostgreSQL row lock')
# ---------------------------------------------------------------------------
# 1. Inactive users cannot exchange an authorization code for a token.
# ---------------------------------------------------------------------------
@pytest.mark.django_db
def test_inactive_user_cannot_exchange_authorization_code(client, admin_user, organizer, application):
    code = authorize_and_get_code(client, application, organizer)
    admin_user.is_active = False
    admin_user.save()

    resp = exchange_code(client, application, code)

    assert resp.status_code == 400
    assert 'access_token' not in json.loads(resp.content.decode())


@pytest.mark.django_db
def test_deactivated_user_refresh_token_stays_invalid_after_reactivation(client, admin_user, organizer, application):
    code = authorize_and_get_code(client, application, organizer)
    response = exchange_code(client, application, code)
    assert response.status_code == 200
    refresh_token = json.loads(response.content.decode())['refresh_token']

    app, secret = application
    response = client.post(
        '/api/v1/oauth/token',
        data={'refresh_token': refresh_token, 'grant_type': 'refresh_token'},
        HTTP_AUTHORIZATION=basic_auth(app.client_id, secret),
    )
    assert response.status_code == 200

    submit_user_edit(admin_user, ['is_active'], {'is_active': False})
    admin_user.is_active = True
    admin_user.save(update_fields=['is_active'])

    response = client.post(
        '/api/v1/oauth/token',
        data={'refresh_token': refresh_token, 'grant_type': 'refresh_token'},
        HTTP_AUTHORIZATION=basic_auth(app.client_id, secret),
    )
    assert response.status_code == 400


# ---------------------------------------------------------------------------
# 2. Inactive users cannot refresh an OAuth token.
# ---------------------------------------------------------------------------
@pytest.mark.django_db
def test_inactive_user_cannot_refresh_token(client, admin_user, organizer, application):
    code = authorize_and_get_code(client, application, organizer)
    resp = exchange_code(client, application, code)
    assert resp.status_code == 200
    refresh_token = json.loads(resp.content.decode())['refresh_token']

    admin_user.is_active = False
    admin_user.save()

    app, secret = application
    resp = client.post(
        '/api/v1/oauth/token',
        data={
            'refresh_token': refresh_token,
            'grant_type': 'refresh_token',
        },
        HTTP_AUTHORIZATION=basic_auth(app.client_id, secret),
    )

    assert resp.status_code == 400
    assert 'access_token' not in json.loads(resp.content.decode())


# ---------------------------------------------------------------------------
# 3. Inactive users cannot use previously issued credentials on protected APIs.
# ---------------------------------------------------------------------------
@pytest.mark.django_db
def test_inactive_user_cannot_use_existing_access_token(client, admin_user, organizer, application):
    code = authorize_and_get_code(client, application, organizer)
    resp = exchange_code(client, application, code)
    assert resp.status_code == 200
    access_token = json.loads(resp.content.decode())['access_token']

    # A previously valid token still works for an active user...
    resp = client.get('/api/v1/organizers/', HTTP_AUTHORIZATION='Bearer %s' % access_token)
    assert resp.status_code == 200

    # ...but is rejected once the account is deactivated.
    admin_user.is_active = False
    admin_user.save()
    resp = client.get('/api/v1/organizers/', HTTP_AUTHORIZATION='Bearer %s' % access_token)
    assert resp.status_code == 401


@pytest.mark.django_db(transaction=True)
def test_token_endpoint_wraps_token_issuance_in_transaction():
    transaction_states = []

    def record_transaction(view, request, *args, **kwargs):
        transaction_states.append(connection.in_atomic_block)
        return HttpResponse()

    with patch.object(OAuthToolkitTokenView, 'post', new=record_transaction):
        response = TokenView.as_view()(RequestFactory().post('/api/v1/oauth/token'))

    assert response.status_code == 200
    assert transaction_states == [True]


@pytest.mark.django_db
def test_authorization_code_cannot_be_saved_for_inactive_user(admin_user, application):
    app, _secret = application
    admin_user.is_active = False
    admin_user.save(update_fields=['is_active'])
    request = SimpleNamespace(
        user=admin_user,
        scopes=['profile'],
        client=app,
        redirect_uri=REDIRECT_URI,
    )

    with pytest.raises(FatalClientError):
        Validator().save_authorization_code(app.client_id, {'code': 'inactive-code'}, request)

    assert not OAuthGrant.objects.filter(code='inactive-code').exists()


@pytest.mark.django_db
@pytest.mark.parametrize(
    'permission_class',
    [EventPermission, ProfilePermission, AnyAuthenticatedClientPermission],
)
def test_oauth_permission_rejects_stale_active_user(permission_class, admin_user, application):
    app, _secret = application
    token = OAuthAccessToken.objects.create(
        user=admin_user,
        application=app,
        token='stale-user-token',
        expires=now() + timedelta(hours=1),
        scope='read write',
    )
    User.objects.filter(pk=admin_user.pk).update(is_active=False)
    request = RequestFactory().get('/')
    request.user = admin_user
    request.auth = token

    assert admin_user.is_active
    assert not permission_class().has_permission(request, SimpleNamespace())


@pytest.mark.django_db
def test_authorization_code_validation_rechecks_grant_after_user_lock(admin_user, application):
    app, _secret = application
    grant = OAuthGrant.objects.create(
        user=admin_user,
        application=app,
        code='grant-to-revoke',
        expires=now() + timedelta(minutes=1),
        redirect_uri=REDIRECT_URI,
        scope='read write',
    )
    validator = Validator()

    def remove_grant_before_lock(user_id):
        assert user_id == admin_user.pk
        grant.delete()
        return admin_user

    with patch.object(validator, 'get_active_locked_user', side_effect=remove_grant_before_lock):
        assert not validator.validate_code(app.client_id, grant.code, app, SimpleNamespace())


@pytest.mark.django_db
def test_refresh_validation_rechecks_revocation_after_user_lock(admin_user, application):
    app, _secret = application
    access = OAuthAccessToken.objects.create(
        user=admin_user,
        application=app,
        token='refresh-race-access',
        expires=now() + timedelta(hours=1),
        scope='read write',
    )
    refresh = OAuthRefreshToken.objects.create(
        user=admin_user,
        application=app,
        token='refresh-race-token',
        access_token=access,
        revoked=None,
    )
    validator = Validator()
    request = SimpleNamespace()
    validation_calls = 0

    def validate_refresh_token(validator, token, client, request, *args, **kwargs):
        nonlocal validation_calls
        validation_calls += 1
        if validation_calls > 1:
            return False
        request.user = admin_user
        request.refresh_token_instance = refresh
        return True

    def revoke_before_lock(user_id):
        assert user_id == admin_user.pk
        OAuthRefreshToken.objects.filter(pk=refresh.pk).update(revoked=now())
        return admin_user

    with (
        patch.object(OAuth2Validator, 'validate_refresh_token', new=validate_refresh_token),
        patch.object(validator, 'get_active_locked_user', side_effect=revoke_before_lock),
    ):
        assert not validator.validate_refresh_token(refresh.token, app, request)
    assert validation_calls == 2


@pytest.mark.django_db(transaction=True)
def test_deactivation_waits_for_inflight_code_exchange_and_revokes_issued_tokens(
    client, admin_user, organizer, application
):
    if connection.vendor != 'postgresql':
        pytest.skip('This concurrency regression requires PostgreSQL row-level locks.')

    app, _secret = application
    code = 'inflight-deactivation-code'
    grant = OAuthGrant.objects.create(
        user=admin_user,
        application=app,
        code=code,
        expires=now() + timedelta(minutes=1),
        redirect_uri=REDIRECT_URI,
        scope='read write',
    )
    grant.organizers.add(organizer)

    access_created = ThreadingEvent()
    allow_issuance_to_finish = ThreadingEvent()
    deactivation_started = ThreadingEvent()
    deactivation_backend_pids = []
    original_create_access_token = Validator._create_access_token

    def pause_after_access_token_creation(validator, expires, request, token, source_refresh_token=None):
        access_token = original_create_access_token(validator, expires, request, token, source_refresh_token)
        access_created.set()
        if not allow_issuance_to_finish.wait(timeout=10):
            raise TimeoutError('Timed out waiting to finish the token exchange.')
        return access_token

    def exchange_code_in_thread():
        close_old_connections()
        try:
            return exchange_code(APIClient(), application, code)
        finally:
            close_old_connections()

    def deactivate_user_in_thread():
        close_old_connections()
        try:
            with connection.cursor() as cursor:
                cursor.execute('SELECT pg_backend_pid()')
                deactivation_backend_pids.append(cursor.fetchone()[0])

            user = User.objects.get(pk=admin_user.pk)
            request = RequestFactory().post('/')
            request.user = user
            view = UserEditView()
            view.request = request
            view.object = user
            view.kwargs = {'id': user.pk}

            def save_inactive_user():
                user.is_active = False
                user.save(update_fields=['is_active'])
                return user

            form = SimpleNamespace(
                changed_data=['is_active'],
                cleaned_data={'is_active': False},
                save=save_inactive_user,
            )
            deactivation_started.set()
            with patch('eventyay.control.views.users.messages.success'):
                return view.form_valid(form)
        finally:
            close_old_connections()

    with patch.object(Validator, '_create_access_token', new=pause_after_access_token_creation):
        with ThreadPoolExecutor(max_workers=2) as executor:
            exchange_future = executor.submit(exchange_code_in_thread)
            try:
                assert access_created.wait(timeout=10), 'Token exchange did not reach access-token creation.'
                deactivation_future = executor.submit(deactivate_user_in_thread)
                assert deactivation_started.wait(timeout=10), 'Deactivation did not start.'
                wait_for_postgres_lock_wait(deactivation_backend_pids[0])
            finally:
                allow_issuance_to_finish.set()

            exchange_response = exchange_future.result(timeout=10)
            deactivation_future.result(timeout=10)

    assert exchange_response.status_code == 200
    issued_credentials = json.loads(exchange_response.content.decode())
    admin_user.refresh_from_db()
    assert not admin_user.is_active

    access = OAuthAccessToken.objects.get(token=issued_credentials['access_token'])
    assert access.expires < now()
    assert access.source_refresh_token_id is None

    refresh = OAuthRefreshToken.objects.get(user=admin_user, application=app)
    assert refresh.revoked is not None
    assert not OAuthGrant.objects.filter(code=code).exists()

    response = client.get(
        '/api/v1/organizers/',
        HTTP_AUTHORIZATION=f"Bearer {issued_credentials['access_token']}",
    )
    assert response.status_code == 401

    response = client.post(
        '/api/v1/oauth/token',
        data={
            'refresh_token': issued_credentials['refresh_token'],
            'grant_type': 'refresh_token',
        },
        HTTP_AUTHORIZATION=basic_auth(app.client_id, _secret),
    )
    assert response.status_code == 400
    assert 'access_token' not in json.loads(response.content.decode())


@pytest.mark.django_db(transaction=True)
def test_application_deletion_waits_for_inflight_code_exchange_and_revokes_issued_tokens(
    client, admin_user, organizer, application
):
    if connection.vendor != 'postgresql':
        pytest.skip('This concurrency regression requires PostgreSQL row-level locks.')

    app, _secret = application
    code = 'inflight-application-deletion-code'
    grant = OAuthGrant.objects.create(
        user=admin_user,
        application=app,
        code=code,
        expires=now() + timedelta(minutes=1),
        redirect_uri=REDIRECT_URI,
        scope='read write',
    )
    grant.organizers.add(organizer)

    access_created = ThreadingEvent()
    allow_issuance_to_finish = ThreadingEvent()
    deletion_started = ThreadingEvent()
    deletion_backend_pids = []
    original_create_access_token = Validator._create_access_token

    def pause_after_access_token_creation(validator, expires, request, token, source_refresh_token=None):
        access_token = original_create_access_token(validator, expires, request, token, source_refresh_token)
        access_created.set()
        if not allow_issuance_to_finish.wait(timeout=10):
            raise TimeoutError('Timed out waiting to finish the token exchange.')
        return access_token

    def exchange_code_in_thread():
        close_old_connections()
        try:
            return exchange_code(APIClient(), application, code)
        finally:
            close_old_connections()

    def delete_application_in_thread():
        close_old_connections()
        try:
            with connection.cursor() as cursor:
                cursor.execute('SELECT pg_backend_pid()')
                deletion_backend_pids.append(cursor.fetchone()[0])

            request = RequestFactory().post('/')
            view = OAuthApplicationDeleteView()
            view.request = request
            deletion_started.set()
            with (
                patch('eventyay.eventyay_common.views.account.oauth.messages.success'),
                patch.object(view, 'get_object', return_value=app),
            ):
                return view.delete(request, pk=app.pk)
        finally:
            close_old_connections()

    with patch.object(Validator, '_create_access_token', new=pause_after_access_token_creation):
        with ThreadPoolExecutor(max_workers=2) as executor:
            exchange_future = executor.submit(exchange_code_in_thread)
            try:
                assert access_created.wait(timeout=10), 'Token exchange did not reach access-token creation.'
                deletion_future = executor.submit(delete_application_in_thread)
                assert deletion_started.wait(timeout=10), 'Application deletion did not start.'
                wait_for_postgres_lock_wait(deletion_backend_pids[0])
            finally:
                allow_issuance_to_finish.set()

            exchange_response = exchange_future.result(timeout=10)
            deletion_response = deletion_future.result(timeout=10)

    assert exchange_response.status_code == 200
    assert deletion_response.status_code == 302
    issued_credentials = json.loads(exchange_response.content.decode())

    app.refresh_from_db()
    assert not app.active
    access = OAuthAccessToken.objects.get(token=issued_credentials['access_token'])
    assert access.expires < now()
    assert access.source_refresh_token_id is None

    refresh = OAuthRefreshToken.objects.get(user=admin_user, application=app)
    assert refresh.revoked is not None
    assert refresh.access_token_id is None
    assert not OAuthGrant.objects.filter(code=code).exists()

    request = SimpleNamespace(
        user=admin_user,
        client=app,
        scopes=['profile'],
        redirect_uri=REDIRECT_URI,
    )
    with pytest.raises(FatalClientError):
        Validator().save_authorization_code(app.client_id, {'code': 'after-application-deletion'}, request)
    assert not OAuthGrant.objects.filter(code='after-application-deletion').exists()

    response = client.get(
        '/api/v1/organizers/',
        HTTP_AUTHORIZATION=f"Bearer {issued_credentials['access_token']}",
    )
    assert response.status_code == 401

    access_count = OAuthAccessToken.objects.filter(user=admin_user, application=app).count()
    refresh_count = OAuthRefreshToken.objects.filter(user=admin_user, application=app).count()
    response = client.post(
        '/api/v1/oauth/token',
        data={
            'refresh_token': issued_credentials['refresh_token'],
            'grant_type': 'refresh_token',
        },
        HTTP_AUTHORIZATION=basic_auth(app.client_id, _secret),
    )
    assert response.status_code in {400, 401}
    assert OAuthAccessToken.objects.filter(user=admin_user, application=app).count() == access_count
    assert OAuthRefreshToken.objects.filter(user=admin_user, application=app).count() == refresh_count


@pytest.mark.django_db(transaction=True)
def test_refresh_revocation_waits_for_inflight_refresh_and_revokes_new_access_token(
    client, admin_user, organizer, application
):
    if connection.vendor != 'postgresql':
        pytest.skip('This concurrency regression requires PostgreSQL row-level locks.')

    app, secret = application
    code = authorize_and_get_code(client, application, organizer)
    initial_response = exchange_code(client, application, code)
    assert initial_response.status_code == 200
    refresh_token = json.loads(initial_response.content.decode())['refresh_token']

    access_created = ThreadingEvent()
    allow_issuance_to_finish = ThreadingEvent()
    revocation_started = ThreadingEvent()
    revocation_backend_pids = []
    original_save_access_token = OAuthAccessToken.save

    def pause_after_access_token_update(access_token, *args, **kwargs):
        result = original_save_access_token(access_token, *args, **kwargs)
        if access_token.user_id == admin_user.pk and access_token.application_id == app.pk:
            access_created.set()
            if not allow_issuance_to_finish.wait(timeout=10):
                raise TimeoutError('Timed out waiting to finish the refresh request.')
        return result

    def refresh_in_thread():
        close_old_connections()
        try:
            return APIClient().post(
                '/api/v1/oauth/token',
                data={'refresh_token': refresh_token, 'grant_type': 'refresh_token'},
                HTTP_AUTHORIZATION=basic_auth(app.client_id, secret),
            )
        finally:
            close_old_connections()

    def revoke_refresh_token_in_thread():
        close_old_connections()
        try:
            with connection.cursor() as cursor:
                cursor.execute('SELECT pg_backend_pid()')
                revocation_backend_pids.append(cursor.fetchone()[0])
            revocation_started.set()
            return APIClient().post(
                '/api/v1/oauth/revoke_token',
                data={'token': refresh_token},
                HTTP_AUTHORIZATION=basic_auth(app.client_id, secret),
            )
        finally:
            close_old_connections()

    with patch.object(OAuthAccessToken, 'save', new=pause_after_access_token_update):
        with ThreadPoolExecutor(max_workers=2) as executor:
            refresh_future = executor.submit(refresh_in_thread)
            try:
                assert access_created.wait(timeout=10), 'Refresh request did not reach access-token creation.'
                revoke_future = executor.submit(revoke_refresh_token_in_thread)
                assert revocation_started.wait(timeout=10), 'Refresh-token revocation did not start.'
                wait_for_postgres_lock_wait(revocation_backend_pids[0])
            finally:
                allow_issuance_to_finish.set()

            refresh_response = refresh_future.result(timeout=10)
            revoke_response = revoke_future.result(timeout=10)

    assert refresh_response.status_code == 200
    assert revoke_response.status_code == 200
    refreshed_credentials = json.loads(refresh_response.content.decode())
    access = OAuthAccessToken.objects.get(token=refreshed_credentials['access_token'])
    assert access.expires < now()

    response = client.get(
        '/api/v1/organizers/',
        HTTP_AUTHORIZATION=f"Bearer {refreshed_credentials['access_token']}",
    )
    assert response.status_code == 401

    response = client.post(
        '/api/v1/oauth/token',
        data={'refresh_token': refresh_token, 'grant_type': 'refresh_token'},
        HTTP_AUTHORIZATION=basic_auth(app.client_id, secret),
    )
    assert response.status_code == 400
    assert 'access_token' not in json.loads(response.content.decode())


# ---------------------------------------------------------------------------
# 4./5./6. Deactivation & anonymisation revoke the user's OAuth credentials.
# ---------------------------------------------------------------------------
def make_credentials(user, application):
    app, _secret = application
    access = OAuthAccessToken.objects.create(
        user=user,
        application=app,
        token='access-%s' % get_random_string(16),
        expires=now() + timedelta(hours=24),
        scope='read write',
    )
    refresh = OAuthRefreshToken.objects.create(
        user=user,
        application=app,
        token='refresh-%s' % get_random_string(16),
        access_token=access,
        revoked=None,
    )
    grant = OAuthGrant.objects.create(
        user=user,
        application=app,
        code='grant-%s' % get_random_string(16),
        expires=now() + timedelta(seconds=60),
        redirect_uri=REDIRECT_URI,
        scope='read write',
    )
    return access, refresh, grant


def submit_user_edit(user, changed_data, cleaned_data):
    def save():
        for field, value in cleaned_data.items():
            setattr(user, field, value)
        user.save(update_fields=list(cleaned_data))
        return user

    request = RequestFactory().post('/')
    request.user = user
    view = UserEditView()
    view.request = request
    view.object = user
    view.kwargs = {'id': user.pk}
    form = SimpleNamespace(changed_data=changed_data, cleaned_data=cleaned_data, save=save)
    with patch('eventyay.control.views.users.messages.success'):
        return view.form_valid(form)


@pytest.mark.django_db
def test_user_edit_deactivation_revokes_oauth_credentials(admin_user, application):
    access, refresh, grant = make_credentials(admin_user, application)
    response = submit_user_edit(
        admin_user,
        ['is_active'],
        {'is_active': False},
    )

    assert response.status_code == 302
    admin_user.refresh_from_db()
    assert not admin_user.is_active
    access.refresh_from_db()
    assert access.expires < now()
    refresh.refresh_from_db()
    assert refresh.revoked is not None
    assert not OAuthGrant.objects.filter(pk=grant.pk).exists()


@pytest.mark.django_db
def test_user_edit_2fa_audit_is_logged_without_deactivation(admin_user):
    submit_user_edit(
        admin_user,
        ['require_2fa'],
        {'is_active': True, 'require_2fa': True},
    )

    admin_user.refresh_from_db()
    assert admin_user.is_active
    assert admin_user.require_2fa
    assert admin_user.all_logentries.filter(action_type='eventyay.user.settings.2fa.enabled').exists()


@pytest.mark.django_db
def test_anonymisation_revokes_oauth_credentials(admin_user, application):
    access, refresh, grant = make_credentials(admin_user, application)
    request = RequestFactory().post('/')
    request.user = admin_user
    view = UserAnonymizeView()
    view.request = request
    view.kwargs = {'id': admin_user.pk}
    with patch('eventyay.control.views.users.messages.success'):
        response = view.post(request, id=admin_user.pk)

    assert response.status_code == 302
    admin_user.refresh_from_db()
    assert not admin_user.is_active
    assert admin_user.email == f'{admin_user.pk}@disabled.eventyay.com'
    assert not admin_user.notifications_send
    access.refresh_from_db()
    assert access.expires < now()
    refresh.refresh_from_db()
    assert refresh.revoked is not None
    assert not OAuthGrant.objects.filter(pk=grant.pk).exists()


@pytest.mark.django_db
def test_user_edit_deactivation_revokes_credentials_when_is_active_is_not_changed(admin_user, application):
    access, refresh, grant = make_credentials(admin_user, application)
    response = submit_user_edit(admin_user, [], {'is_active': False})

    assert response.status_code == 302
    admin_user.refresh_from_db()
    assert not admin_user.is_active
    access.refresh_from_db()
    assert access.expires < now()
    refresh.refresh_from_db()
    assert refresh.revoked is not None
    assert not OAuthGrant.objects.filter(pk=grant.pk).exists()


@pytest.mark.django_db
def test_user_edit_deactivation_rolls_back_if_oauth_revocation_fails(admin_user, application):
    make_credentials(admin_user, application)
    with patch('eventyay.control.views.users.revoke_oauth_credentials', side_effect=DatabaseError):
        with pytest.raises(DatabaseError):
            submit_user_edit(admin_user, ['is_active'], {'is_active': False})

    admin_user.refresh_from_db()
    assert admin_user.is_active
# ---------------------------------------------------------------------------
# 7./8. Device initialization tokens are not exposed to read-only OAuth clients.
# ---------------------------------------------------------------------------
@scopes_disabled()
def make_device(organizer):
    return Device.objects.create(
        organizer=organizer,
        device_id=1,
        name='Scanner',
        hardware_brand='Zebra',
        unique_serial='UOS3GNZ27O39V3QS',
        initialization_token='frkso3m2w58zuw70',
        hardware_model='TC25',
        software_brand='pretixSCAN',
        software_version='1.5.1',
        initialized=now(),
        all_events=False,
    )


def serialize_device(device, organizer, token):
    request = SimpleNamespace(auth=token)
    with scope(organizer=organizer):
        return DeviceSerializer(device, context={'request': request, 'organizer': organizer}).data


def create_device_oauth_token(client, admin_user, organizer, application, token_scope):
    app = application[0]
    token = OAuthAccessToken.objects.create(
        user=admin_user,
        application=app,
        token='device-oauth-token',
        expires=now() + timedelta(hours=1),
        scope=token_scope,
    )
    token.organizers.add(organizer)
    client.credentials(HTTP_AUTHORIZATION=f'Bearer {token.token}')
    return token


@pytest.mark.django_db
def test_read_only_oauth_token_hides_initialization_token(admin_user, organizer, application):
    app, _secret = application
    token = OAuthAccessToken.objects.create(
        user=admin_user,
        application=app,
        token='readonly-token',
        expires=now() + timedelta(hours=1),
        scope='read',
    )
    data = serialize_device(make_device(organizer), organizer, token)
    assert 'initialization_token' not in data


@pytest.mark.django_db
def test_write_oauth_token_keeps_initialization_token(admin_user, organizer, application):
    app, _secret = application
    token = OAuthAccessToken.objects.create(
        user=admin_user,
        application=app,
        token='readwrite-token',
        expires=now() + timedelta(hours=1),
        scope='read write',
    )
    data = serialize_device(make_device(organizer), organizer, token)
    assert data['initialization_token'] == 'frkso3m2w58zuw70'


@pytest.mark.parametrize(
    'endpoint, detail',
    [('devices/', False), ('devices/1/', True)],
)
@pytest.mark.parametrize(
    'token_scope, exposes_token',
    [('read', False), ('read write', True)],
)
@pytest.mark.django_db
def test_device_api_list_and_detail_respect_oauth_scope(
    client, admin_user, admin_team, organizer, application, endpoint, detail, token_scope, exposes_token
):
    admin_team.can_change_organizer_settings = True
    admin_team.save()
    make_device(organizer)
    create_device_oauth_token(client, admin_user, organizer, application, token_scope)

    response = client.get(f'/api/v1/organizers/{organizer.slug}/{endpoint}')

    assert response.status_code == 200
    data = response.data if detail else response.data['results'][0]
    if exposes_token:
        assert data['initialization_token'] == 'frkso3m2w58zuw70'
    else:
        assert 'initialization_token' not in data


@pytest.mark.parametrize(
    'method, endpoint, payload',
    [
        ('post', 'devices/', {'name': 'New scanner', 'all_events': True, 'limit_events': []}),
        ('patch', 'devices/1/', {'name': 'Updated scanner'}),
    ],
)
@pytest.mark.django_db
def test_read_only_oauth_scope_rejects_device_writes(
    client, admin_user, admin_team, organizer, application, method, endpoint, payload
):
    admin_team.can_change_organizer_settings = True
    admin_team.save()
    if method == 'patch':
        make_device(organizer)
    create_device_oauth_token(client, admin_user, organizer, application, 'read')
    url = f'/api/v1/organizers/{organizer.slug}/{endpoint}'
    with scopes_disabled():
        count_before = Device.objects.filter(organizer=organizer).count()

    response = getattr(client, method)(url, payload, format='json')

    assert response.status_code == 403
    with scopes_disabled():
        assert Device.objects.filter(organizer=organizer).count() == count_before
        if method == 'patch':
            assert Device.objects.get(organizer=organizer, device_id=1).name == 'Scanner'


@pytest.mark.parametrize(
    'method, endpoint, payload, expected_status',
    [
        ('post', 'devices/', {'name': 'New scanner', 'all_events': True, 'limit_events': []}, 201),
        ('patch', 'devices/1/', {'name': 'Updated scanner'}, 200),
    ],
)
@pytest.mark.django_db
def test_read_write_oauth_scope_allows_authorized_device_writes(
    client, admin_user, admin_team, organizer, application, method, endpoint, payload, expected_status
):
    admin_team.can_change_organizer_settings = True
    admin_team.save()
    if method == 'patch':
        make_device(organizer)
    create_device_oauth_token(client, admin_user, organizer, application, 'read write')

    response = getattr(client, method)(
        f'/api/v1/organizers/{organizer.slug}/{endpoint}',
        payload,
        format='json',
    )

    assert response.status_code == expected_status
    with scopes_disabled():
        if method == 'post':
            created = Device.objects.get(organizer=organizer, name='New scanner')
            assert response.data['device_id'] == created.device_id
        else:
            assert response.data['name'] == 'Updated scanner'
            assert Device.objects.get(organizer=organizer, device_id=1).name == 'Updated scanner'


@pytest.mark.parametrize(
    'method, endpoint, payload',
    [
        ('get', 'devices/', None),
        ('get', 'devices/1/', None),
        ('post', 'devices/', {'name': 'New scanner', 'all_events': True, 'limit_events': []}),
        ('patch', 'devices/1/', {'name': 'Updated scanner'}),
    ],
)
@pytest.mark.django_db
def test_inactive_oauth_user_cannot_read_or_write_device(
    client, admin_user, admin_team, organizer, application, method, endpoint, payload
):
    admin_team.can_change_organizer_settings = True
    admin_team.save()
    make_device(organizer)
    create_device_oauth_token(client, admin_user, organizer, application, 'read write')
    User.objects.filter(pk=admin_user.pk).update(is_active=False)

    url = f'/api/v1/organizers/{organizer.slug}/{endpoint}'
    if method == 'get':
        response = client.get(url)
    else:
        response = getattr(client, method)(url, payload, format='json')

    assert response.status_code == 401
    with scopes_disabled():
        assert Device.objects.filter(organizer=organizer).count() == 1
        if method == 'patch':
            assert Device.objects.get(organizer=organizer, device_id=1).name == 'Scanner'


# ---------------------------------------------------------------------------
# 9./10. Vouchers cannot reference a subevent belonging to another event.
# ---------------------------------------------------------------------------
@scopes_disabled()
def make_event(organizer, slug):
    e = Event.objects.create(
        organizer=organizer,
        name=slug,
        slug=slug,
        date_from=now(),
        is_public=True,
    )
    e.has_subevents = True
    e.save()
    return e


@scopes_disabled()
def make_subevent(event):
    return event.subevents.create(name='Foobar', date_from=now())


@pytest.mark.django_db
def test_clean_subevent_rejects_subevent_from_other_event(organizer):
    event_a = make_event(organizer, 'a')
    event_b = make_event(organizer, 'b')
    subevent_b = make_subevent(event_b)

    with pytest.raises(ValidationError):
        Voucher.clean_subevent({'subevent': subevent_b}, event_a)


@pytest.mark.django_db
def test_clean_subevent_accepts_subevent_from_same_event(organizer):
    event_a = make_event(organizer, 'a')
    subevent_a = make_subevent(event_a)

    # A valid subevent of the same event must not raise.
    Voucher.clean_subevent({'subevent': subevent_a}, event_a)