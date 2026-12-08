"""Rate limits: guest-session creation per IP, model-calling endpoints per user and IP."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.infrastructure.ratelimit import SlidingWindowLimiter, client_ip
from app.main import app


def test_sliding_window_allows_then_blocks_then_recovers():
    limiter = SlidingWindowLimiter()
    rules = [("k", 2, 60.0)]
    assert limiter.hit(rules, now=0) is None
    assert limiter.hit(rules, now=1) is None
    retry = limiter.hit(rules, now=2)
    assert retry == pytest.approx(58.0)
    assert limiter.hit(rules, now=61) is None  # the first hit has left the window


def test_rejected_requests_are_not_counted():
    limiter = SlidingWindowLimiter()
    rules = [("a", 1, 60.0), ("b", 5, 60.0)]
    assert limiter.hit(rules, now=0) is None
    for t in range(1, 10):
        assert limiter.hit(rules, now=t) is not None
    assert limiter.hit([("b", 5, 60.0)], now=10) is None  # b only saw the allowed hit


def _request(xff: str | None, host: str = "10.0.0.5"):
    headers = {"x-forwarded-for": xff} if xff else {}
    return SimpleNamespace(headers=headers, client=SimpleNamespace(host=host))


def test_client_ip_uses_the_alb_appended_address_only_when_trusted():
    trusted = Settings(database_url="sqlite:///:memory:", trust_proxy_headers=True)
    untrusted = Settings(database_url="sqlite:///:memory:")
    spoofed = "1.2.3.4, 203.0.113.9"  # first entry is whatever the client sent
    assert client_ip(_request(spoofed), trusted) == "203.0.113.9"
    assert client_ip(_request(spoofed), untrusted) == "10.0.0.5"


@pytest.fixture()
def client(tmp_path):
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{(tmp_path / 'r.db').as_posix()}",
        local_storage_root=tmp_path / "objects",
        auth_enabled=True,
        guest_trial_enabled=True,
        supabase_auth_url="https://example.supabase.co/auth/v1",
        rate_limit_guest_sessions_per_hour=2,
        rate_limit_ai_per_minute=1,
    )
    from app.db.session import init_db, reset_engine

    reset_engine()
    init_db(settings)
    app.dependency_overrides[get_settings] = lambda: settings
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()
        reset_engine()


def test_guest_sessions_are_limited_per_ip(client):
    assert client.post("/auth/guest").status_code == 200
    assert client.post("/auth/guest").status_code == 200
    blocked = client.post("/auth/guest")
    assert blocked.status_code == 429
    assert int(blocked.headers["retry-after"]) > 0


def test_model_endpoints_are_limited_per_user(client):
    token = client.post("/auth/guest").json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    first = client.post("/discover", json={"query": "attention"}, headers=headers)
    assert first.status_code != 429
    assert client.post("/discover", json={"query": "attention"}, headers=headers).status_code == 429
