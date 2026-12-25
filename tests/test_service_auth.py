"""Security and service authentication tests for rag-evaluation-system (Project 01)."""

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api.deps import verify_service_token
from app.core.config import settings
from app.main import app


def test_public_health_endpoint_allows_unauthenticated():
    """Verify /health is public and does not require authentication."""
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["service"] == "rag-evaluation-system"


def test_protected_routes_reject_anonymous_requests():
    """Verify protected endpoints reject requests lacking authentication with 401."""
    protected_paths = [
        ("GET", "/api/v1/documents/"),
        ("POST", "/api/v1/documents/"),
        ("GET", "/api/v1/datasets/"),
        ("POST", "/api/v1/datasets/"),
        ("POST", "/api/v1/evaluations/"),
    ]
    with TestClient(app) as client:
        for method, path in protected_paths:
            if method == "GET":
                resp = client.get(path)
            else:
                resp = client.post(path, json={})

            assert resp.status_code == 401, f"{method} {path} returned {resp.status_code}, expected 401"
            assert "WWW-Authenticate" in resp.headers
            assert resp.headers["WWW-Authenticate"] == "Bearer"
            assert "authentication required" in resp.json()["detail"].lower()


def test_protected_routes_reject_invalid_token():
    """Verify protected endpoints reject invalid service tokens with 401."""
    with TestClient(app) as client:
        # Invalid X-EvalForge-Service-Token
        resp1 = client.get(
            "/api/v1/documents/",
            headers={"X-EvalForge-Service-Token": "completely_invalid_token_123"},
        )
        assert resp1.status_code == 401
        assert "authentication failed" in resp1.json()["detail"].lower()

        # Invalid Authorization Bearer
        resp2 = client.get(
            "/api/v1/documents/",
            headers={"Authorization": "Bearer wrong_bearer_token"},
        )
        assert resp2.status_code == 401
        assert "authentication failed" in resp2.json()["detail"].lower()


def test_protected_routes_reject_malformed_authorization():
    """Verify malformed Authorization headers are rejected with 401."""
    malformed_headers = [
        {"Authorization": "Basic dXNlcjpwYXNz"},
        {"Authorization": "Token 12345678"},
        {"Authorization": "Bearer"},
        {"Authorization": "Bearer token1 token2 extra"},
        {"Authorization": ""},
    ]
    with TestClient(app) as client:
        for h in malformed_headers:
            resp = client.get("/api/v1/documents/", headers=h)
            assert resp.status_code == 401
            assert "authentication" in resp.json()["detail"].lower()


def test_protected_routes_accept_valid_service_token():
    """Verify protected endpoints accept valid service token via header or Bearer."""
    with TestClient(app) as client:
        # Via X-EvalForge-Service-Token
        resp1 = client.get(
            "/api/v1/documents/",
            headers={"X-EvalForge-Service-Token": settings.service_token},
        )
        # Should be 200 OK (empty list or document list)
        assert resp1.status_code == 200

        # Via Authorization: Bearer
        resp2 = client.get(
            "/api/v1/documents/",
            headers={"Authorization": f"Bearer {settings.service_token}"},
        )
        assert resp2.status_code == 200


def test_dual_and_conflicting_authentication_headers():
    """Verify matching dual headers succeed while conflicting, malformed, or blank headers return 401."""
    with TestClient(app) as client:
        # Matching dual headers succeed
        resp_match = client.get(
            "/api/v1/documents/",
            headers={
                "X-EvalForge-Service-Token": settings.service_token,
                "Authorization": f"Bearer {settings.service_token}",
            },
        )
        assert resp_match.status_code == 200

        # Conflicting dual headers (valid custom header + wrong Bearer token) must fail 401
        resp_conflict = client.get(
            "/api/v1/documents/",
            headers={
                "X-EvalForge-Service-Token": settings.service_token,
                "Authorization": "Bearer different_invalid_token",
            },
        )
        assert resp_conflict.status_code == 401
        assert "conflicting" in resp_conflict.json()["detail"].lower()

        # Valid custom header + malformed Authorization header must fail 401
        resp_malformed = client.get(
            "/api/v1/documents/",
            headers={
                "X-EvalForge-Service-Token": settings.service_token,
                "Authorization": "Basic dXNlcjpwYXNz",
            },
        )
        assert resp_malformed.status_code == 401

        # Blank X-EvalForge-Service-Token must fail 401 even if Bearer is valid
        resp_blank = client.get(
            "/api/v1/documents/",
            headers={
                "X-EvalForge-Service-Token": "   ",
                "Authorization": f"Bearer {settings.service_token}",
            },
        )
        assert resp_blank.status_code == 401

        # Bearer with empty token
        resp_empty_bearer = client.get(
            "/api/v1/documents/",
            headers={"Authorization": "Bearer   "},
        )
        assert resp_empty_bearer.status_code == 401


def test_fail_closed_when_token_unset(monkeypatch):
    """Verify verify_service_token fails closed with 500 when service token is unset or empty."""
    from unittest.mock import MagicMock

    import anyio

    mock_request = MagicMock()

    for invalid_val in [None, "", "   "]:
        monkeypatch.setattr(settings, "service_token", invalid_val)
        with pytest.raises(HTTPException) as exc_info:
            anyio.run(
                verify_service_token,
                mock_request,
                "any_token",
            )
        assert exc_info.value.status_code == 500
        assert "misconfigured" in exc_info.value.detail.lower()


def test_token_redaction_in_errors():
    """Verify that sensitive tokens are never echoed in error details."""
    secret_candidate = "SUPER_SECRET_PAYLOAD_TOKEN_789"
    with TestClient(app) as client:
        resp = client.get(
            "/api/v1/documents/",
            headers={"X-EvalForge-Service-Token": secret_candidate},
        )
        assert resp.status_code == 401
        assert secret_candidate not in resp.text
        assert settings.service_token not in resp.text


def test_p01_p02_credential_isolation_and_fallback(monkeypatch):
    """Verify P01 credential fallback and dedicated P02 verification credential."""
    from app.core.config import Settings

    # 1. Fallback to service_token when verification_service_token is None
    cfg_shared = Settings(service_token="p01_token_123", verification_service_token=None)
    assert cfg_shared.p02_token == "p01_token_123"

    # 2. Distinct credential when verification_service_token is provided
    cfg_isolated = Settings(service_token="p01_token_123", verification_service_token="p02_dedicated_456")
    assert cfg_isolated.p02_token == "p02_dedicated_456"

    # 3. Production mode rejection of development default fallback tokens
    import pydantic
    with pytest.raises(pydantic.ValidationError):
        Settings(app_env="production")
    cfg_prod = Settings(app_env="production", service_token="strong_production_p01_token_256bit", verification_service_token="strong_p02_256bit")
    assert cfg_prod.p02_token == "strong_p02_256bit"
