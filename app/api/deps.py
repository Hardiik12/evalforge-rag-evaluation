"""FastAPI dependency injection utilities for rag-evaluation-system."""

import secrets

from fastapi import Header, HTTPException, Request, status

from app.core.config import settings


async def verify_service_token(
    request: Request,
    x_evalforge_service_token: str | None = Header(default=None, alias="X-EvalForge-Service-Token"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> str:
    """Validate inter-service authentication credential at HTTP boundary.

    Accepts token via either 'X-EvalForge-Service-Token' header or
    'Authorization: Bearer <token>' header.

    Enforces constant-time comparison. Fails closed if server configuration
    is missing or empty.
    """
    expected_token = getattr(settings, "service_token", None)

    if not expected_token or not expected_token.strip():
        # Fail closed: misconfigured server credential
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Service authentication misconfigured: service token is not set",
        )

    provided_token: str | None = None
    if x_evalforge_service_token is not None:
        token_candidate = x_evalforge_service_token.strip()
        if token_candidate:
            provided_token = token_candidate

    if provided_token is None and authorization is not None:
        parts = authorization.strip().split()
        if len(parts) == 2 and parts[0].lower() == "bearer":
            bearer_candidate = parts[1].strip()
            if bearer_candidate:
                provided_token = bearer_candidate
        else:
            # Malformed Authorization header
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication failed: malformed Authorization header, expected 'Bearer <token>'",
                headers={"WWW-Authenticate": "Bearer"},
            )

    if not provided_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required: missing service authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Constant-time comparison
    if not secrets.compare_digest(provided_token, expected_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication failed: invalid service authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return provided_token
