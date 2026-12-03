"""Shared pytest configuration and marker registration for P01 standalone tests."""

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Register optional Project 02 integration marker."""
    config.addinivalue_line(
        "markers",
        "p02_integration: tests requiring the optional app.services.verification_client module",
    )
