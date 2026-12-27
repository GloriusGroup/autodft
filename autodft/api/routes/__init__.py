"""The dashboard's routes: ``public_router`` (sign-in) and ``router`` (behind the auth middleware)."""

from __future__ import annotations

from fastapi import APIRouter

from autodft.api.routes import admin, auth, headers, monitor, projects, submit
from autodft.api.routes.common import get_active_settings, set_active_settings

__all__ = ["get_active_settings", "public_router", "router", "set_active_settings"]

public_router = auth.public_router
router = APIRouter()
for _module in (auth, monitor, projects, headers, admin, submit):
    # Copied, not include_router(): an included router hides its routes from router.routes.
    router.routes.extend(_module.router.routes)
