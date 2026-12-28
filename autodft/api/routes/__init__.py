"""The dashboard's routes: ``public_router`` (sign-in) and ``router`` (behind the auth middleware)."""

from __future__ import annotations

from fastapi import APIRouter

from autodft.api.routes import admin, auth, headers, monitor, projects, submit, transition_states

__all__ = ["public_router", "router"]

public_router = auth.public_router
router = APIRouter()
for _module in (auth, monitor, projects, headers, admin, submit, transition_states):
    # Copied, not include_router(): an included router hides its routes from router.routes.
    router.routes.extend(_module.router.routes)
