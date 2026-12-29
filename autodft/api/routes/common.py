"""Shared pieces of the route modules: templates and project helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import Depends, Request
from fastapi.templating import Jinja2Templates

from autodft import service
from autodft.api.identity import Identity

templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent.parent / "templates"))


def current_identity(request: Request) -> Identity:
    """The caller, as resolved by the auth middleware.

    The middleware rejects unauthenticated requests before any handler
    runs, so reaching a handler without an identity is a wiring bug
    rather than an authentication failure -- hence 500, not 401.
    """
    identity = getattr(request.state, "identity", None)
    if identity is None:
        raise RuntimeError("No identity on the request; the auth middleware did not run.")
    return identity


def project_param(name: str, identity: Identity = Depends(current_identity)) -> str:
    """The ``{name}`` path parameter, validated (Starlette's ``[^/]+`` matches ``..``) and resolved."""
    return service.project_name(identity, name)


# A route's ``{name}``, as the qualified project name.
ProjectName = Annotated[str, Depends(project_param)]
