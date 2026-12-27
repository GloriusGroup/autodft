"""Shared pieces of the route modules: the active settings, templates and project helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

from fastapi import Depends, HTTPException
from fastapi.responses import JSONResponse
from fastapi.templating import Jinja2Templates
from sqlmodel import select

from autodft import accounts, config, paths
from autodft.api.identity import Identity, current_identity, resolve_project
from autodft.db import get_session
from autodft.models import Molecule

templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent.parent / "templates"))

# Set by autodft.api.app.create_app(), so handlers need not re-load a TOML.
_active_settings = None


def set_active_settings(settings) -> None:
    global _active_settings
    _active_settings = settings


def get_active_settings():
    """Return the settings registered by create_app(), or load defaults."""
    global _active_settings
    if _active_settings is None:
        _active_settings = config.load_settings()
    return _active_settings


def project_param(name: str, identity: Identity = Depends(current_identity)) -> str:
    """The ``{name}`` path parameter, validated and resolved to a project the caller may use.

    Starlette's ``[^/]+`` matches ``..``, and several routes build a filesystem path from it.
    """
    try:
        paths.validate_project_name(name)
    except paths.InvalidProjectName as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    with get_session() as session:
        return resolve_project(session, identity, name)


# A route's ``{name}``, as the qualified project name.
ProjectName = Annotated[str, Depends(project_param)]


def project_is_archived(session, name: str) -> Optional[bool]:
    """Return True/False if every molecule in the project is archived,
    or None if the project doesn't exist."""
    rows = session.exec(
        select(Molecule.archived).where(Molecule.project_name == name)
    ).all()
    if not rows:
        return None
    return all(bool(r) for r in rows)


def may_see_project(session, identity: Identity, qualified_name: str) -> bool:
    """Whether *identity* may read data for *qualified_name*."""
    if identity.is_admin:
        return True

    owner = accounts.owner_of(session, qualified_name)
    return owner is not None and owner.id == identity.user_id


def confirmation_error(expected: str, got: str) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={
            "detail": (
                f"Confirmation mismatch. Type exactly {expected!r} to proceed "
                f"(received {got!r}). Nothing was deleted."
            )
        },
    )
