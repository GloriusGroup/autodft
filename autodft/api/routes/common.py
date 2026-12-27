"""Shared pieces of the route modules: the active settings, templates and project helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi.responses import JSONResponse
from fastapi.templating import Jinja2Templates
from sqlmodel import select

from autodft import accounts, config, paths
from autodft.api.identity import Identity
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


def reject_bad_project(name: str):
    """Return a 400 JSONResponse if *name* can't be used, else None.

    Applied to every route with a `{name}` path parameter: Starlette matches
    `[^/]+`, which includes `..`, and several of these routes build a
    filesystem path from it.
    """
    try:
        paths.validate_project_name(name)
    except paths.InvalidProjectName as exc:
        return JSONResponse(status_code=400, content={"detail": str(exc)})
    return None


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
