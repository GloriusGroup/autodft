"""Shared pieces of the route modules: templates and project helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import Depends
from fastapi.templating import Jinja2Templates

from autodft import paths
from autodft.api.identity import Identity, current_identity, resolve_project
from autodft.db import get_session

templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent.parent / "templates"))

def project_param(name: str, identity: Identity = Depends(current_identity)) -> str:
    """The ``{name}`` path parameter, validated and resolved to a project the caller may use.

    Starlette's ``[^/]+`` matches ``..``, and several routes build a filesystem path from it.
    """
    paths.validate_qualified_project_name(name)
    with get_session() as session:
        return resolve_project(session, identity, name)


# A route's ``{name}``, as the qualified project name.
ProjectName = Annotated[str, Depends(project_param)]
