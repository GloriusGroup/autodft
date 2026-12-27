"""Saved ORCA headers: list, create, edit and soft-delete."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlmodel import col, func, select

from autodft import accounts
from autodft.api.identity import Identity, current_identity, require_admin
from autodft.db import get_session
from autodft.models import ComputationHeader, ComputationTask, MoleculeState, TaskStatus
from autodft.qm.orca.advanced import is_legacy_header
from autodft.qm.orca.defaults import (
    DEFAULT_HEADER_CONFSEARCH,
    DEFAULT_HEADER_OPTIMIZATION,
    DEFAULT_HEADER_SINGLEPOINT,
)

router = APIRouter()


class HeaderCreate(BaseModel):
    header_text: str
    description: Optional[str] = None
    kind: Optional[str] = None  # "confsearch" | "optimization" | "singlepoint" | None
    validated: bool = False


class HeaderUpdate(BaseModel):
    header_text: Optional[str] = None
    description: Optional[str] = None
    kind: Optional[str] = None
    validated: Optional[bool] = None


@router.get("/api/headers")
def api_headers(
    kind: Optional[str] = Query(None),
    include_deleted: bool = Query(False),
):
    """List computation headers.

    Pass ``?kind=confsearch|optimization|singlepoint`` to filter the
    ``custom`` list strictly to headers tagged with that kind (untagged
    custom headers are NOT returned — tag them explicitly to make them
    appear in a slot's dropdown).

    Soft-deleted headers are hidden by default; pass
    ``?include_deleted=true`` to see them (used by the manager view).
    """

    defaults = [
        {
            "id": "default_confsearch",
            "label": "GOAT g-xTB (default)",
            "description": "GOAT conformer ensemble at g-xTB; MAXEN 10, ENDIFF 0.2, RMSD 0.15.",
            "kind": "confsearch",
            "text": DEFAULT_HEADER_CONFSEARCH,
        },
        {
            "id": "default_optimization",
            "label": "wB97X-D3 / def2-SVP (default)",
            "description": "Functional and basis wB97X-D3/def2-SVP; other settings are Advanced.",
            "kind": "optimization",
            "text": DEFAULT_HEADER_OPTIMIZATION,
        },
        {
            "id": "default_singlepoint",
            "label": "wB97X-D3 / def2-TZVP (default)",
            "description": "Functional and basis wB97X-D3/def2-TZVP; other settings are Advanced.",
            "kind": "singlepoint",
            "text": DEFAULT_HEADER_SINGLEPOINT,
        },
    ]
    for d in defaults:
        d["legacy"] = is_legacy_header(d["text"], d["kind"])

    with get_session() as session:
        stmt = select(ComputationHeader).order_by(ComputationHeader.id.desc())  # type: ignore[union-attr]
        if not include_deleted:
            stmt = stmt.where(ComputationHeader.deleted == False)  # noqa: E712
        if kind:
            # Strict match — untagged custom headers are intentionally
            # excluded from slot-filtered listings.
            stmt = stmt.where(ComputationHeader.kind == kind)
        headers = session.exec(stmt).all()
        db_headers = [
            {
                "id": h.id,
                "label": (h.description or f"Header #{h.id}")[:80],
                "description": h.description,
                "kind": h.kind,
                "validated": h.validated,
                "deleted": h.deleted,
                "text": h.header_text,
                "legacy": is_legacy_header(h.header_text, h.kind),
            }
            for h in headers
        ]

    return {"defaults": defaults, "custom": db_headers}


def _caller_id(session, identity: Identity):
    """The caller's user row id, or None when accounts are not set up."""

    user = accounts.get_user_by_username(session, identity.username)
    return None if user is None else user.id


@router.post("/api/headers")
def api_create_header(
    body: HeaderCreate, identity: Identity = Depends(current_identity),
):
    """Create a new custom computation header. Admin only; everyone uses it.

    Header text goes into the ORCA input verbatim.
    """
    require_admin(identity)
    if body.kind and body.kind not in {"confsearch", "optimization", "singlepoint"}:
        return JSONResponse(
            status_code=400,
            content={"detail": f"Invalid kind {body.kind!r}"},
        )
    with get_session() as session:
        header = ComputationHeader(
            header_text=body.header_text,
            description=body.description,
            kind=body.kind or None,
            validated=body.validated,
            owner_id=_caller_id(session, identity),
        )
        session.add(header)
        session.commit()
        session.refresh(header)
        return {
            "id": header.id,
            "header_text": header.header_text,
            "description": header.description,
            "kind": header.kind,
            "validated": header.validated,
        }


@router.put("/api/headers/{header_id}")
def api_update_header(
    header_id: int, body: HeaderUpdate,
    identity: Identity = Depends(current_identity),
):
    """Update fields on an existing header. Admin only.

    A text or kind change to a header any state or task references is
    saved as a new header owned by the editor; the used one stays as it ran.
    """
    require_admin(identity)
    if body.kind is not None and body.kind not in {"", "confsearch", "optimization", "singlepoint"}:
        return JSONResponse(
            status_code=400,
            content={"detail": f"Invalid kind {body.kind!r}"},
        )
    with get_session() as session:
        header = session.get(ComputationHeader, header_id)
        if header is None:
            return JSONResponse(status_code=404, content={"detail": "Header not found"})
        changes_method = ((body.header_text is not None and body.header_text != header.header_text)
                          or (body.kind is not None and (body.kind or None) != header.kind))
        copied = changes_method and _header_in_use(session, header_id)
        if copied:
            # Unvalidated, as a create is.
            header = ComputationHeader(
                header_text=header.header_text, description=header.description, kind=header.kind,
                owner_id=_caller_id(session, identity),
            )
        if body.header_text is not None:
            header.header_text = body.header_text
        if body.description is not None:
            header.description = body.description
        if body.kind is not None:
            header.kind = body.kind or None
        if body.validated is not None:
            header.validated = body.validated
        session.add(header)
        session.commit()
        session.refresh(header)
        return {
            "id": header.id,
            "header_text": header.header_text,
            "description": header.description,
            "kind": header.kind,
            "validated": header.validated,
            "copied": copied,
        }


def _header_in_use(session, header_id: int) -> bool:
    """Whether any state or task (and so any job) references header *header_id*."""
    state = session.exec(select(MoleculeState.id).where(
        (MoleculeState.confsearch_header_id == header_id)
        | (MoleculeState.optimization_header_id == header_id)
        | (MoleculeState.singlepoint_header_id == header_id)
    ).limit(1)).first()
    task = session.exec(select(ComputationTask.id).where(ComputationTask.header_id == header_id).limit(1)).first()
    return state is not None or task is not None


@router.delete("/api/headers/{header_id}")
def api_delete_header(
    header_id: int, identity: Identity = Depends(current_identity),
):
    """Soft-delete a custom header. Admin only.

    Refused only when an *in-flight* task (status ``created`` or
    ``pending``) still references it directly or through its state.
    Headers referenced by already-finished tasks (``successful`` /
    ``failed``) can be removed: the header row is kept in the table
    with ``deleted=True`` so historical FK pointers stay valid, but
    it disappears from listings and submission dropdowns.
    """

    require_admin(identity)
    with get_session() as session:
        header = session.get(ComputationHeader, header_id)
        if header is None:
            return JSONResponse(status_code=404, content={"detail": "Header not found"})

        # 1. Direct references on ComputationTask
        direct_inflight = session.exec(
            select(func.count())
            .select_from(ComputationTask)
            .where(
                ComputationTask.header_id == header_id,
                col(ComputationTask.status).in_([TaskStatus.created, TaskStatus.pending]),
            )
        ).one()

        # 2. Indirect references through MoleculeState -> ComputationTask
        indirect_inflight = session.exec(
            select(func.count())
            .select_from(ComputationTask)
            .join(MoleculeState, ComputationTask.state_id == MoleculeState.id)
            .where(
                col(ComputationTask.status).in_([TaskStatus.created, TaskStatus.pending]),
                (
                    (MoleculeState.confsearch_header_id == header_id)
                    | (MoleculeState.optimization_header_id == header_id)
                    | (MoleculeState.singlepoint_header_id == header_id)
                ),
            )
        ).one()

        blocking = direct_inflight + indirect_inflight
        if blocking:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": (
                        f"Header is still in use by {blocking} in-flight task(s) "
                        f"(created/pending). Wait for those to finish or fail, "
                        f"then delete."
                    ),
                },
            )

        if header.deleted:
            return {"id": header_id, "deleted": True, "already": True}

        header.deleted = True
        session.add(header)
        session.commit()
        return {"id": header_id, "deleted": True}
