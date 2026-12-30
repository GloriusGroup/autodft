"""Submission routes: SMILES validation, submit, submit-batch and extend."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from autodft import service
from autodft.api.identity import Identity
from autodft.api.routes.common import ProjectName, current_identity
from autodft.api.submission import SubmitBatchRequest, SubmitRequest
from autodft.config import get_active_settings
from autodft.engine import entrypoint_processor
from autodft.engine.entrypoint_processor import MAX_SMILES_LEN, TOO_LONG
from autodft.qm.orca import advanced as advanced_settings
from autodft.schemas import Submission

router = APIRouter()


class ValidateSmilesRequest(BaseModel):
    smiles: str = Field(max_length=MAX_SMILES_LEN)


@router.post("/api/validate-smiles")
def api_validate_smiles(body: ValidateSmilesRequest):
    """Run RDKit validation on a SMILES string.

    Used by the dashboard's submission form to show live feedback as the
    user types, and by /api/submit before queuing. Returns a structured
    result rather than HTTP error codes so the frontend can show a hint
    inline.
    """
    return entrypoint_processor.validate_smiles(body.smiles)


class ValidateSmilesBatchRequest(BaseModel):
    smiles_list: list[str] = Field(max_length=100)


@router.post("/api/validate-smiles-batch")
def api_validate_smiles_batch(body: ValidateSmilesBatchRequest):
    """``/api/validate-smiles`` for up to 100 SMILES, answered in order; an over-long line is invalid."""
    return [entrypoint_processor.validate_smiles(s) if len(s) <= MAX_SMILES_LEN
            else entrypoint_processor.invalid_smiles(TOO_LONG) for s in body.smiles_list]


@router.get("/api/advanced-defaults")
def api_advanced_defaults(identity: Identity = Depends(current_identity)):
    """The config defaults and choices of the Advanced settings, for the submit form."""
    settings = get_active_settings()
    return {"advanced": advanced_settings.defaults(settings), "choices": advanced_settings.CHOICES,
            "imag_freq_tolerance": SubmitRequest.model_fields["imag_freq_tolerance"].default,
            "orca_versions": sorted(settings.orca.versions), "orca_version": settings.orca.default_version}


@router.get("/api/submit-defaults")
def api_submit_defaults(project: str = "default", identity: Identity = Depends(current_identity)):
    """Headers, Advanced settings and ORCA version a Submit naming none of them gets in *project*."""
    return service.submit_defaults(identity, project)


def _spec(body: SubmitRequest, **fields) -> Submission:
    """*body* as the verb's Submission: only the fields it set, so check_options still sees which."""
    return Submission(**({name: getattr(body, name) for name in body.model_fields_set} | fields))


def _queued(out: dict) -> list[dict]:
    return [{"queue_id": q["queue_id"], "smiles": q["smiles"]} for q in out["queued"]]


def _rejected(out: dict) -> list[dict]:
    return [{"smiles": r["smiles"], "detail": r["detail"], "code": r["code"]} for r in out["rejected"]]


@router.post("/api/submit")
def api_submit(body: SubmitRequest, identity: Identity = Depends(current_identity)):
    """Submit a new molecule to the calculation queue.

    Accepting a submission is a single INSERT into ``calculation_entrypoints``
    -- it never waits on SLURM, on the queue depth, or on anything the worker
    is doing. Whether the work can start now is the controller's problem, not
    the caller's.
    """
    out = service.submit(identity, _spec(body))
    [entry] = out["queued"]
    # The caller sent a bare name: say which namespace it landed in.
    return {"queue_id": entry["queue_id"], "smiles": entry["smiles"], "status": "queued", "project": out["project"],
            "author": identity.username, "time_created": entry["time_created"], "method": out["method"]}


@router.get("/api/projects/{name}/extend-info")
def api_extend_info(name: ProjectName, identity: Identity = Depends(current_identity)):
    """What the project's molecules already have, so Extend can offer only the rest."""
    return service.status(identity, project=name, view="extend")


@router.post("/api/projects/{name}/extend")
def api_extend(name: ProjectName, body: SubmitBatchRequest, identity: Identity = Depends(current_identity)):
    """Queue an extension of the project's molecules (all, or ``smiles_list``) with *body*'s categories and states.

    Runs under the project's own headers; each molecule gains only what it lacks.
    """
    out = service.submit(identity, _spec(body, project=name, extend=True))
    return {"project": name, "queued": _queued(out), "rejected": _rejected(out), "skipped": out["skipped"]}


@router.post("/api/submit-batch")
def api_submit_batch(body: SubmitBatchRequest, identity: Identity = Depends(current_identity)):
    """Queue many molecules under one set of options, in one transaction.

    The single-molecule endpoint is fine for a handful, but a library-sized
    campaign submitted one HTTP request at a time pays a SQLite commit per
    molecule and competes with the worker for the write lock on every one of
    them. Here the whole batch is one commit.

    Rejections do not fail the request: every SMILES is reported individually
    so the caller can log what was refused and keep the rest.
    """
    out = service.submit(identity, _spec(body, smiles=""))
    rejected = _rejected(out)
    return {"queued": _queued(out), "rejected": rejected, "project": out["project"], "author": identity.username,
            "counts": {"queued": len(out["queued"]), "rejected": len(rejected)}, "method": out["method"]}
