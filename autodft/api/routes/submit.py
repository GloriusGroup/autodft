"""Submission routes: SMILES validation, submit, submit-batch and extend."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlmodel import case, col, func, select

from autodft import categories
from autodft.api.identity import Identity, current_identity
from autodft.api.routes.common import ProjectName
from autodft.api.submission import (
    SubmissionRefused,
    SubmitBatchRequest,
    SubmitRequest,
    category_flags,
    check_header_access,
    check_nbo,
    check_options,
    conflict_reason,
    new_entrypoint,
    plan_batch,
    queue_entries,
    reject_reason,
    resolved_headers,
    submission_advanced,
    submission_orca_version,
    target_project,
)
from autodft.config import get_active_settings
from autodft.db import get_session
from autodft.engine import entrypoint_processor
from autodft.engine.entrypoint_processor import MAX_SMILES_LEN, TOO_LONG
from autodft.extraction.results import imaginary_cutoff
from autodft.models import CalculationEntrypoint, ComputationHeader, Molecule, MoleculeState
from autodft.models.molecule import species
from autodft.qm.orca import advanced as advanced_settings
from autodft.qm.orca import versions
from autodft.qm.orca.advanced import stored_method_settings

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


@router.post("/api/submit")
def api_submit(
    body: SubmitRequest, identity: Identity = Depends(current_identity),
):
    """Submit a new molecule to the calculation queue.

    Accepting a submission is a single INSERT into ``calculation_entrypoints``
    -- it never waits on SLURM, on the queue depth, or on anything the worker
    is doing. Whether the work can start now is the controller's problem, not
    the caller's.
    """
    try:
        check_options(body, identity.is_admin)
        with get_session() as session:
            check_header_access(session, identity.is_admin, body)
            headers = resolved_headers(session, body)
            project = target_project(identity.username, body)
            advanced = submission_advanced(session, body, project, headers)
            orca_version = submission_orca_version(body)
            detail, check = reject_reason(body, body.smiles, headers, advanced)
            if detail is not None:
                raise SubmissionRefused(detail, validation=check)
            try:
                check_nbo(body)
            except SubmissionRefused as exc:
                exc.validation = check
                raise
            conflict = conflict_reason(session, body, project, check["canonical"], headers, advanced, orca_version)
            if conflict is not None:
                raise SubmissionRefused(conflict, validation=check)
            entry = new_entrypoint(body, body.smiles, project, identity.username, headers, advanced, orca_version)
            queue_entries(session, project, [entry], owner=identity.username)
            session.refresh(entry)
            return {
                "id": entry.id,
                "smiles": entry.smiles,
                "status": "queued",
                # The caller sent a bare name: say which namespace it landed in.
                "project": project,
                "author": identity.username,
                "time_created": entry.time_created.isoformat() if entry.time_created else None,
            }
    except SubmissionRefused as exc:
        return exc.response()


def _extend_scope(session, name: str) -> dict:
    """What a project's molecules already have, for Extend: headers, Advanced settings, categories, states, options."""
    molecules = session.exec(select(Molecule).where(Molecule.project_name == name, species())).all()
    live = [m for m in molecules if not m.archived]
    ids = [m.id for m in live]
    states = session.exec(select(MoleculeState).where(col(MoleculeState.molecule_id).in_(ids))).all() if ids else []
    s0 = [st for st in states if st.description == "S0"]
    header_sets = {(st.confsearch_header_id, st.optimization_header_id, st.singlepoint_header_id) for st in s0}
    headers = None
    if len(header_sets) == 1:
        rows = [session.get(ComputationHeader, hid) if hid is not None else None for hid in next(iter(header_sets))]
        headers = dict(zip(("confsearch", "optimization", "singlepoint"),
                           ({"id": r.id, "text": r.header_text} if r else None for r in rows)))
    tolerances = {imaginary_cutoff(st) for st in s0}
    orca_versions = sorted({versions.of(json.loads(st.metadata_json or "{}")) for st in s0})
    have: dict[str, int] = {}
    options: dict = {}
    first: dict = {}
    method_sets = []
    for st in s0:
        metadata = json.loads(st.metadata_json) if st.metadata_json else {}
        first = first or metadata
        settings = stored_method_settings(metadata)
        if settings not in method_sets:
            method_sets.append(settings)
        for key in categories.requested(metadata):
            have[key] = have.get(key, 0) + 1
            if key not in options:
                options[key] = {name: metadata.get(name, default)
                                for name, default in categories.OPTIONS.get(key, {}).items()}
                if key == categories.ESD:
                    options[key][categories.ESD_HT] = bool(metadata.get(categories.ESD_HT))
    counts: dict[str, int] = {}
    conformers: dict[str, int] = {"S0": first.get("max_conformers_S0", 1)}
    for st in states:
        metadata = json.loads(st.metadata_json) if st.metadata_json else {}
        # ESD's own triplet "T1" (ESD without request_T1) is the molecule's T1 as well.
        if st.description in ("T1", "ox", "red"):
            counts[st.description] = counts.get(st.description, 0) + 1
            if not metadata.get("esd_role"):
                conformers.setdefault(st.description, metadata.get(f"max_conformers_{st.description}", 1))
    n = len(live)

    def share(count: int) -> str:
        return "all" if n and count == n else "some" if count else "none"

    reason = None
    if not live:
        reason = "The project has no molecules left to extend (all archived)." if molecules else "The project is empty."
    elif headers is None:
        reason = "The project's molecules use more than one header set; extend is only possible with one."
    elif len(method_sets) > 1:
        reason = ("The project's molecules use more than one set of Advanced method settings; "
                  "extend is only possible with one.")
    return {
        "project": name,
        "molecules": n,
        "archived": len(molecules) - n,
        "extendable": reason is None,
        "reason": reason,
        "headers": headers,
        # Each extension takes its own S0's; None for a legacy project.
        "advanced": first.get("advanced"),
        # The ORCA versions the molecules run on; each extension keeps its own molecule's.
        "orca_versions": orca_versions,
        # S0's cutoff, which each extension keeps; None when the molecules differ.
        "imag_freq_tolerance": next(iter(tolerances)) if len(tolerances) == 1 else None,
        "categories": {key: share(have.get(key, 0)) for key in categories.CATEGORIES},
        "options": options,
        "states": {d: share(counts.get(d, 0)) for d in ("T1", "ox", "red")},
        "max_conformers": conformers,
        "settings": {
            "request_singlepoint_vertical_excitations": first.get("request_singlepoint_vertical_excitations", True),
            "request_confsearch": bool(headers and headers["confsearch"]),
        },
        "submit_only": list(categories.SUBMIT_ONLY),
        "smiles": [m.smiles for m in live],
    }


@router.get("/api/projects/{name}/extend-info")
def api_extend_info(name: ProjectName):
    """What the project's molecules already have, so Extend can offer only the rest."""
    with get_session() as session:
        return _extend_scope(session, name)


@router.post("/api/projects/{name}/extend")
def api_extend(name: ProjectName, body: SubmitBatchRequest, identity: Identity = Depends(current_identity)):
    """Queue an extension of the project's molecules (all, or ``smiles_list``) with *body*'s categories and states.

    Runs under the project's own headers; each molecule gains only what it lacks.
    """
    try:
        check_options(body, identity.is_admin)
    except SubmissionRefused as exc:
        return exc.response()
    if body.advanced is not None:
        return JSONResponse(status_code=400, content={
            "detail": "An extension runs at the project's own Advanced settings; send no advanced."})
    if body.orca_version is not None:
        return JSONResponse(status_code=400, content={
            "detail": "An extension runs on each molecule's own ORCA version; send no orca_version."})
    with get_session() as session:
        scope = _extend_scope(session, name)
        if not scope["extendable"]:
            return JSONResponse(status_code=400, content={"detail": scope["reason"]})
        if not identity.is_admin and any(
            h and session.get(ComputationHeader, h["id"]).deleted for h in scope["headers"].values()
        ):
            return JSONResponse(status_code=400, content={"detail": entrypoint_processor.EXTEND_DELETED_HEADER})
        headers = tuple(h["text"] if h else None for h in (scope["headers"][k] for k in
                                                            ("confsearch", "optimization", "singlepoint")))
        advanced = scope["advanced"]
        wanted = categories.requested(category_flags(body))
        states = {d for d, key in _EXTEND_STATES if getattr(body, key.lower())}
        known = set(scope["smiles"])
        accepted, rejected, skipped = [], [], []
        queued_now: set = set()
        for smiles in body.smiles_list or scope["smiles"]:
            detail, check = reject_reason(body, smiles, headers, advanced)
            if detail is None and check["canonical"] not in known:
                detail = f"{smiles} is not an unarchived molecule of {name}."
            added: set = set()
            if detail is None:
                detail, added = categories.extension(session, name, check["canonical"], wanted)
            if detail is not None:
                rejected.append(_rejection(smiles, detail))
                continue
            if not added and states <= _state_descriptions(session, name, check["canonical"]):
                skipped.append(smiles)
                continue
            if check["canonical"] in queued_now or _extend_waiting(session, name, check["canonical"], added, states):
                skipped.append(smiles)
                continue
            queued_now.add(check["canonical"])
            entry = new_entrypoint(body, check["canonical"], name, identity.username, headers, advanced)
            entry.request_metadata = json.dumps({**json.loads(entry.request_metadata), "extend": True})
            accepted.append((smiles, entry))
        try:
            # Added only now: an add inside the loop autoflushes on the next query and holds the write lock.
            queue_entries(session, name, [entry for _, entry in accepted])
        except SubmissionRefused as exc:
            return exc.response()
        return {
            "project": name,
            "queued": [{"id": entry.id, "smiles": smiles} for smiles, entry in accepted],
            "rejected": rejected,
            "skipped": skipped,
        }


_EXTEND_STATES = (("T1", "request_T1"), ("ox", "request_ox"), ("red", "request_red"))


def _extend_waiting(session, project: str, canonical: str, added: set, states: set) -> bool:
    """Whether an unprocessed extend entrypoint of *project* already covers *added* and *states*."""
    meta = col(CalculationEntrypoint.request_metadata)
    for entry in session.exec(select(CalculationEntrypoint).where(
        CalculationEntrypoint.smiles == canonical, col(CalculationEntrypoint.time_started).is_(None),
        case((func.json_valid(meta), func.json_extract(meta, "$.project_name"))) == project,
    )).all():
        stored = json.loads(entry.request_metadata)
        have = {d for d, key in _EXTEND_STATES if stored.get(key)}
        if stored.get("extend") and added <= categories.requested(stored) and states <= have:
            return True
    return False


def _state_descriptions(session, project: str, canonical: str) -> set[str]:
    """The state descriptions *canonical* already has in *project*."""
    return set(session.exec(
        select(MoleculeState.description).join(Molecule, Molecule.id == MoleculeState.molecule_id)
        .where(Molecule.project_name == project, species(), Molecule.smiles == canonical)
    ).all())


@router.post("/api/submit-batch")
def api_submit_batch(
    body: SubmitBatchRequest, identity: Identity = Depends(current_identity),
):
    """Queue many molecules under one set of options, in one transaction.

    The single-molecule endpoint is fine for a handful, but a library-sized
    campaign submitted one HTTP request at a time pays a SQLite commit per
    molecule and competes with the worker for the write lock on every one of
    them. Here the whole batch is one commit.

    Rejections do not fail the request: every SMILES is reported individually
    so the caller can log what was refused and keep the rest.
    """
    if not body.smiles_list:
        return JSONResponse(
            status_code=400,
            content={"detail": "smiles_list is empty; nothing to queue."},
        )
    try:
        with get_session() as session:
            project, accepted, refused = plan_batch(
                session, body, identity.username, body.smiles_list, identity.is_admin)
            # Added only now: an add inside the loop autoflushes on the next query and holds the write lock.
            queue_entries(session, project, [entry for _, entry, _ in accepted], owner=identity.username)
            queued = [{"id": entry.id, "smiles": smiles} for smiles, entry, _ in accepted]
    except SubmissionRefused as exc:
        return exc.response()
    rejected = [_rejection(smiles, detail) for smiles, detail in refused]
    return {
        "queued": queued,
        "rejected": rejected,
        "project": project,
        "author": identity.username,
        "counts": {"queued": len(accepted), "rejected": len(rejected)},
    }


def _rejection(smiles: str, detail: str) -> dict:
    """One refused line of a batch; an over-long SMILES is cut short in the reply."""
    return {"smiles": smiles[:120] if len(smiles) > MAX_SMILES_LEN else smiles, "detail": detail}
