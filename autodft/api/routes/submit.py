"""Submission routes: SMILES validation, submit, submit-batch and extend."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlmodel import case, col, func, select

from autodft import categories
from autodft.api import project_jobs
from autodft.api.identity import Identity, current_identity, resolve_project
from autodft.api.routes.common import get_active_settings, reject_bad_project
from autodft.api.submission import (
    SubmitBatchRequest,
    SubmitRequest,
    category_flags,
    conformers_error,
    header_access_error,
    new_entrypoint,
    priority_error,
    reject_reason,
    resolved_headers,
    submission_advanced,
    submission_owner,
    target_project,
    tolerance_error,
)
from autodft.db import get_session
from autodft.engine import entrypoint_processor
from autodft.extraction.results import imaginary_cutoff
from autodft.models import CalculationEntrypoint, ComputationHeader, Molecule, MoleculeState
from autodft.qm.orca import advanced as advanced_settings
from autodft.qm.orca.advanced import stored_method_settings

router = APIRouter()


class ValidateSmilesRequest(BaseModel):
    smiles: str = Field(max_length=512)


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
    """``/api/validate-smiles`` for up to 100 SMILES, answered in order; a line over 512 characters is invalid."""

    return [entrypoint_processor.validate_smiles(s) if len(s) <= 512 else entrypoint_processor.invalid_smiles("SMILES too long (>512).")
            for s in body.smiles_list]


@router.get("/api/advanced-defaults")
def api_advanced_defaults(identity: Identity = Depends(current_identity)):
    """The config defaults and choices of the Advanced settings, for the submit form."""

    return {"advanced": advanced_settings.defaults(get_active_settings()), "choices": advanced_settings.CHOICES,
            "imag_freq_tolerance": 0.0}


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
    from autodft.api import project_jobs

    bad = priority_error(identity, body) or tolerance_error(body) or conformers_error(body)
    if bad is not None:
        return bad
    with get_session() as session:
        forbidden = header_access_error(session, identity, body)
        if forbidden is not None:
            return forbidden
        headers = resolved_headers(session, body)
        advanced, detail = submission_advanced(session, body, target_project(session, identity, body), headers)
        if detail is not None:
            return JSONResponse(status_code=400, content={"detail": detail})
        detail, check = reject_reason(body, body.smiles, headers, advanced)
        if detail is not None:
            return JSONResponse(
                status_code=400, content={"detail": detail, "validation": check},
            )
        flags = category_flags(body)
        if categories.NBO_NEEDED & categories.requested(flags):
            unavailable = categories.nbo_unavailable(get_active_settings())
            if unavailable:
                return JSONResponse(
                    status_code=400, content={"detail": unavailable, "validation": check},
                )
        project_name, author = submission_owner(session, identity, body)
        conflict = categories.existing_conflict(
            session, project_name, check["canonical"], categories.requested(flags),
            {**categories.options(flags), categories.ESD_HT: bool(flags.get(categories.ESD_HT))}, advanced, headers,
        )
        if conflict:
            return JSONResponse(
                status_code=400, content={"detail": conflict, "validation": check},
            )
        try:
            project_jobs.assert_no_active_job(session, project_name)
        except project_jobs.JobInProgress as exc:
            return JSONResponse(status_code=409, content={"detail": str(exc)})
        entry = new_entrypoint(session, body, body.smiles, project_name, author, headers, advanced)
        session.add(entry)
        session.commit()
        session.refresh(entry)

        return {
            "id": entry.id,
            "smiles": entry.smiles,
            "status": "queued",
            # Echoed because the caller sent a *bare* name and the server
            # qualified it. Without this a script cannot tell which
            # namespace its work landed in without a second request.
            "project": project_name,
            "author": author,
            "time_created": entry.time_created.isoformat() if entry.time_created else None,
        }


def _extend_scope(session, name: str) -> dict:
    """What a project's molecules already have, for Extend: headers, Advanced settings, categories, states, options."""
    from autodft.extraction.results import imaginary_cutoff

    molecules = session.exec(select(Molecule).where(Molecule.project_name == name)).all()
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
def api_extend_info(name: str, identity: Identity = Depends(current_identity)):
    """What the project's molecules already have, so Extend can offer only the rest."""
    bad = reject_bad_project(name)
    if bad is not None:
        return bad
    with get_session() as session:
        name = resolve_project(session, identity, name)
        return _extend_scope(session, name)


@router.post("/api/projects/{name}/extend")
def api_extend(name: str, body: SubmitBatchRequest, identity: Identity = Depends(current_identity)):
    """Queue an extension of the project's molecules (all, or ``smiles_list``) with *body*'s categories and states.

    Runs under the project's own headers; each molecule gains only what it lacks.
    """
    from autodft.api import project_jobs

    bad = (reject_bad_project(name) or priority_error(identity, body) or tolerance_error(body)
           or conformers_error(body))
    if bad is not None:
        return bad
    if body.advanced is not None:
        return JSONResponse(status_code=400, content={
            "detail": "An extension runs at the project's own Advanced settings; send no advanced."})
    with get_session() as session:
        name = resolve_project(session, identity, name)
        scope = _extend_scope(session, name)
        if not scope["extendable"]:
            return JSONResponse(status_code=400, content={"detail": scope["reason"]})
        if not identity.is_admin and any(
            h and session.get(ComputationHeader, h["id"]).deleted for h in scope["headers"].values()
        ):
            return JSONResponse(status_code=400, content={"detail": entrypoint_processor.EXTEND_DELETED_HEADER})
        try:
            project_jobs.assert_no_active_job(session, name)
        except project_jobs.JobInProgress as exc:
            return JSONResponse(status_code=409, content={"detail": str(exc)})
        headers = tuple(h["text"] if h else None for h in (scope["headers"][k] for k in
                                                            ("confsearch", "optimization", "singlepoint")))
        advanced = scope["advanced"]
        wanted = categories.requested(category_flags(body))
        states = {d for d, key in _EXTEND_STATES if getattr(body, key.lower())}
        known = set(scope["smiles"])
        accepted, rejected, skipped = [], [], []
        queued_now: set = set()
        for smiles in body.smiles_list or scope["smiles"]:
            if len(smiles) > 512:
                # As in submit-batch: RDKit overflows the C stack on very long input.
                rejected.append({"smiles": smiles[:120], "detail": "SMILES too long (>512)."})
                continue
            detail, check = reject_reason(body, smiles, headers, advanced)
            if detail is None and check["canonical"] not in known:
                detail = f"{smiles} is not an unarchived molecule of {name}."
            added: set = set()
            if detail is None:
                detail, added = categories.extension(session, name, check["canonical"], wanted)
            if detail is not None:
                rejected.append({"smiles": smiles, "detail": detail})
                continue
            if not added and states <= _state_descriptions(session, name, check["canonical"]):
                skipped.append(smiles)
                continue
            if check["canonical"] in queued_now or _extend_waiting(session, name, check["canonical"], added, states):
                skipped.append(smiles)
                continue
            queued_now.add(check["canonical"])
            entry = new_entrypoint(session, body, check["canonical"], name, identity.username, headers, advanced)
            entry.request_metadata = json.dumps({**json.loads(entry.request_metadata), "extend": True})
            accepted.append((smiles, entry))
        # Added only now: an add inside the loop autoflushes on the next query and holds the write lock.
        session.add_all(entry for _, entry in accepted)
        session.commit()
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
        .where(Molecule.project_name == project, Molecule.smiles == canonical)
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
    bad = priority_error(identity, body) or tolerance_error(body) or conformers_error(body)
    if bad is not None:
        return bad

    accepted: list[tuple[str, CalculationEntrypoint]] = []
    rejected: list[dict] = []

    from autodft.api import project_jobs

    with get_session() as session:
        forbidden = header_access_error(session, identity, body)
        if forbidden is not None:
            return forbidden
        headers = resolved_headers(session, body)
        project_name, author = submission_owner(session, identity, body)
        try:
            project_jobs.assert_no_active_job(session, project_name)
        except project_jobs.JobInProgress as exc:
            return JSONResponse(status_code=409, content={"detail": str(exc)})
        flags = category_flags(body)
        wanted = categories.requested(flags)
        if categories.NBO_NEEDED & wanted:
            unavailable = categories.nbo_unavailable(get_active_settings())
            if unavailable:
                return JSONResponse(status_code=400, content={"detail": unavailable})
        advanced, detail = submission_advanced(session, body, project_name, headers)
        if detail is not None:
            return JSONResponse(status_code=400, content={"detail": detail})
        requested_options = {**categories.options(flags), categories.ESD_HT: bool(flags.get(categories.ESD_HT))}
        for smiles in body.smiles_list:
            if len(smiles) > 512:
                # Matches the bound on SubmitRequest.smiles: RDKit's parser
                # overflows the C stack on very long input, and it runs in a
                # thread of the controller process.
                rejected.append({"smiles": smiles[:120], "detail": "SMILES too long (>512)."})
                continue
            detail, check = reject_reason(body, smiles, headers, advanced)
            if detail is None:
                detail = categories.existing_conflict(
                    session, project_name, check["canonical"], wanted, requested_options, advanced, headers,
                )
            if detail is not None:
                rejected.append({"smiles": smiles, "detail": detail})
                continue
            entry = new_entrypoint(session, body, smiles, project_name, author, headers, advanced)
            accepted.append((smiles, entry))

        # Added only now: an add inside the loop autoflushes on the next query and holds the write lock.
        session.add_all(entry for _, entry in accepted)
        session.commit()

        return {
            "queued": [
                {"id": entry.id, "smiles": smiles} for smiles, entry in accepted
            ],
            "rejected": rejected,
            "project": project_name,
            "author": author,
            "counts": {"queued": len(accepted), "rejected": len(rejected)},
        }
