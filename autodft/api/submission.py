"""A submission's schema and checks, shared by the API and the CLI."""

from __future__ import annotations

import json
from typing import Any, Optional

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlmodel import select

from autodft import accounts, categories, paths
from autodft.api.identity import Identity
from autodft.api.routes.common import get_active_settings
from autodft.engine import entrypoint_processor, nmr_references
from autodft.models import CalculationEntrypoint, ComputationHeader
from autodft.qm.orca import advanced as advanced_settings
from autodft.qm.orca.defaults import (
    DEFAULT_HEADER_CONFSEARCH,
    DEFAULT_HEADER_OPTIMIZATION,
    DEFAULT_HEADER_SINGLEPOINT,
)
from autodft.qm.orca.parser import IMAG_FREQ_TOLERANCE_MIN


class SubmitRequest(BaseModel):
    # Unknown fields ignored, but kept so tolerance_error can name strict_convergence.
    model_config = ConfigDict(extra="allow")

    # Bounded: RDKit's SMILES parser overflows the C stack on very long
    # input and takes the whole process down with it -- and the dashboard
    # runs in a thread of the pipeline worker, so that kills the controller.
    smiles: str = Field(max_length=512)
    project: str = "default"
    # Accepted and IGNORED: the author recorded in request_metadata as
    # `project_author` is always the calling account's username. The field
    # survives only so pre-accounts scripts that still send it are not
    # rejected with a 422. See `submission_owner`.
    author: str = "web"
    priority: int = 10
    request_t1: bool = False
    request_ox: bool = False
    request_red: bool = False
    skip_confsearch: bool = False
    # T1, ox and red start from S0's lowest conformer instead of their own conformer search.
    seed_from_s0: bool = False
    # S0's vertical singlepoints run on its lowest conformer only.
    verticals_lowest_s0: bool = False
    # kcal/mol: keep the lowest conformer plus the N-1 most diverse within it, not the N lowest.
    conformer_diversity_window: Optional[float] = None
    request_optimization: bool = True
    request_singlepoint: bool = True
    # Singlepoint vertical excitations (ox / red / spin-flip). On by
    # default — matches the legacy `submit_to_db_*.py` scripts.
    request_singlepoint_vertical_excitations: bool = True
    # Per-state conformer limit. Default 1 per requested state (the
    # cheapest sensible run). max_conformers_S0 doubles as the global
    # fallback for any state whose specific limit isn't passed.
    max_conformers_S0: int = 1
    max_conformers_T1: int = 1
    max_conformers_ox: int = 1
    max_conformers_red: int = 1
    # Legacy single field, kept for backwards-compat. When set, it is
    # used as the per-state default if the more specific fields are
    # left at their default of 1.
    max_conformers: Optional[int] = None
    # Opt-in categories (autodft.categories). Only submissions that set one
    # ever take its code path.
    request_esd: bool = False
    request_esd_ht: bool = False
    request_spec_uvvis: bool = False
    request_spec_ir: bool = False
    request_spec_nmr: bool = False
    request_densities: bool = False
    request_singlepoint_nbo: bool = False
    request_sp_reactivity: bool = False
    # Settings of the categories above; recorded only when the category is.
    uvvis_nroots: int = 20
    uvvis_tda: bool = False
    nmr_nuclei: list[str] = Field(default_factory=lambda: ["H", "C", "F"])
    nmr_method: str = "singlepoint"
    # Cores and MB per core of a dh NMR job (recommended 12 x 6000).
    nmr_dh_nprocs: int = 12
    nmr_dh_maxcore: int = 6000
    # 1H/13C reference compound: "chcl3" (default) or "tms".
    nmr_reference: str = "chcl3"
    esd_tn_window_ev: float = 0.3
    esd_temperature_k: float = 298.15
    esd_ic: bool = False
    # With request_esd_ht: "all" rates or only the S1 ones ("s1"); HT jobs at the
    # singlepoint ("sp") or the optimisation ("opt") level.
    esd_ht_scope: str = "all"
    esd_ht_method: str = "sp"
    # Every optimisation fails on any imaginary mode below this (cm^-1, -300 to 0).
    imag_freq_tolerance: float = 0.0
    # {confsearch|optimization|singlepoint: {setting: value}}; checked by advanced.resolve (400).
    advanced: Any = None
    density_eldens: bool = True
    density_spindens: bool = True
    density_grid: int = 75
    density_eldens_file: str = "ElDens.cube"
    density_spindens_file: str = "SpinDens.cube"
    nbo_keywords: str = ""
    # For each slot you can pass either the raw header text OR the integer
    # ID of a stored ComputationHeader. ID takes precedence.
    header_confsearch: Optional[str] = None
    header_optimization: Optional[str] = None
    header_singlepoint: Optional[str] = None
    header_confsearch_id: Optional[int] = None
    header_optimization_id: Optional[int] = None
    header_singlepoint_id: Optional[int] = None

    @field_validator("project")
    @classmethod
    def _check_project(cls, value: str) -> str:
        # The project name becomes a directory name under the data root and
        # a path segment in several routes, so it is constrained here rather
        # than at each use site.

        return paths.validate_project_name(value)


def category_flags(body: SubmitRequest) -> dict:
    """The category part of *body*, keyed as in ``request_metadata``."""

    return {
        categories.ESD: body.request_esd,
        categories.ESD_HT: body.request_esd_ht,
        categories.UVVIS: body.request_spec_uvvis,
        categories.IR: body.request_spec_ir,
        categories.NMR: body.request_spec_nmr,
        categories.DENSITIES: body.request_densities,
        categories.NBO: body.request_singlepoint_nbo,
        categories.REACTIVITY: body.request_sp_reactivity,
        "uvvis_nroots": body.uvvis_nroots,
        "uvvis_tda": body.uvvis_tda,
        "nmr_nuclei": body.nmr_nuclei,
        "nmr_method": body.nmr_method,
        "nmr_dh_nprocs": body.nmr_dh_nprocs,
        "nmr_dh_maxcore": body.nmr_dh_maxcore,
        "nmr_reference": body.nmr_reference,
        "esd_tn_window_ev": body.esd_tn_window_ev,
        "esd_temperature_k": body.esd_temperature_k,
        "esd_ic": body.esd_ic,
        "esd_ht_scope": body.esd_ht_scope,
        "esd_ht_method": body.esd_ht_method,
        "density_eldens": body.density_eldens,
        "density_spindens": body.density_spindens,
        "density_grid": body.density_grid,
        "density_eldens_file": body.density_eldens_file,
        "density_spindens_file": body.density_spindens_file,
        "nbo_keywords": body.nbo_keywords,
        "request_optimization": body.request_optimization,
        "request_singlepoint": body.request_singlepoint,
    }


def resolved_headers(session, body: SubmitRequest) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """(confsearch, optimization, singlepoint) header text for *body*.

    A stored header's id wins over raw text, which wins over the default.
    """

    def _resolve(text_in: Optional[str], id_in: Optional[int], default: Optional[str]) -> Optional[str]:
        if id_in is not None:
            row = session.get(ComputationHeader, id_in)
            if row is not None:
                return row.header_text
        if text_in:
            return text_in
        return default

    return (
        _resolve(body.header_confsearch, body.header_confsearch_id,
                 None if body.skip_confsearch else DEFAULT_HEADER_CONFSEARCH),
        _resolve(body.header_optimization, body.header_optimization_id,
                 DEFAULT_HEADER_OPTIMIZATION),
        _resolve(body.header_singlepoint, body.header_singlepoint_id,
                 DEFAULT_HEADER_SINGLEPOINT),
    )


def header_access_error(session, identity: Identity, body: SubmitRequest) -> Optional[JSONResponse]:
    """For a non-admin *body*: 400 for a deleted header (by id or text), 403 for header text not stored, else None."""

    if identity.is_admin:
        return None
    defaults = {DEFAULT_HEADER_CONFSEARCH, DEFAULT_HEADER_OPTIMIZATION, DEFAULT_HEADER_SINGLEPOINT}
    for slot in ("confsearch", "optimization", "singlepoint"):
        text = getattr(body, f"header_{slot}")
        header_id = getattr(body, f"header_{slot}_id")
        row = session.get(ComputationHeader, header_id) if header_id is not None else None
        if row is not None:
            if row.deleted:
                return JSONResponse(status_code=400, content={
                    "detail": f"header_{slot}_id: header #{row.id} was deleted; pick another."})
            continue
        if not text:
            continue
        rows = session.exec(select(ComputationHeader).where(ComputationHeader.header_text == text)).all()
        if any(not r.deleted for r in rows) or text in defaults:
            continue
        if rows:
            return JSONResponse(status_code=400, content={
                "detail": f"header_{slot}: header #{rows[0].id} with this text was deleted; pick another."})
        return JSONResponse(status_code=403, content={"detail": (
            f"header_{slot}: only the admin account adds header text; "
            f"pick a saved header (header_{slot}_id)."
        )})
    return None


def priority_error(identity: Identity, body: SubmitRequest) -> Optional[JSONResponse]:
    """A 400 for a non-admin sending a non-default priority, or an admin priority outside 1..1000, else None."""
    if identity.is_admin:
        if not 1 <= body.priority <= 1000:
            return JSONResponse(status_code=400, content={"detail": "priority must be between 1 and 1000."})
    elif body.priority != SubmitRequest.model_fields["priority"].default:
        return JSONResponse(status_code=400, content={"detail": "Only admin can set priority."})
    return None


def tolerance_error(body: SubmitRequest) -> Optional[JSONResponse]:
    """A 400 when *body*'s imag_freq_tolerance is out of range or it sends strict_convergence, else None."""

    if "strict_convergence" in (body.model_extra or {}):
        return JSONResponse(status_code=400, content={"detail": (
            "strict_convergence was replaced by imag_freq_tolerance (cm-1, "
            f"{IMAG_FREQ_TOLERANCE_MIN:g} to 0; 0 fails any imaginary mode)."
        )})
    if IMAG_FREQ_TOLERANCE_MIN <= body.imag_freq_tolerance <= 0:
        return None
    return JSONResponse(status_code=400, content={"detail": (
        f"imag_freq_tolerance must be between {IMAG_FREQ_TOLERANCE_MIN:g} and 0 cm-1 "
        f"(got {body.imag_freq_tolerance:g})."
    )})


def conformers_error(body: SubmitRequest) -> Optional[JSONResponse]:
    """A 400 for a negative conformer limit (0 asks for none) or a diversity window not above 0, else None."""
    for name in ("max_conformers_S0", "max_conformers_T1", "max_conformers_ox", "max_conformers_red",
                 "max_conformers"):
        value = getattr(body, name)
        if value is not None and value < 0:
            return JSONResponse(status_code=400, content={"detail": f"{name} must be 0 or more (got {value})."})
    window = body.conformer_diversity_window
    if window is not None and not window > 0:
        return JSONResponse(status_code=400, content={"detail": f"conformer_diversity_window must be above 0 kcal/mol (got {window:g})."})
    return None


def submission_advanced(session, body: SubmitRequest, project: str, headers) -> tuple[Optional[dict], Optional[str]]:
    """*body*'s resolved ``advanced`` (None in legacy mode), or ``(None, error)``.

    Without ``advanced``, a submission to a project whose legacy S0 states use
    exactly *headers* stays legacy; every other one gets the config defaults.
    """
    from autodft.qm.orca import advanced

    if body.advanced is None and entrypoint_processor.legacy_submission(session, project, headers):
        return None, None
    return advanced_settings.for_submission(body.advanced, headers, get_active_settings())


def target_project(session, identity: Identity, body: SubmitRequest) -> str:
    """The qualified project *body* goes to, without creating it (see ``submission_owner``)."""

    user = accounts.get_user_by_username(session, identity.username)
    return accounts.qualify(user.username, bare_project(body)) if user is not None else body.project


def bare_project(body: SubmitRequest) -> str:
    """*body*'s project name, or a 400 when it is not bare (an account qualifies it with its own name)."""

    try:
        return accounts.validate_project_name(body.project)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


def reject_reason(body: SubmitRequest, smiles: str, headers,
                   advanced: Optional[dict] = None) -> tuple[Optional[str], dict]:
    """Why *smiles* cannot be queued under *body*'s options (None if it can),
    with the validation result."""
    from autodft.engine.entrypoint_processor import validate_smiles

    check = entrypoint_processor.validate_smiles(smiles)
    if not check["valid"]:
        return check["error"] or "Invalid SMILES.", check

    # A diradical is only ever calculated as a triplet -- see the matching
    # rule in the entrypoint processor. Refuse here so the caller gets a 400
    # instead of a molecule that fails later in the worker.
    if check["diradical"]:
        extra = [name for name, on in (
            ("request_t1", body.request_t1),
            ("request_ox", body.request_ox),
            ("request_red", body.request_red),
        ) if on]
        if extra:
            return (
                f"{smiles!r} is a diradical and is only calculated in the "
                f"triplet state. Resubmit without {', '.join(extra)}.",
                check,
            )

    # The S0 -> T1 spin change is only defined from a closed-shell reference.
    # Refuse here rather than letting the controller build a state that is
    # either arithmetically impossible (odd electron count with multiplicity
    # 3) or a silent duplicate of S0.
    if body.request_t1 and check["multiplicity"] != 1:
        return (
            f"T1 requires a closed-shell reference, but {smiles!r} has "
            f"multiplicity {check['multiplicity']}. Resubmit without "
            f"request_t1 — ox and red remain available for open-shell "
            f"references.",
            check,
        )

    return categories.rejection(check, category_flags(body), headers[1], headers[2], advanced), check


class SubmitBatchRequest(SubmitRequest):
    """A :class:`SubmitRequest` whose ``smiles`` is a list.

    ``smiles`` is inherited but unused; ``smiles_list`` carries the molecules.
    """

    smiles: str = ""
    smiles_list: list[str] = Field(default_factory=list, max_length=10000)


def submission_owner(session, identity: Identity, body: SubmitRequest) -> tuple[str, str]:
    """The qualified project and the author to record for this submission.

    The author is always the caller's username -- admin included. A
    provenance label anyone may set is not provenance, and an exemption
    for admin is an exemption for whoever holds the shared password. Work
    submitted for someone else is submitted with their key, or labelled
    in the project name. ``body.author`` is accepted and ignored so that
    pre-accounts scripts still post; the real value is echoed back.

    The project name in the body is *bare* and is qualified with the
    caller's namespace, so existing submit scripts keep working unchanged
    and a name someone else already uses is simply the caller's own
    project of that name.
    """

    reserved = nmr_references.reserved_name_error(body.project)
    if reserved:
        raise HTTPException(status_code=400, detail=reserved)

    user = accounts.get_user_by_username(session, identity.username)
    if user is None:
        # No account row: the shared-password admin on a database that has
        # not been bootstrapped. The project name cannot be qualified, but
        # the author is still the caller and not the body.
        if nmr_references.is_reference_project(body.project):
            raise HTTPException(status_code=400,
                                detail=nmr_references.reserved_name_error(nmr_references.REFERENCE_PROJECT))
        return body.project, identity.username

    project = accounts.get_or_create_project(session, user, bare_project(body))
    return project.qualified_name, user.username


def new_entrypoint(
    session, body: SubmitRequest, smiles: str,
    project_name: Optional[str] = None, author: Optional[str] = None,
    headers: Optional[tuple] = None, advanced: Optional[dict] = None,
) -> CalculationEntrypoint:
    """Build (but do not add) the entrypoint row for one SMILES; ``advanced`` None is legacy."""

    # If only the legacy `max_conformers` was supplied, apply it as a
    # blanket override to every state — preserves the old contract.
    legacy = body.max_conformers
    n_s0  = legacy if legacy is not None else body.max_conformers_S0
    n_t1  = legacy if legacy is not None else body.max_conformers_T1
    n_ox  = legacy if legacy is not None else body.max_conformers_ox
    n_red = legacy if legacy is not None else body.max_conformers_red

    request_metadata = {
        "project_name": project_name if project_name is not None else body.project,
        "project_author": author if author is not None else body.author,
        "request_S1": False,
        "request_T1": body.request_t1,
        "request_ox": body.request_ox,
        "request_red": body.request_red,
        "request_confsearch": not body.skip_confsearch,
        "request_optimization": body.request_optimization,
        "request_singlepoint": body.request_singlepoint,
        "request_singlepoint_vertical_excitations": body.request_singlepoint_vertical_excitations,
        "request_singlepoint_nbo": False,
        "imag_freq_tolerance": body.imag_freq_tolerance,
        "max_conformers_S0": n_s0,
        "max_conformers_T1": n_t1,
        "max_conformers_ox": n_ox,
        "max_conformers_red": n_red,
    }
    if body.seed_from_s0:
        request_metadata["seed_from_s0"] = True
    if body.verticals_lowest_s0:
        request_metadata["verticals_lowest_s0"] = True
    if body.conformer_diversity_window is not None:
        request_metadata["conformer_diversity_window"] = body.conformer_diversity_window
    # Only set categories are written, so an unflagged submission's row is
    # exactly what it always was.
    request_metadata.update(categories.snapshot(category_flags(body)))
    if advanced is not None:
        request_metadata["advanced"] = advanced

    h_cs, h_opt, h_sp = headers if headers is not None else resolved_headers(session, body)
    return CalculationEntrypoint(
        smiles=smiles,
        request_metadata=json.dumps(request_metadata),
        priority=body.priority,
        header_confsearch=h_cs,
        header_optimization=h_opt,
        header_singlepoint=h_sp,
    )
