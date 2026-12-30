"""A submission's schema and checks, shared by the API and the CLI."""

from __future__ import annotations

import json
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlmodel import col, select

from autodft import accounts, categories, paths
from autodft.api import project_jobs
from autodft.config import get_active_settings
from autodft.engine import conformer_selection, entrypoint_processor, nmr_references
from autodft.engine.entrypoint_processor import MAX_SMILES_LEN, TOO_LONG
from autodft.models import CalculationEntrypoint, ComputationHeader, Molecule, MoleculeState
from autodft.models.molecule import species
from autodft.models.state import state_metadata
from autodft.qm.orca import advanced as advanced_settings
from autodft.qm.orca import versions
from autodft.refusals import Refused, see
from autodft.qm.orca.defaults import (
    DEFAULT_HEADER_CONFSEARCH,
    DEFAULT_HEADER_OPTIMIZATION,
    DEFAULT_HEADER_SINGLEPOINT,
)
from autodft.qm.orca.parser import IMAG_FREQ_TOLERANCE_MIN


HEADER_SLOTS = ("confsearch", "optimization", "singlepoint")


def _category_default(name: str):
    """The default of a category setting, as ``categories.OPTIONS`` has it."""
    return next(settings[name] for settings in categories.OPTIONS.values() if name in settings)


class SubmissionRefused(Refused):
    """A submission the checks refuse; ``validation`` (extra) is the SMILES check if there was one."""

    code = "invalid_option"


class SubmitRequest(BaseModel):
    # A misspelt option is refused (422), not silently dropped.
    model_config = ConfigDict(extra="forbid")

    smiles: str = Field(max_length=MAX_SMILES_LEN, description="The molecule's SMILES, at most 512 characters; a "
                                                               "radical centre is a bracketed atom")
    project: str = Field("default", description="Bare project name, stored as owner/project in your namespace; "
                                                "Extend and reactions also take owner/project")
    # Kept so pre-accounts scripts still post.
    author: str = Field("web", description="Ignored: the recorded author is always the caller")
    priority: int = Field(10, description="Queue priority 1-1000, higher first; only admin may set other than 10")
    request_t1: bool = Field(False, description="Add the T1 state (closed-shell singlet references only)")
    request_ox: bool = Field(False, description="Add the oxidised state (charge +1)")
    request_red: bool = Field(False, description="Add the reduced state (charge -1)")
    skip_confsearch: bool = Field(False, description="Skip the conformer search; optimise the RDKit geometry directly")
    seed_from_s0: bool = Field(False, description="T1, ox and red start from S0's lowest conformer once S0 is "
                                                  "finished, without their own conformer search")
    verticals_lowest_s0: bool = Field(False, description="S0's vertical singlepoints run on its lowest conformer "
                                                         "only, once S0 is finished")
    conformer_diversity_window: Optional[float] = Field(
        None, description="kcal/mol (> 0): keep the lowest conformer plus the N-1 most diverse (heavy-atom RMSD) "
                          "within it; null: the N lowest")
    request_optimization: bool = Field(True, description="Optimise the conformers (with frequencies); false stops "
                                                         "after the conformer search")
    request_singlepoint: bool = Field(True, description="Energy singlepoint on each optimised conformer; on "
                                                        "extend, unset follows S0 and true adds missing ones")
    request_singlepoint_vertical_excitations: bool = Field(
        True, description="Vertical ox / red / spin-flip singlepoints on each optimised state; on extend, unset "
                          "follows S0")
    max_conformers_S0: int = Field(1, description="Conformers optimised for S0 (0 or more)")
    max_conformers_T1: int = Field(1, description="Conformers optimised for T1 (0 or more)")
    max_conformers_ox: int = Field(1, description="Conformers optimised for ox (0 or more)")
    max_conformers_red: int = Field(1, description="Conformers optimised for red (0 or more)")
    max_conformers: Optional[int] = Field(None, description="Older single limit: when set, it overrides every "
                                                            "max_conformers_* (0 or more)")
    # Opt-in categories (autodft.categories); only submissions that set one take its code path.
    request_esd: bool = Field(False, description="ESD category: ISC/RISC/fluorescence/phosphorescence rates from S1 "
                                                 "and T1 seeded at the lowest S0 conformer")
    request_esd_ht: bool = Field(False, description="With request_esd: Herzberg-Teller for channels with SOCME "
                                                    "below 5 cm-1 (much more expensive, hours to days)")
    request_spec_uvvis: bool = Field(False, description="UV/Vis category: TDDFT absorption on every S0 conformer")
    request_spec_ir: bool = Field(False, description="IR category: spectrum from the S0 optimisation's "
                                                     "frequencies, no extra job")
    request_spec_nmr: bool = Field(False, description="NMR category: shifts of nmr_nuclei on every S0 conformer vs "
                                                      "computed references")
    request_densities: bool = Field(False, description="Densities category: electron/spin density cubes from every "
                                                       "state's energy singlepoint")
    request_singlepoint_nbo: bool = Field(False, description="NBO category: NBO 7 in every state's energy "
                                                             "singlepoint (needs [orca] nbo_exe)")
    request_sp_reactivity: bool = Field(False, description="Reactivity category: Hirshfeld, polarizability, "
                                                           "quadrupole, Wiberg NBO and kept .gbw (needs nbo_exe)")
    # Settings of the categories above; recorded only when the category is.
    uvvis_nroots: int = Field(_category_default("uvvis_nroots"), description="UV/Vis excited states (1-100)")
    uvvis_tda: bool = Field(_category_default("uvvis_tda"), description="Tamm-Dancoff approximation for UV/Vis")
    nmr_nuclei: list[str] = Field(default_factory=lambda: list(_category_default("nmr_nuclei")),
                                  description="NMR nuclei to report: H, C, F, Si, As, N (As and N: raw shielding "
                                              "and EFG)")
    nmr_method: str = Field(_category_default("nmr_method"),
                            description="NMR method: singlepoint (the singlepoint header's) or dh "
                                        "(revDSD-PBEP86-D4/2021 / pcSseg-3; H-Kr only)")
    nmr_dh_nprocs: int = Field(_category_default("nmr_dh_nprocs"), description="Cores of a dh NMR job (1-64)")
    nmr_dh_maxcore: int = Field(_category_default("nmr_dh_maxcore"),
                                description="MB per core of a dh NMR job (1000-16000)")
    nmr_reference: str = Field(_category_default("nmr_reference"),
                               description="1H/13C reference: chcl3 or tms; 19F is always CFCl3")
    esd_tn_window_ev: float = Field(_category_default("esd_tn_window_ev"),
                                    description="eV: include S1->Tn ISC for Tn up to this far above S1")
    esd_temperature_k: float = Field(_category_default("esd_temperature_k"),
                                     description="Temperature of the ESD rates (K)")
    esd_ic: bool = Field(_category_default("esd_ic"),
                         description="Also the S1->S0 internal conversion rate (harmonic, often unreliable)")
    esd_ht_scope: str = Field(_category_default("esd_ht_scope"),
                              description="With request_esd_ht: all (every rate) or s1 (fluorescence and S1->Tn "
                                          "ISC only)")
    esd_ht_method: str = Field(_category_default("esd_ht_method"),
                               description="With request_esd_ht: sp (singlepoint header level) or opt "
                                           "(optimisation header level, cheaper)")
    imag_freq_tolerance: float = Field(0.0, description="cm-1, -300 to 0: an optimisation with an imaginary mode "
                                                        "below this fails; 0 fails any")
    advanced: Any = Field(None, description="Advanced settings, {confsearch|optimization|singlepoint: {setting: "
                                            "value}}; null: config [advanced]")
    orca_version: Optional[str] = Field(None, description="A key of [orca.versions] (e.g. 6.1, 7.0); null: [orca] "
                                                          "default_version")
    density_eldens: bool = Field(_category_default("density_eldens"),
                                 description="With request_densities: write the electron density cube")
    density_spindens: bool = Field(_category_default("density_spindens"),
                                   description="With request_densities: write the spin density cube "
                                               "(open-shell jobs only)")
    density_grid: int = Field(_category_default("density_grid"), description="Cube grid points per axis (10-300)")
    density_eldens_file: str = Field(_category_default("density_eldens_file"),
                                     description="Electron density cube file name")
    density_spindens_file: str = Field(_category_default("density_spindens_file"),
                                       description="Spin density cube file name")
    nbo_keywords: str = Field(_category_default("nbo_keywords"), description='Extra $NBO keywords, e.g. "BNDIDX"')
    header_confsearch: Optional[str] = Field(None, description="Conformer search header text; only admin creates "
                                                               "headers, so yours must equal a stored one; null: GOAT")
    header_optimization: Optional[str] = Field(None, description="Optimisation header text; only admin creates "
                                                                 "headers, so yours must equal a stored one")
    header_singlepoint: Optional[str] = Field(None, description="Singlepoint header text; only admin creates headers, "
                                                                "so yours must equal a stored one")
    header_confsearch_id: Optional[int] = Field(None, description="A stored confsearch header's id "
                                                                  "(autodft_search kind headers); null: the default")
    header_optimization_id: Optional[int] = Field(None, description="A stored optimization header's id "
                                                                    "(autodft_search kind headers); null: the default")
    header_singlepoint_id: Optional[int] = Field(None, description="A stored singlepoint header's id "
                                                                   "(autodft_search kind headers); null: the default")
    # Accepted only to refuse it with a pointer (see check_options).
    strict_convergence: Any = Field(default=None, exclude=True,
                                    description="Removed: refused, use imag_freq_tolerance")

    @field_validator("project")
    @classmethod
    def _check_project(cls, value: str) -> str:
        # It becomes a directory name and a path segment.
        return paths.validate_qualified_project_name(value)


class SubmitBatchRequest(SubmitRequest):
    """A :class:`SubmitRequest` for ``smiles_list``; the inherited ``smiles`` is unused."""

    smiles: str = Field("", description="Unused over REST; for MCP and Python, a lone molecule when smiles_list is "
                                        "empty")
    smiles_list: list[str] = Field(default_factory=list, max_length=10000,
                                   description="SMILES to queue (up to 10 000); on extend, the molecules to extend "
                                               "(empty: all)")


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
        **{name: getattr(body, name) for settings in categories.OPTIONS.values() for name in settings},
        "request_optimization": body.request_optimization,
        "request_singlepoint": body.request_singlepoint,
        "request_ox": body.request_ox,
        "request_red": body.request_red,
    }


def requested_options(body: SubmitRequest) -> dict:
    """*body*'s category options as ``categories.existing_conflict`` compares them."""
    flags = category_flags(body)
    return {**categories.options(flags), categories.ESD_HT: bool(flags.get(categories.ESD_HT))}


def project_family(session, project: Optional[str]) -> dict:
    """What *project*'s live S0 states all share: per slot the header text (a live, method-only row),
    per stage the Advanced method settings, and the ORCA version; None where they differ or there are none."""
    family = {"headers": dict.fromkeys(HEADER_SLOTS), "advanced": dict.fromkeys(advanced_settings.STAGES),
              "orca_version": None}
    states = session.exec(
        select(MoleculeState).join(Molecule, Molecule.id == MoleculeState.molecule_id)
        .where(Molecule.project_name == project, species(), MoleculeState.description == "S0",
               Molecule.archived == False)  # noqa: E712
    ).all() if project else []
    if not states:
        return family
    for slot in HEADER_SLOTS:
        ids = {getattr(st, f"{slot}_header_id") for st in states}
        texts = {session.get(ComputationHeader, i).header_text if i is not None else None for i in ids}
        text = texts.pop() if len(texts) == 1 else None
        live = text is not None and session.exec(select(ComputationHeader.id).where(
            ComputationHeader.header_text == text, ComputationHeader.deleted == False)).first()  # noqa: E712
        if live and not advanced_settings.is_legacy_header(text, slot):
            family["headers"][slot] = text
    metas = [state_metadata(st) for st in states]
    if all(m.get("advanced") for m in metas):
        for stage in advanced_settings.STAGES:
            found = {json.dumps(advanced_settings.method_settings(m["advanced"])[stage], sort_keys=True)
                     for m in metas}
            if len(found) == 1:
                family["advanced"][stage] = json.loads(found.pop())
    found = {versions.of(m) for m in metas}
    family["orca_version"] = found.pop() if len(found) == 1 else None
    return family


def resolved_headers(session, body: SubmitRequest,
                     family: Optional[dict] = None) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """(confsearch, optimization, singlepoint) header text: a stored header's id, else the text, else
    the project's own (*family*, from :func:`project_family`), else the default.

    Raises:
        SubmissionRefused: for an id no header has.
    """
    defaults = (None if body.skip_confsearch else DEFAULT_HEADER_CONFSEARCH,
                DEFAULT_HEADER_OPTIMIZATION, DEFAULT_HEADER_SINGLEPOINT)
    texts = []
    for slot, default in zip(HEADER_SLOTS, defaults):
        header_id = getattr(body, f"header_{slot}_id")
        if header_id is not None:
            row = session.get(ComputationHeader, header_id)
            if row is None:
                raise SubmissionRefused(f"header_{slot}_id: header #{header_id} does not exist.")
            texts.append(row.header_text)
        else:
            own = (family or {}).get("headers", {}).get(slot) if default else None
            texts.append(getattr(body, f"header_{slot}") or own or default)
    return tuple(texts)


def check_header_access(session, admin: bool, body: SubmitRequest) -> None:
    """Refuse a non-admin a deleted header (400) or header text that is not stored (403)."""
    if admin:
        return
    defaults = {DEFAULT_HEADER_CONFSEARCH, DEFAULT_HEADER_OPTIMIZATION, DEFAULT_HEADER_SINGLEPOINT}
    for slot in HEADER_SLOTS:
        text = getattr(body, f"header_{slot}")
        header_id = getattr(body, f"header_{slot}_id")
        row = session.get(ComputationHeader, header_id) if header_id is not None else None
        if row is not None:
            if row.deleted:
                raise SubmissionRefused(f"header_{slot}_id: header #{row.id} was deleted; pick another.")
            continue
        if not text:
            continue
        rows = session.exec(select(ComputationHeader).where(ComputationHeader.header_text == text)).all()
        if any(not r.deleted for r in rows) or text in defaults:
            continue
        if rows:
            raise SubmissionRefused(f"header_{slot}: header #{rows[0].id} with this text was deleted; pick another.")
        raise SubmissionRefused(
            f"header_{slot}: only admin creates headers, and this text matches no stored header; send a stored "
            f"header's id (header_{slot}_id) from search kind headers.",
            status=403, code="forbidden",
        )


def check_options(body: SubmitRequest, privileged: bool) -> None:
    """Refuse a bad priority (only *privileged* callers set one, 1-1000), tolerance or conformer limit."""
    if privileged:
        if not 1 <= body.priority <= 1000:
            raise SubmissionRefused("priority must be between 1 and 1000.")
    elif body.priority != SubmitRequest.model_fields["priority"].default:
        raise SubmissionRefused("Only admin can set priority.")

    if "strict_convergence" in body.model_fields_set:
        raise SubmissionRefused(
            "strict_convergence was replaced by imag_freq_tolerance (cm-1, "
            f"{IMAG_FREQ_TOLERANCE_MIN:g} to 0; 0 fails any imaginary mode)."
        )
    if not IMAG_FREQ_TOLERANCE_MIN <= body.imag_freq_tolerance <= 0:
        raise SubmissionRefused(
            f"imag_freq_tolerance must be between {IMAG_FREQ_TOLERANCE_MIN:g} and 0 cm-1 "
            f"(got {body.imag_freq_tolerance:g})."
        )

    for name in ("max_conformers_S0", "max_conformers_T1", "max_conformers_ox", "max_conformers_red",
                 "max_conformers"):
        value = getattr(body, name)
        if value is not None and value < 0:
            raise SubmissionRefused(f"{name} must be 0 or more (got {value}).")
    window = body.conformer_diversity_window
    if window is not None and not window > 0:
        raise SubmissionRefused(f"conformer_diversity_window must be above 0 kcal/mol (got {window:g}).")


def check_nbo(body: SubmitRequest) -> None:
    """Refuse NBO and Reactivity when the configured NBO cannot run."""
    if categories.NBO_NEEDED & categories.requested(category_flags(body)):
        unavailable = categories.nbo_unavailable(get_active_settings())
        if unavailable:
            raise SubmissionRefused(unavailable)


def _inherited_stages(headers, family: Optional[dict]) -> list[str]:
    """The stages whose header is the project's own and whose method settings the project shares."""
    family = family or {"headers": {}, "advanced": {}}
    return [stage for stage, text in zip(advanced_settings.STAGES, headers)
            if family["advanced"].get(stage) is not None and text == family["headers"].get(stage)]


def submission_advanced(session, body: SubmitRequest, project: str, headers,
                        family: Optional[dict] = None) -> Optional[dict]:
    """*body*'s resolved ``advanced`` on the project's own method settings where its header is the project's;
    None (legacy) for a project whose legacy S0 states use exactly *headers*."""
    if body.advanced is None and entrypoint_processor.legacy_submission(session, project, headers):
        return None
    settings = get_active_settings()
    base = advanced_settings.defaults(settings)
    for stage in _inherited_stages(headers, family):
        base[stage].update(family["advanced"][stage])
    resolved, error = advanced_settings.for_submission(body.advanced, headers, settings, base=base)
    if error is not None:
        raise SubmissionRefused(error)
    return resolved


def submission_orca_version(body: SubmitRequest, family: Optional[dict] = None) -> tuple[str, Optional[str]]:
    """*body*'s ORCA version, else the project's one (*family*) if configured, else the config default;
    with a warning when the project's is no longer configured."""
    settings = get_active_settings()
    own, warning = (family or {}).get("orca_version"), None
    if not body.orca_version and own and own not in settings.orca.versions:
        warning = (f"The project's molecules run on ORCA {own}, which [orca.versions] no longer lists; "
                   f"this submission runs on {settings.orca.default_version}.")
        own = None
    version = body.orca_version or own or settings.orca.default_version
    error = versions.requested_error(version, settings)
    if error is not None:
        raise SubmissionRefused(error)
    return version, warning


def _shown_header(session, text: Optional[str], slot: str) -> Optional[dict]:
    """*text* with the id of the live row the submit form offers for *slot*."""
    if not text:
        return None
    row = session.exec(select(ComputationHeader).where(
        ComputationHeader.header_text == text, ComputationHeader.deleted == False)  # noqa: E712
        .order_by(col(ComputationHeader.kind) != slot, col(ComputationHeader.id))).first()
    return {"id": row.id if row else None, "text": text}


def submission_settings(session, body: SubmitRequest, project: str) -> tuple[tuple, Optional[dict], str, dict]:
    """(headers, advanced, ORCA version) a submission of *body* into *project* runs at, and its method family:
    ``{"headers", "advanced", "orca_version", "inherited", "warnings"}`` as replies and
    ``/api/submit-defaults`` show it."""
    family = project_family(session, project)
    headers = resolved_headers(session, body, family)
    advanced = submission_advanced(session, body, project, headers, family)
    version, warning = submission_orca_version(body, family)
    method = {
        "headers": {slot: _shown_header(session, text, slot) for slot, text in zip(HEADER_SLOTS, headers)},
        "advanced": advanced,
        "orca_version": version,
        "inherited": {
            "headers": [slot for slot, text in zip(HEADER_SLOTS, headers)
                        if text is not None and text == family["headers"][slot]
                        and getattr(body, f"header_{slot}_id") is None and not getattr(body, f"header_{slot}")],
            "advanced": _inherited_stages(headers, family) if advanced is not None else [],
            "orca_version": not body.orca_version and warning is None and family["orca_version"] is not None,
        },
        "warnings": [warning] if warning else [],
    }
    return headers, advanced, version, method


def target_project(username: str, body: SubmitRequest) -> str:
    """*body*'s bare project qualified with *username*, without creating it."""
    reserved = nmr_references.reserved_name_error(body.project)
    if reserved:
        raise SubmissionRefused(reserved)
    try:
        return accounts.qualify(username, accounts.validate_bare_project_name(body.project))
    except ValueError as exc:
        raise SubmissionRefused(str(exc)) from None


def reject_reason(body: SubmitRequest, smiles: str, headers, advanced: Optional[dict] = None,
                  orca_version: Optional[str] = None) -> tuple[Optional[str], dict]:
    """Why *smiles* cannot be queued under *body*'s options (None if it can), with the SMILES check."""
    if len(smiles) > MAX_SMILES_LEN:
        return TOO_LONG, entrypoint_processor.invalid_smiles(TOO_LONG)
    check = entrypoint_processor.validate_smiles(smiles)
    if not check["valid"]:
        return f"{check['error'] or 'Invalid SMILES.'} {see('guide/submitting.md#smiles-rules')}", check

    # A diradical is only calculated as a triplet (as in the entrypoint processor).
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

    # S0 -> T1 is only defined from a closed-shell reference.
    if body.request_t1 and check["multiplicity"] != 1:
        return (
            f"T1 requires a closed-shell reference, but {smiles!r} has "
            f"multiplicity {check['multiplicity']}. Resubmit without "
            f"request_t1 — ox and red remain available for open-shell "
            f"references.",
            check,
        )

    return categories.rejection(check, category_flags(body), headers[1], headers[2], advanced, orca_version), check


def rejection_code(check: dict) -> str:
    """The code of a :func:`reject_reason` refusal: the SMILES itself, or an option it cannot take."""
    return "invalid_option" if check["valid"] else "invalid_smiles"


def conflict_reason(session, body: SubmitRequest, project: str, canonical: str, headers,
                    advanced: Optional[dict], orca_version: str, queue: Optional[dict] = None) -> Optional[str]:
    """Why *canonical* already in (or queued for) *project* conflicts with *body*'s categories or settings, or None."""
    return categories.existing_conflict(
        session, project, canonical, categories.requested(category_flags(body)),
        requested_options(body), advanced, headers, orca_version, queued=queue,
    )


def check_molecule(session, body: SubmitRequest, smiles: str, project: str, headers,
                   advanced: Optional[dict], orca_version: str, queue: Optional[dict] = None) -> dict:
    """The SMILES check of *smiles*, or SubmissionRefused when it cannot join *project* under *body* or the
    project's *queue* (``categories.queued_by_smiles``)."""
    detail, check = reject_reason(body, smiles, headers, advanced, orca_version)
    if detail is not None:
        raise SubmissionRefused(detail, code=rejection_code(check), validation=check)
    detail = conflict_reason(session, body, project, check["canonical"], headers, advanced, orca_version, queue)
    if detail is not None:
        raise SubmissionRefused(detail, code="conflict", validation=check)
    return check


def queue_entries(session, project: str, entries: list[CalculationEntrypoint], owner: Optional[str] = None) -> None:
    """Commit *entries* to *project* (created for *owner* when given and new), unless it is being wiped or busy.

    Under ``project_jobs.creation_lock()``: a wipe cannot start between the check and the commit.
    """
    with project_jobs.creation_lock():
        project_jobs.refuse_while_busy(session, project)
        if owner is not None and entries:
            user = accounts.get_user_by_username(session, owner)
            accounts.get_or_create_project(session, user, project.split("/", 1)[1])
        session.add_all(entries)
        session.commit()


def new_entrypoint(
    body: SubmitRequest, smiles: str, project_name: str, author: str, headers: tuple,
    advanced: Optional[dict] = None, orca_version: Optional[str] = None,
) -> CalculationEntrypoint:
    """Build (but do not add) the entrypoint row for one SMILES; ``advanced`` None is legacy,
    ``orca_version`` None takes the molecule's own (Extend)."""
    legacy = body.max_conformers
    n_s0 = legacy if legacy is not None else body.max_conformers_S0
    n_t1 = legacy if legacy is not None else body.max_conformers_T1
    n_ox = legacy if legacy is not None else body.max_conformers_ox
    n_red = legacy if legacy is not None else body.max_conformers_red

    request_metadata = {
        "project_name": project_name,
        "project_author": author,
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
    # Not an option: every new submission skips heavy-atom copies (Extend takes S0's instead).
    request_metadata[conformer_selection.DEDUP_RMSD] = conformer_selection.DUPLICATE_RMSD
    # Only set categories are written, so an unflagged submission's row is what it always was.
    request_metadata.update(categories.snapshot(category_flags(body)))
    if advanced is not None:
        request_metadata["advanced"] = advanced
    if orca_version is not None:
        request_metadata[versions.METADATA_KEY] = orca_version

    h_cs, h_opt, h_sp = headers
    try:
        # NaN/Infinity is no JSON to SQLite, whose index finds an entrypoint's project.
        text = json.dumps(request_metadata, allow_nan=False)
    except ValueError:
        raise SubmissionRefused("Options must be finite numbers.") from None
    return CalculationEntrypoint(
        smiles=smiles,
        request_metadata=text,
        priority=body.priority,
        header_confsearch=h_cs,
        header_optimization=h_opt,
        header_singlepoint=h_sp,
    )
