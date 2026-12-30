"""Process new calculation entrypoints into molecules, states, and tasks.

Each entrypoint in the queue specifies a SMILES string, request metadata,
and header templates.  This module converts them into the internal data
model: ``Molecule`` -> ``MoleculeState`` (S0, T1, ox, red, ...) ->
``MoleculeGeometry`` (initial) -> ``ComputationTask`` (confsearch).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Collection, Optional, Tuple

from sqlalchemy import func
from sqlmodel import Session, col, select

from autodft import accounts, categories
from autodft.config import Settings
from autodft.engine import circuit_breaker, conformer_selection, nmr_references, s0_seed
from autodft.engine.state_machine import SINGLE_ATOM
from autodft.models.entrypoint import CalculationEntrypoint, entry_project_column
from autodft.models.geometry import MoleculeGeometry
from autodft.models.header import ComputationHeader, has_text
from autodft.models.job import ComputationJob
from autodft.models.molecule import Molecule, species
from autodft.models.state import MoleculeState, state_metadata
from autodft.models.task import ComputationTask
from autodft.models.enums import TaskType, TaskStatus
from autodft.qm.orca import advanced, versions

logger = logging.getLogger(__name__)

# RDKit's SMILES parser overflows the C stack on longer input, and it runs inside the controller process.
MAX_SMILES_LEN = 512
TOO_LONG = f"SMILES too long (>{MAX_SMILES_LEN})."

# ESD states start from the lowest S0 conformer once every S0 conformer is
# done (autodft.engine.photophysics), so expansion creates them without a task.
ESD_S1_METADATA = {
    "esd_role": "S1",
    "request_singlepoint": False,
    "request_singlepoint_vertical_excitations": False,
}
ESD_T1_METADATA = {"esd_role": "T1"}
# On S0 when Extend added ESD: its optimisations keep the header's Opt level.
ESD_ADDED_LATER = "esd_added_later"
EXTEND_DELETED_HEADER = (
    "A header of this project was deleted by admin; a user cannot extend it. "
    "Submit the molecules into a new project with a live header."
)
# Beside a requested T1, ESD's own triplet only needs what the rates read.
ESD_OWN_T1_DESCRIPTION = "T1_esd"
ESD_OWN_T1_METADATA = {
    "request_singlepoint_vertical_excitations": False,
    categories.NBO: False,
    categories.REACTIVITY: False,
    categories.DENSITIES: False,
}


# ======================================================================
# Public API
# ======================================================================

def process_next_entrypoint(
    session: Session, settings: Settings, blocked_owners: Collection[str] = (),
) -> bool:
    """Process one entrypoint from the queue.

    Returns ``True`` if an entrypoint was either successfully processed
    OR explicitly marked as failed (so the outer loop knows to keep
    pulling). Returns ``False`` only when the queue is empty.

    A per-entrypoint try/except wraps the work so a bad SMILES (or any
    other deterministic failure) marks that one entry as failed and
    records the error in ``processing_error`` — the controller does NOT
    silently retry the same broken entry on every tick.
    """
    entrypoint = _get_next_entrypoint(session, blocked_owners)
    if entrypoint is None:
        logger.debug("No entrypoints to process")
        return False

    entry_id = entrypoint.id
    logger.info("Processing entrypoint %d (smiles=%s)", entry_id, entrypoint.smiles)

    try:
        return _process_entrypoint_body(session, settings, entrypoint)
    except Exception as exc:
        logger.exception("Entrypoint %d failed: %s", entry_id, exc)
        # Roll back partial work, then mark the entrypoint as failed in
        # its own transaction so the outer loop's commit picks it up.
        session.rollback()
        fresh = session.get(CalculationEntrypoint, entry_id)
        if fresh is not None:
            fresh.time_started = datetime.now(timezone.utc)
            fresh.processing_error = f"{type(exc).__name__}: {exc}"[:1000]
            session.add(fresh)
            session.flush()
        return True


def _process_entrypoint_body(
    session: Session, settings: Settings, entrypoint: CalculationEntrypoint,
) -> bool:
    """Inner body of process_next_entrypoint -- raises on any failure."""
    smiles = entrypoint.smiles
    metadata = json.loads(entrypoint.request_metadata) if entrypoint.request_metadata else {}
    if len(smiles) > MAX_SMILES_LEN:
        raise ValueError(f"{TOO_LONG} Nothing was submitted for this molecule.")

    # Everything without database access first: this runs inside the worker's write
    # transaction, and SQLite's one writer would block the API's submissions meanwhile.
    charge, multiplicity = get_charge_and_multiplicity(smiles)
    headers = (entrypoint.header_confsearch, entrypoint.header_optimization, entrypoint.header_singlepoint)
    # Validated before anything is created: a raise rolls back what this molecule already made.
    metadata, by_user, added = _checked_request(session, settings, entrypoint, metadata, multiplicity, headers)

    # One embedded geometry shared by every state, so cross-state quantities compare one
    # conformer (the embedder is unseeded); an extension reuses S0's below.
    initial_xyz = None if metadata.get("extend") else _generate_initial_xyz(smiles)

    # The first write of the transaction.
    molecule = _get_or_create_molecule(
        session, smiles, metadata, entrypoint.request_metadata,
        priority=entrypoint.priority,
    )

    for_user = by_user and not metadata.get("extend")
    cs_header = get_or_create_header(session, entrypoint.header_confsearch, kind="confsearch", live_first=for_user)
    opt_header = get_or_create_header(session, entrypoint.header_optimization, kind="optimization",
                                      live_first=for_user)
    sp_header = get_or_create_header(session, entrypoint.header_singlepoint, kind="singlepoint", live_first=for_user)
    header_ids = _project_header_ids(session, molecule.project_name, headers, for_user) or {
        "confsearch": cs_header.id if cs_header else None,
        "optimization": opt_header.id if opt_header else None,
        "singlepoint": sp_header.id if sp_header else None,
    }

    s0 = _check_extension(session, molecule, header_ids, added) if metadata.get("extend") else None
    without_singlepoints = [] if s0 is None or metadata.get("request_singlepoint") is not True else [
        st for st in _molecule_states(session, molecule, header_ids)
        if not categories.request_flag(state_metadata(st), "request_singlepoint")]
    # The rows the project runs on, as the API checks them; a same-text row of another kind does not count.
    if s0 is not None and by_user and any(
            hid is not None and session.get(ComputationHeader, hid).deleted for hid in header_ids.values()):
        raise ValueError(f"{EXTEND_DELETED_HEADER} Nothing was submitted for this molecule.")
    if s0 is not None:
        initial_xyz = _initial_geometry(session, s0) or _generate_initial_xyz(smiles)
        metadata = _with_s0_settings(metadata, s0)

    _create_states(
        session, molecule, charge, multiplicity, metadata, header_ids,
        settings.comp_data_path, initial_xyz, added,
    )
    if s0 is not None:
        _extend_s0(session, s0, metadata, added)
        _add_singlepoints(session, without_singlepoints, metadata)

    # NMR shifts need reference shieldings at the same method.
    if categories.NMR in added:
        nmr_references.ensure_references(session, entrypoint, metadata)

    entrypoint.time_started = datetime.now(timezone.utc)
    session.add(entrypoint)
    session.flush()

    logger.info("Entrypoint %d processed successfully", entrypoint.id)
    return True


def _checked_request(
    session: Session, settings: Settings, entrypoint: CalculationEntrypoint,
    metadata: dict, multiplicity: int, headers: tuple,
) -> tuple[dict, bool, set[str]]:
    """``(metadata, submitted by a user, categories to add)``; raises ValueError when the request can't run."""
    smiles = entrypoint.smiles
    # A diradical is a triplet only: S0 -> T1 means nothing, ox/red have no one multiplicity.
    extra_states = [k for k in ("request_T1", "request_ox", "request_red")
                    if metadata.get(k, False)]
    if multiplicity == 3 and extra_states:
        raise ValueError(
            f"{', '.join(extra_states)} requested for a diradical, which is "
            f"only calculated in the triplet state. Nothing was submitted for "
            f"this molecule; resubmit with the triplet reference alone."
        )
    if metadata.get("request_T1", False) and multiplicity != 1:
        # S0 + 2 from an open-shell reference is no triplet (a doublet gives a quartet).
        raise ValueError(
            f"T1 was requested for a reference state with multiplicity "
            f"{multiplicity}. The S0 -> T1 spin change is only defined from a "
            f"closed-shell singlet. Nothing was submitted for this molecule; "
            f"resubmit without request_T1 to get S0 / ox / red."
        )

    # The API and CLI decided the mode: an entrypoint without ``advanced`` is legacy.
    reason = _legacy_header_error(metadata, entrypoint.header_optimization)
    if reason:
        raise ValueError(f"{reason} Nothing was submitted for this molecule.")
    if "advanced" in metadata:
        # The API applied the submission rules; the stored settings are run as accepted.
        resolved, reason = advanced.for_submission(metadata["advanced"], headers, settings, stored=True)
        if reason:
            raise ValueError(f"{reason} Nothing was submitted for this molecule.")
        metadata["advanced"] = resolved
    if versions.METADATA_KEY in metadata:
        reason = versions.requested_error(metadata[versions.METADATA_KEY], settings)
        if reason:
            raise ValueError(f"{reason} Nothing was submitted for this molecule.")

    # A header admin deleted is revoked for users; Extend checks the project's own rows later.
    by_user = submitted_by_user(session, metadata.get("project_author"))
    if by_user and not metadata.get("extend"):
        reason = _deleted_header_error(session, headers)
        if reason:
            raise ValueError(f"{reason} Nothing was submitted for this molecule.")

    # Checked here as well as at the API: the CLI and direct inserts skip the API.
    check = validate_smiles(smiles)
    atom = _lone_atom(smiles)
    if atom is not None and not check["valid"]:
        raise ValueError(f"{check['error']} Nothing was submitted for this molecule.")
    reason = categories.rejection(
        {"multiplicity": multiplicity, "max_atomic_number": check["max_atomic_number"],
         "charge": check["charge"], "single_atom": check["single_atom"]}, metadata,
        entrypoint.header_optimization, entrypoint.header_singlepoint, metadata.get("advanced"),
        metadata.get(versions.METADATA_KEY) or _s0_version(session, metadata, smiles),
    )
    if reason:
        raise ValueError(f"{reason} Nothing was submitted for this molecule.")
    if check["single_atom"]:
        # No conformer search: the optimisation, run as a frequency job, starts from the atom itself.
        metadata = {**metadata, "request_confsearch": False, SINGLE_ATOM: atom.GetAtomicNum()}
    project = metadata.get("project_name", "default")
    wanted = categories.requested(metadata)
    requested_options = {**categories.options(metadata), categories.ESD_HT: bool(metadata.get(categories.ESD_HT))}
    added = wanted
    if metadata.get("extend"):
        if not session.exec(select(Molecule.id).where(
            Molecule.smiles == canonicalize_smiles(smiles), Molecule.project_name == project, species(),
        )).first():
            raise ValueError(f"{smiles} is not in {project}; only its molecules can be extended.")
        # Extending a finished molecule adds only the categories it lacks.
        conflict, added = categories.extension(session, project, canonicalize_smiles(smiles), wanted)
    elif nmr_references.is_reference_project(project):
        conflict = None  # reference molecules get one S0 state per NMR method (see _create_state)
    else:
        conflict = categories.existing_conflict(
            session, project, canonicalize_smiles(smiles), wanted, requested_options, metadata.get("advanced"),
            headers, metadata.get(versions.METADATA_KEY),
        )
    if conflict:
        raise ValueError(conflict)
    return metadata, by_user, added


def _create_states(
    session: Session, molecule: Molecule, charge: int, multiplicity: int,
    metadata: dict, header_ids: dict, base_path: Path, initial_xyz: str, added: set[str],
) -> None:
    """S0, the ESD states and the requested T1 / ox / red, each with its first task unless deferred."""
    # verticals_lowest_s0: S0's verticals run on S0* alone (engine.s0_seed).
    lowest = {s0_seed.VERTICALS_LOWEST_S0: True} if metadata.get(s0_seed.VERTICALS_LOWEST_S0) else None
    _create_state(
        session, molecule, "S0", multiplicity, charge,
        metadata, header_ids, base_path, initial_xyz, extra_metadata=lowest,
    )

    # ESD's triplet is the T1 state unless T1 is requested with its own
    # conformer search (or already has one); then ESD runs a separate one seeded from S0*.
    if categories.ESD in added:
        esd = categories.esd_settings(metadata)
        _create_state(
            session, molecule, "S1", 1, charge,
            metadata, header_ids, base_path, initial_xyz,
            defer=True, extra_metadata={**ESD_S1_METADATA, **esd},
        )
        if metadata.get("request_T1", False) or _regular_t1(session, molecule, header_ids):
            t1_description, t1_metadata = ESD_OWN_T1_DESCRIPTION, ESD_OWN_T1_METADATA
        else:
            t1_description, t1_metadata = "T1", {}
        _create_state(
            session, molecule, t1_description, multiplicity + 2, charge,
            metadata, header_ids, base_path, initial_xyz,
            defer=True, extra_metadata={**ESD_T1_METADATA, **t1_metadata, **esd},
        )

    # seed_from_s0: no conformer search of their own; S0* seeds them (engine.s0_seed).
    seeded = {"defer": True, "extra_metadata": {s0_seed.SEED_FROM_S0: True}} \
        if metadata.get(s0_seed.SEED_FROM_S0) else {}
    if metadata.get("request_T1", False):
        _create_state(
            session, molecule, "T1", multiplicity + 2, charge,
            metadata, header_ids, base_path, initial_xyz, **seeded,
        )
    for description, delta in (("ox", 1), ("red", -1)):
        if metadata.get(f"request_{description}", False):
            new_charge = charge + delta
            _create_state(
                session, molecule, description,
                altered_multiplicity(multiplicity, charge, new_charge, metadata.get(SINGLE_ATOM)), new_charge,
                metadata, header_ids, base_path, initial_xyz, **seeded,
            )


def _states(session: Session, molecule: Molecule, description: str, header_ids: dict) -> list[MoleculeState]:
    """*molecule*'s *description* states with these headers."""
    return list(session.exec(
        select(MoleculeState).where(
            MoleculeState.molecule_id == molecule.id,
            MoleculeState.description == description,
            MoleculeState.confsearch_header_id == header_ids["confsearch"],
            MoleculeState.optimization_header_id == header_ids["optimization"],
            MoleculeState.singlepoint_header_id == header_ids["singlepoint"],
        )
    ).all())


def _state(session: Session, molecule: Molecule, description: str, header_ids: dict) -> Optional[MoleculeState]:
    """*molecule*'s *description* state with these headers, if it exists."""
    found = _states(session, molecule, description, header_ids)
    return found[0] if found else None


def _regular_t1(session: Session, molecule: Molecule, header_ids: dict) -> bool:
    """Whether *molecule* has a T1 state of its own (not ESD's triplet) with these headers."""
    state = _state(session, molecule, "T1", header_ids)
    return state is not None and not state_metadata(state).get("esd_role")


def _initial_geometry(session: Session, state: MoleculeState) -> Optional[str]:
    """The XYZ *state* started from (its ``initial`` geometry), if it has one."""
    geometry = session.exec(
        select(MoleculeGeometry).where(MoleculeGeometry.state_id == state.id, MoleculeGeometry.label == "initial")
    ).first()
    return geometry.xyz_data if geometry is not None else None


# An Extend that names none of these takes S0's.
EXTEND_STAGES = ("request_singlepoint", "request_singlepoint_vertical_excitations")


def _with_s0_settings(metadata: dict, s0: MoleculeState) -> dict:
    """*metadata* with S0's imaginary-mode cutoff keys, ``advanced``, ORCA version, duplicate-conformer floor
    and every-state categories (densities, NBO, Reactivity) in place of the request's, and S0's stage flags
    where it names none."""
    keys = ("imag_freq_tolerance", "strict_convergence", "advanced", versions.METADATA_KEY,
            conformer_selection.DEDUP_RMSD)
    s0_metadata = state_metadata(s0)
    stages = {k: categories.request_flag(s0_metadata, k) for k in EXTEND_STAGES if k not in metadata}
    return {**{k: v for k, v in metadata.items() if k not in keys},
            **{k: s0_metadata[k] for k in keys if k in s0_metadata}, **stages,
            categories.NBO: bool(s0_metadata.get(categories.NBO)), **categories.every_state_snapshot(s0_metadata)}


def _check_extension(
    session: Session, molecule: Molecule, header_ids: dict, added: set[str],
) -> MoleculeState:
    """The S0 state an extension adds to; raises when the molecule cannot be extended."""
    if molecule.archived:
        raise ValueError(
            f"Molecule {molecule.id} is archived: its calculation files are gone, so it cannot be extended."
        )
    s0 = _state(session, molecule, "S0", header_ids)
    if s0 is None:
        raise ValueError(
            f"Molecule {molecule.id} has no S0 state with these headers; extend with the project's headers."
        )
    if categories.ESD in added:
        missing = [opt.id for opt in _finished_optimisations(session, s0)
                   if not _job_file(session, opt, "input.hess")]
        if missing:
            raise ValueError(
                f"ESD needs the S0 Hessians, which optimisation task(s) {missing} did not keep "
                f"(they ran before Hessians were kept); submit the molecule into a new project."
            )
    return s0


def _extend_s0(session: Session, s0: MoleculeState, metadata: dict, added: set[str]) -> None:
    """Record *added* on S0 and give its finished conformers their UV/Vis and NMR tasks.

    Conformers still optimising get them from their follow-ups, which read the
    updated metadata.
    """
    from autodft.engine.state_machine import category_followups, create_singlepoint_task

    if not added:
        return
    flags = {key: True for key in added}
    if categories.ESD in added:
        flags[categories.ESD_HT] = bool(metadata.get(categories.ESD_HT))
    subset = {**flags, **{name: metadata[name] for key in added
                          for name in categories.OPTIONS.get(key, {}) if name in metadata}}
    s0_metadata = state_metadata(s0)
    s0_metadata.update(categories.snapshot(subset))
    if categories.ESD in added:
        # Its conformers ran at the header's own Opt level; later ones stay there too (no TightOpt).
        s0_metadata[ESD_ADDED_LATER] = True
    s0.metadata_json = json.dumps(s0_metadata)
    session.add(s0)
    for opt in _finished_optimisations(session, s0):
        if opt.has_followups or opt.output_geometry_id is None:
            continue
        have = {t.task_type for t in session.exec(
            select(ComputationTask).where(ComputationTask.depends_on_task_id == opt.id)
        ).all()}
        for task_type in category_followups("S0", subset):
            if task_type not in have:
                create_singlepoint_task(session, s0.id, s0.singlepoint_header_id,
                                         opt.output_geometry_id, opt.id, task_type)
    logger.info("Extended S0 state %d with %s", s0.id, ", ".join(sorted(added)))


def _molecule_states(session: Session, molecule: Molecule, header_ids: dict) -> list[MoleculeState]:
    """*molecule*'s states with these headers, ESD's own excepted."""
    return [st for st in session.exec(select(MoleculeState).where(
        MoleculeState.molecule_id == molecule.id,
        MoleculeState.confsearch_header_id == header_ids["confsearch"],
        MoleculeState.optimization_header_id == header_ids["optimization"],
        MoleculeState.singlepoint_header_id == header_ids["singlepoint"],
    )).all() if not state_metadata(st).get("esd_role")]


def _add_singlepoints(session: Session, states: list[MoleculeState], metadata: dict) -> None:
    """Turn on the energy singlepoints of *states* (they ran without) and give finished conformers theirs,
    with verticals as the state asks unless *metadata* names them; conformers still optimising get them from
    their follow-ups."""
    from autodft.engine.s0_seed import VERTICALS_LOWEST_S0
    from autodft.engine.state_machine import create_singlepoint_task, create_verticals

    for state in states:
        state_meta = state_metadata(state)
        state_meta["request_singlepoint"] = True
        if "request_singlepoint_vertical_excitations" in metadata:
            state_meta["request_singlepoint_vertical_excitations"] = metadata["request_singlepoint_vertical_excitations"]
        verticals = categories.request_flag(state_meta, "request_singlepoint_vertical_excitations")
        lowest = state.description == "S0" and state_meta.get(VERTICALS_LOWEST_S0)
        if lowest and "error" in state_meta.get("s0_verticals", {}):
            del state_meta["s0_verticals"]  # placed again once S0 is finished
        state.metadata_json = json.dumps(state_meta)
        session.add(state)
        for opt in _finished_optimisations(session, state):
            if opt.has_followups or opt.output_geometry_id is None:
                continue
            create_singlepoint_task(session, state.id, state.singlepoint_header_id, opt.output_geometry_id,
                                    opt.id, TaskType.singlepoint)
            if verticals and not lowest:
                create_verticals(session, state, state.singlepoint_header_id, opt.output_geometry_id, opt.id)
        logger.info("Added energy singlepoints to state %d", state.id)


def _finished_optimisations(session: Session, state: MoleculeState) -> list[ComputationTask]:
    """*state*'s successful optimisation tasks."""
    return session.exec(
        select(ComputationTask).where(
            ComputationTask.state_id == state.id,
            ComputationTask.task_type == TaskType.optimization,
            ComputationTask.status == TaskStatus.successful,
        )
    ).all()


def _job_file(session: Session, task: ComputationTask, name: str) -> bool:
    """Whether *task*'s latest successful job left *name* in its directory."""
    job = session.exec(
        select(ComputationJob).where(ComputationJob.task_id == task.id, ComputationJob.success == True)  # noqa: E712
        .order_by(col(ComputationJob.attempt).desc(), col(ComputationJob.id).desc())
    ).first()
    return bool(job and job.job_path and (Path(job.job_path) / name).exists())


# ======================================================================
# Electronic-structure helpers
# ======================================================================

def count_radical_centers(mol) -> int:
    """Number of atoms carrying at least one unpaired electron.

    Counts centres, not electrons. ChemDraw writes a radical atom as `[C]`,
    which RDKit reads as one unpaired electron per *missing valence*, so
    summing electrons turns a monoradical drawn with two explicit bonds into
    a triplet and a diradical into a quartet. One radical dot per bracketed
    atom is what the drawing means.
    """
    return sum(1 for atom in mol.GetAtoms() if atom.GetNumRadicalElectrons())


def mol_from_smiles(smiles: str):
    """Parse SMILES, pinning each radical centre to one unpaired electron.

    The other half of the rule in ``count_radical_centers``: the valences
    RDKit filled with surplus radical electrons are the ones the drawing
    fills with hydrogen. Skip this and the geometry is an H short of the
    multiplicity we assign it, and gxtb refuses the job. Multiplicity,
    validation and the geometry must all parse through here to agree.

    Returns ``None`` if RDKit cannot parse the SMILES.
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    rw = Chem.RWMol(mol)
    for atom in rw.GetAtoms():
        surplus = atom.GetNumRadicalElectrons() - 1
        if surplus > 0:
            atom.SetNumRadicalElectrons(1)
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() + surplus)
            atom.SetNoImplicit(True)

    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    return mol


def get_charge_and_multiplicity(smiles: str) -> Tuple[int, int]:
    """Charge and spin multiplicity of a SMILES string, from RDKit.

    Raises ValueError when RDKit is missing or cannot parse it: a guessed neutral
    singlet would run a charged or radical molecule as the wrong species.
    """
    try:
        from rdkit import Chem
    except ImportError as exc:
        raise ValueError(f"RDKit is not installed, so the charge and multiplicity of {smiles!r} are unknown") from exc
    mol = mol_from_smiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse {smiles!r}, so its charge and multiplicity are unknown")
    return Chem.GetFormalCharge(mol), count_radical_centers(mol) + 1


def calculate_altered_multiplicity(
    original_multiplicity: int,
    original_charge: int,
    new_charge: int,
) -> int:
    """Estimate the multiplicity after adding/removing electrons.

    Each oxidation/reduction step flips one unpaired electron:
    singlet <-> doublet, doublet <-> triplet, etc.

    Args:
        original_multiplicity: Original 2S+1 value.
        original_charge: Original molecular charge.
        new_charge: New molecular charge.

    Returns:
        New multiplicity (always >= 1).
    """
    multiplicity = original_multiplicity
    for _ in range(abs(new_charge - original_charge)):
        multiplicity = 2 if multiplicity == 1 else multiplicity - 1
    return multiplicity


def altered_multiplicity(multiplicity: int, charge: int, new_charge: int, atom: Optional[int] = None) -> int:
    """The multiplicity at *new_charge*: Hund's rule for a lone main-group atom of element *atom*, else
    :func:`calculate_altered_multiplicity`."""
    hund = atom_multiplicity(atom, atom - new_charge) if atom else None
    return hund if hund is not None else calculate_altered_multiplicity(multiplicity, charge, new_charge)


# ======================================================================
# Internal helpers
# ======================================================================

_ENTRYPOINT_PAGE = 100


def _get_next_entrypoint(
    session: Session, blocked_owners: Collection[str] = (),
) -> Optional[CalculationEntrypoint]:
    """Fetch the highest-priority, oldest unstarted entrypoint not of a blocked owner."""
    statement = (
        select(CalculationEntrypoint)
        .where(col(CalculationEntrypoint.time_started).is_(None))
        .order_by(
            col(CalculationEntrypoint.priority).desc(),
            col(CalculationEntrypoint.time_created).asc(),
            col(CalculationEntrypoint.id).asc(),
        )
    )
    if not blocked_owners:
        return session.exec(statement.limit(1)).first()

    # A tripped owner's entrypoints wait, so their backlog stays bounded. SQL
    # drops their known projects; project_owner() then decides each candidate.
    project = func.coalesce(entry_project_column(), "default")
    statement = statement.where(
        project.notin_(circuit_breaker.projects_of(session, blocked_owners))
    )
    offset = 0
    while True:
        page = session.exec(statement.offset(offset).limit(_ENTRYPOINT_PAGE)).all()
        for entry in page:
            if circuit_breaker.project_owner(accounts.entry_project(entry, "default")) not in blocked_owners:
                return entry
        if len(page) < _ENTRYPOINT_PAGE:
            return None
        offset += _ENTRYPOINT_PAGE


def _get_or_create_molecule(
    session: Session,
    smiles: str,
    metadata: dict,
    raw_metadata: str,
    priority: int = 10,
) -> Molecule:
    """Find or create a ``Molecule`` entry with canonical SMILES."""
    canonical_smiles = canonicalize_smiles(smiles)
    project_name = metadata.get("project_name", "default")

    existing = session.exec(
        select(Molecule).where(
            Molecule.smiles == canonical_smiles,
            Molecule.project_name == project_name,
            species(),
        )
    ).first()

    if existing is not None:
        # Resubmitting the same molecule at a higher priority raises it;
        # a lower one never demotes work that is already in flight.
        if priority > existing.priority:
            existing.priority = priority
            session.add(existing)
        logger.info("Molecule already exists (id=%d)", existing.id)
        return existing

    molecule = Molecule(
        smiles=canonical_smiles,
        project_name=project_name,
        priority=priority,
        metadata_json=raw_metadata,
    )
    session.add(molecule)
    session.flush()
    logger.info("Created molecule id=%d (smiles=%s)", molecule.id, canonical_smiles)
    return molecule


def invalid_smiles(error: str | None = None) -> dict:
    """A :func:`validate_smiles` result that refuses, with *error*."""
    return {
        "valid": False,
        "canonical": None,
        "atoms": None,
        "heavy_atoms": None,
        "charge": None,
        "multiplicity": None,
        "radical_centers": None,
        # A diradical is submitted as a triplet and nothing else; the caller
        # uses this to lock the requested-state choices.
        "diradical": False,
        "max_atomic_number": None,
        "single_atom": False,
        "error": error,
        # Non-fatal note about a structure that parses but is probably not
        # what the user meant (see the multiplicity check in validate_smiles).
        "warning": None,
    }


def validate_smiles(smiles: str) -> dict:
    """Check whether *smiles* can be parsed and used for a DFT job.

    Returns a dict suitable for JSON serialisation::

        {"valid": bool, "canonical": str|None, "atoms": int|None,
         "heavy_atoms": int|None, "charge": int|None,
         "multiplicity": int|None, "radical_centers": int|None,
         "diradical": bool, "max_atomic_number": int|None, "single_atom": bool,
         "error": str|None}

    The check is intentionally strict: empty input, anything RDKit
    refuses to parse, and a single atom whose electrons and spin cannot
    be trusted (see ``_atom_error``) are rejected with a human-readable
    error string.
    """
    base = invalid_smiles()

    if smiles is None or not str(smiles).strip():
        base["error"] = "SMILES is empty."
        return base

    smiles = str(smiles).strip()

    try:
        from rdkit import Chem
        from rdkit import RDLogger
    except ImportError as exc:
        base["error"] = f"RDKit is not installed on the controller ({exc})."
        return base

    # Silence RDKit's stderr chatter; we surface its complaint via the
    # parser return value instead.
    RDLogger.DisableLog("rdApp.*")
    mol = mol_from_smiles(smiles)
    if mol is None:
        base["error"] = f"RDKit could not parse {smiles!r}."
        return base

    heavy = mol.GetNumHeavyAtoms()
    mol_h = Chem.AddHs(mol)
    n_atoms = mol_h.GetNumAtoms()
    charge = Chem.GetFormalCharge(mol)
    centers = count_radical_centers(mol)
    multiplicity = centers + 1

    if heavy < 1 and n_atoms != 1:
        base["error"] = "Molecule has no atoms."
        return base
    if n_atoms == 1:
        base["error"] = _atom_error(mol_h.GetAtomWithIdx(0).GetAtomicNum(), charge, multiplicity)
        if base["error"]:
            return base

    base["valid"] = True
    base["canonical"] = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    base["atoms"] = n_atoms
    base["heavy_atoms"] = heavy
    base["charge"] = charge
    base["multiplicity"] = multiplicity
    base["radical_centers"] = centers
    base["diradical"] = centers == 2
    base["max_atomic_number"] = max(a.GetAtomicNum() for a in mol_h.GetAtoms())
    base["single_atom"] = n_atoms == 1

    # Supported reference states are closed-shell singlets, radicals
    # (doublets) and diradical triplets, neutral or charged. Three or more
    # radical centres is almost always a drawing artefact rather than an
    # intended high-spin species. Warn rather than reject — the SMILES is
    # chemically parseable, and the caller may genuinely want a quartet.
    if n_atoms == 1:
        base["warning"] = (
            "Single atom — no conformer search; its optimisation runs as a frequency job "
            "(ORCA refuses to optimise one atom). ESD and IR are not available."
        )
    elif centers > 2:
        base["warning"] = (
            f"Multiplicity {multiplicity} — this structure carries {centers} "
            f"radical centres. Supported reference states are singlets, "
            f"doublets and diradical triplets. Write [CH2] / [CH] to pin the "
            f"hydrogens explicitly on any atom that isn't meant to be a radical."
        )
    elif centers == 2:
        base["warning"] = (
            "Diradical — submitted as a triplet (multiplicity 3). T1, ox and "
            "red are not available for a diradical reference."
        )
    return base


# Lone d- and f-block atoms taken only with a closed-shell configuration: d0 (noble-gas core), d10s2, and d10 cations.
_D_F_BLOCK = frozenset([*range(21, 31), *range(39, 49), *range(57, 81), *range(89, 113)])
_CLOSED_D_F = frozenset({18, 36, 54, 86, 30, 48, 80})
_CLOSED_D10_CATION = frozenset({28, 46, 78})


# Main-group core electrons by the last atomic number of each run: noble-gas core, plus d10 (and f14) past Ca.
_CORES = ((2, 0), (10, 2), (18, 10), (20, 18), (36, 28), (38, 36), (54, 46), (56, 54), (86, 78), (88, 86), (118, 110))


def atom_multiplicity(z: int, electrons: int) -> Optional[int]:
    """Hund's-rule multiplicity of a main-group atom or ion of element *z* with *electrons*; None for the
    d- and f-block, or when they leave its valence s and p shells."""
    if z in _D_F_BLOCK:
        return None
    core = next(c for last, c in _CORES if z <= last)
    valence = electrons - core
    if not 0 <= valence <= (2 if z <= 2 else 8):
        return None
    if valence <= 2:
        return 1 + valence % 2
    p = valence - 2
    return min(p, 6 - p) + 1


def full_shell(z: int, charge: int) -> bool:
    """Whether a lone main-group atom with *charge* <= 0 has a full valence shell (1s2, s2p6): an added
    electron would go into the next shell, unbound."""
    if z in _D_F_BLOCK or charge > 0:
        return False
    core = next(c for last, c in _CORES if z <= last)
    return z - charge - core == (2 if z <= 2 else 8)


def _atom_error(z: int, charge: int, multiplicity: int) -> Optional[str]:
    """Why a lone atom of element *z* cannot run with this charge and multiplicity, or None."""
    electrons = z - charge
    if electrons < 1:
        return "A bare nucleus has no electrons to calculate."
    if (electrons - multiplicity + 1) % 2:
        return f"{electrons} electrons cannot have multiplicity {multiplicity}."
    if z in _D_F_BLOCK:
        if electrons in _CLOSED_D_F or (charge > 0 and electrons in _CLOSED_D10_CATION):
            return None
        # SMILES carries no spin for a metal: Fe2+ would run as a singlet, not its quintet ground state.
        return ("The spin of a lone open-shell d- or f-block atom or ion cannot be read from SMILES; "
                "only closed-shell ones (d0, d10) are taken.")
    hund = atom_multiplicity(z, electrons)
    if hund is None:
        return f"{electrons} electrons do not fit the valence shell of a lone atom of element {z}."
    if hund != multiplicity:
        return (f"By Hund's rule this atom is multiplicity {hund}, the SMILES gives {multiplicity}; "
                f"SMILES cannot write that spin.")
    return None


def _lone_atom(smiles: str):
    """The atom of a one-atom SMILES (hydrogens added by the radical rule count), else None."""
    from rdkit import Chem

    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    return mol.GetAtomWithIdx(0) if mol.GetNumAtoms() == 1 else None


def canonicalize_smiles(smiles: str) -> str:
    """Return canonical SMILES via RDKit, or the original string.

    Normalised, so the stored string names the species that was computed:
    a radical centre comes back as `[CH]`, not the `[C]` that reads as a
    carbene one hydrogen short.
    """
    try:
        from rdkit import Chem

        mol = mol_from_smiles(smiles)
        if mol is not None:
            return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except ImportError:
        pass
    return smiles


def _legacy_header_error(metadata: dict, header: Optional[str]) -> Optional[str]:
    """Why a legacy entrypoint (no ``advanced``) cannot run *header* as its optimization header, or None."""
    if "advanced" in metadata or not (header or categories.request_flag(metadata, "request_optimization")):
        return None
    if header is None:
        return "Optimization is requested but no optimization header is given."
    if advanced.is_legacy_header(header):
        return None
    return (f"The optimization header {header!r} is method only (no Opt, Freq, %pal or %maxcore), and an "
            f"entrypoint without 'advanced' runs its headers as they are; add \"advanced\": {{}} to its "
            f"metadata for the config defaults, or give a full header.")


def legacy_submission(session: Session, project: str, headers: tuple) -> bool:
    """Whether *project* has S0 states without ``advanced`` under exactly these header texts,
    the optimisation one setting what Advanced owns."""
    if not (headers[1] and advanced.is_legacy_header(headers[1])):
        return False
    rows = session.exec(
        select(MoleculeState.metadata_json).join(Molecule, Molecule.id == MoleculeState.molecule_id).where(
            Molecule.project_name == project,
            species(),
            MoleculeState.description == "S0",
            has_text(MoleculeState.confsearch_header_id, headers[0]),
            has_text(MoleculeState.optimization_header_id, headers[1]),
            has_text(MoleculeState.singlepoint_header_id, headers[2]),
        )
    ).all()
    return any("advanced" not in json.loads(m or "{}") for m in rows)


def _s0_version(session: Session, metadata: dict, smiles: str) -> Optional[str]:
    """The ORCA version of an extended molecule's S0, or None."""
    if not metadata.get("extend"):
        return None
    state = session.exec(select(MoleculeState).join(Molecule, Molecule.id == MoleculeState.molecule_id).where(
        Molecule.project_name == metadata.get("project_name", "default"), species(),
        Molecule.smiles == canonicalize_smiles(smiles), MoleculeState.description == "S0",
    ).order_by(col(MoleculeState.id))).first()
    return versions.of(state_metadata(state)) if state else None


def submitted_by_user(session: Session, author: Optional[str]) -> bool:
    """Whether *author* is an account other than admin."""
    user = accounts.get_user_by_username(session, author or "")
    return user is not None and not user.is_admin


def _deleted_header_error(session: Session, headers) -> Optional[str]:
    """Why a header text in *headers* is refused: only deleted rows carry it (package defaults excepted)."""
    from autodft.qm.orca.defaults import (
        DEFAULT_HEADER_CONFSEARCH,
        DEFAULT_HEADER_OPTIMIZATION,
        DEFAULT_HEADER_SINGLEPOINT,
    )

    for text in headers:
        if not text or text in (DEFAULT_HEADER_CONFSEARCH, DEFAULT_HEADER_OPTIMIZATION, DEFAULT_HEADER_SINGLEPOINT):
            continue
        rows = session.exec(select(ComputationHeader).where(ComputationHeader.header_text == text)).all()
        if rows and all(row.deleted for row in rows):
            return f"Header #{rows[0].id} was deleted; pick another header."
    return None


def get_or_create_header(
    session: Session, header_text: Optional[str], *, kind: Optional[str] = None, live_first: bool = False,
) -> Optional[ComputationHeader]:
    """Find or create a ``ComputationHeader``.  Returns ``None`` if
    *header_text* is ``None`` or empty. *live_first* prefers a row not deleted, then one of *kind*."""
    if not header_text:
        return None

    stmt = select(ComputationHeader).where(ComputationHeader.header_text == header_text)
    order = [col(ComputationHeader.kind).is_not(kind)] if kind else []
    if live_first:
        order.insert(0, col(ComputationHeader.deleted))
    existing = session.exec(stmt.order_by(*order, col(ComputationHeader.id))).first()
    if existing is not None:
        return existing

    header = ComputationHeader(header_text=header_text, validated=False)
    session.add(header)
    session.flush()
    logger.info("Created header id=%d", header.id)
    return header


def _project_header_ids(session: Session, project: str, headers: tuple, for_user: bool) -> Optional[dict]:
    """The header ids *project*'s S0 states already run *headers* (texts) under, so its molecules share them.

    Rows from before kinds were matched may hold a same-text row of another kind; *for_user* skips deleted ones.
    """
    state = session.exec(
        select(MoleculeState).join(Molecule, Molecule.id == MoleculeState.molecule_id).where(
            Molecule.project_name == project,
            species(),
            MoleculeState.description == "S0",
            has_text(MoleculeState.confsearch_header_id, headers[0]),
            has_text(MoleculeState.optimization_header_id, headers[1]),
            has_text(MoleculeState.singlepoint_header_id, headers[2]),
        ).order_by(col(MoleculeState.id))
    ).first()
    if state is None:
        return None
    ids = (state.confsearch_header_id, state.optimization_header_id, state.singlepoint_header_id)
    if for_user and any(hid is not None and session.get(ComputationHeader, hid).deleted for hid in ids):
        return None
    return dict(zip(("confsearch", "optimization", "singlepoint"), ids))


def _create_state(
    session: Session,
    molecule: Molecule,
    description: str,
    multiplicity: int,
    charge: int,
    metadata: dict,
    header_ids: dict,
    base_path: Path,
    initial_xyz: str,
    defer: bool = False,
    extra_metadata: Optional[dict] = None,
) -> None:
    """Create a ``MoleculeState``, its initial geometry, and a confsearch task.

    Skips creation if a state with the same molecule_id, description, and
    header IDs already exists.
    """
    existing = _states(session, molecule, description, header_ids)
    if nmr_references.is_reference_project(metadata.get("project_name", "")):
        # A reference at the same headers but another NMR method, Advanced method settings or ORCA
        # version is its own state.
        key = (categories.options(metadata).get("nmr_method"), advanced.stored_method_settings(metadata),
               versions.of(metadata))
        stored = [(s, state_metadata(s)) for s in existing]
        existing = [s for s, meta in stored
                    if (nmr_references.method_key(meta), advanced.stored_method_settings(meta),
                        versions.of(meta)) == key]
    if existing:
        logger.info("State '%s' already exists for molecule %d (state_id=%d)",
                    description, molecule.id, existing[0].id)
        return

    state = MoleculeState(
        molecule_id=molecule.id,
        description=description,
        multiplicity=multiplicity,
        charge=charge,
        metadata_json=json.dumps(_new_state_metadata(description, metadata, extra_metadata)),
        confsearch_header_id=header_ids["confsearch"],
        optimization_header_id=header_ids["optimization"],
        singlepoint_header_id=header_ids["singlepoint"],
    )
    session.add(state)
    session.flush()
    logger.info("Created state '%s' id=%d for molecule %d", description, state.id, molecule.id)

    _create_state_directories(base_path, molecule.id, state.id, description)
    # Every state of a molecule starts from the same embedded geometry.
    geom = MoleculeGeometry(state_id=state.id, xyz_data=initial_xyz, energy=None, label="initial")
    session.add(geom)
    session.flush()

    if defer:
        logger.info("State '%s' id=%d waits for its seed geometry", description, state.id)
        return
    _create_first_task(session, state, geom, metadata, base_path)


def _new_state_metadata(description: str, metadata: dict, extra_metadata: Optional[dict]) -> dict:
    """A new state's metadata from the request's."""
    # Stored keys override their consumer's own default, so these must be the consumers' defaults.
    defaults = {
        "request_optimization": True,
        "request_singlepoint": True,
        "request_singlepoint_vertical_excitations": True,
        "request_singlepoint_nbo": False,
        f"max_conformers_{description}": conformer_selection.MAX_CONFORMERS_DEFAULT,
    }
    state_meta = {k: metadata.get(k, default) for k, default in defaults.items()}

    # Categories hang off S0 only, and only when requested.
    if description == "S0":
        state_meta.update(categories.snapshot(metadata))
    if conformer_selection.DIVERSITY_WINDOW in metadata:
        state_meta[conformer_selection.DIVERSITY_WINDOW] = float(metadata[conformer_selection.DIVERSITY_WINDOW])
    if conformer_selection.DEDUP_RMSD in metadata:
        state_meta[conformer_selection.DEDUP_RMSD] = float(metadata[conformer_selection.DEDUP_RMSD])
    # See results.imaginary_cutoff; an entrypoint queued before the tolerance keeps the old rule.
    if "imag_freq_tolerance" in metadata:
        state_meta["imag_freq_tolerance"] = float(metadata["imag_freq_tolerance"])
    elif metadata.get("strict_convergence") is False:
        state_meta["strict_convergence"] = False
    # Densities, NBO and Reactivity apply to every state's own energy singlepoint ({} when unrequested).
    state_meta.update(categories.every_state_snapshot(metadata))
    if "advanced" in metadata:
        state_meta["advanced"] = metadata["advanced"]
    if metadata.get(SINGLE_ATOM):
        state_meta[SINGLE_ATOM] = metadata[SINGLE_ATOM]
    if versions.METADATA_KEY in metadata:
        state_meta[versions.METADATA_KEY] = metadata[versions.METADATA_KEY]
    if extra_metadata:
        state_meta.update(extra_metadata)
    return state_meta


def _create_first_task(
    session: Session, state: MoleculeState, geom: MoleculeGeometry, metadata: dict, base_path: Path,
) -> None:
    """The state's conformer search, or without one its optimisation from the initial geometry."""
    from autodft.engine.state_machine import task_dir

    if categories.request_flag(metadata, "request_confsearch") and state.confsearch_header_id is not None:
        task_type, header_id = TaskType.confsearch, state.confsearch_header_id
    elif state.optimization_header_id is not None:
        task_type, header_id = TaskType.optimization, state.optimization_header_id
    else:
        logger.warning("No optimization header for state %d; skipping task creation", state.id)
        return

    task = ComputationTask(
        task_type=task_type,
        state_id=state.id,
        header_id=header_id,
        input_geometry_id=geom.id,
        has_followups=True,
        status=TaskStatus.created,
    )
    session.add(task)
    session.flush()
    path = task_dir(base_path, state, task)
    path.mkdir(parents=True, exist_ok=True)
    task.task_path = str(path)
    session.add(task)
    session.flush()
    logger.info("Created %s task id=%d for state %d", task_type.value, task.id, state.id)


def _create_state_directories(
    base_path: Path,
    molecule_id: int,
    state_id: int,
    description: str,
) -> None:
    """Create the directory structure for a state."""
    from autodft.engine.state_machine import state_dir

    path = state_dir(base_path, molecule_id, state_id, description)
    (path / "geometries").mkdir(parents=True, exist_ok=True)
    (path / "tasks").mkdir(parents=True, exist_ok=True)
    logger.debug("Created directories for state %d at %s", state_id, path)


# Two atoms placed closer than this (in Å) are taken as a sign that the
# embedder failed — real bonds are ≥0.74 Å (H–H in H₂). RDKit's ETKDG
# can't place substituents around hypervalent centres like SF5 and stacks
# them on top of each other; that's what this threshold catches.
_MIN_VALID_ATOM_DISTANCE = 0.5


def _min_pairwise_distance(xyz: str) -> float:
    """Return the smallest pairwise distance (Å) in an XYZ string.

    Returns ``float('inf')`` for 0- or 1-atom inputs, which have no pair.
    """
    import math

    lines = xyz.splitlines()
    coords: list[tuple[float, float, float]] = []
    for line in lines[2:]:
        parts = line.split()
        if len(parts) >= 4:
            coords.append((float(parts[1]), float(parts[2]), float(parts[3])))

    if len(coords) < 2:
        return float("inf")

    best = float("inf")
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            d = math.dist(coords[i], coords[j])
            if d < best:
                best = d
    return best


def _rdkit_xyz(smiles: str) -> str:
    """XYZ from RDKit's ETKDG embedding plus a UFF optimisation."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = mol_from_smiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
    mol = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(mol, AllChem.ETKDG()) != 0:
        raise RuntimeError("RDKit EmbedMolecule failed")
    AllChem.UFFOptimizeMolecule(mol)

    conf = mol.GetConformer()
    lines = [str(mol.GetNumAtoms()), "Initial geometry from RDKit"]
    for atom in mol.GetAtoms():
        pos = conf.GetAtomPosition(atom.GetIdx())
        lines.append(f"{atom.GetSymbol()} {pos.x:.6f} {pos.y:.6f} {pos.z:.6f}")
    return "\n".join(lines)


def _openbabel_xyz(smiles: str) -> str:
    """XYZ from OpenBabel, given the normalised SMILES: OpenBabel reads `[C]` as a bare carbene too."""
    return _generate_xyz_via_openbabel(canonicalize_smiles(smiles))


def _generate_initial_xyz(smiles: str) -> str:
    """Generate a 3D XYZ string from SMILES: a single atom at the origin, else RDKit, then OpenBabel.

    An embedding with two atoms closer than ``_MIN_VALID_ATOM_DISTANCE`` Å is
    discarded: RDKit's ETKDG silently stacks substituents on hypervalent
    centres (e.g. SF5). Raises ``RuntimeError`` when both fail -- the pipeline
    must NEVER silently submit a placeholder geometry.
    """
    mol = mol_from_smiles(smiles)
    if mol is not None and mol.GetNumAtoms() == 1 and mol.GetAtomWithIdx(0).GetTotalNumHs() == 0:
        return f"1\nSingle atom\n{mol.GetAtomWithIdx(0).GetSymbol()} 0.000000 0.000000 0.000000"
    embedders = (("RDKit", _rdkit_xyz), ("OpenBabel", _openbabel_xyz))
    errors: list[str] = []
    for index, (name, embed) in enumerate(embedders):
        try:
            xyz = embed(smiles)
            min_d = _min_pairwise_distance(xyz)
            if min_d < _MIN_VALID_ATOM_DISTANCE:
                raise RuntimeError(
                    f"{name} produced overlapping atoms (min pairwise "
                    f"distance {min_d:.4f} Å < {_MIN_VALID_ATOM_DISTANCE} Å)"
                )
            logger.info("%s generated initial geometry for '%s'", name, smiles)
            return xyz
        except Exception as exc:
            errors.append(f"{name} error ({exc!r})")
            if index + 1 < len(embedders):
                logger.warning("%s failed (%s); trying %s", name, exc, embedders[index + 1][0])
            else:
                logger.error("%s also failed (%s)", name, exc)

    raise RuntimeError(
        f"Cannot generate 3-D geometry for {smiles!r}: {', '.join(errors)}. "
        f"Install either package on the controller before resubmitting."
    )


def _generate_xyz_via_openbabel(smiles: str) -> str:
    """Generate an XYZ string via OpenBabel.

    Tries the ``pybel`` Python bindings first; if the bindings aren't
    importable OR fail at runtime (common when the wheel's format
    plugins can't find their X11 shared libs), falls back to invoking
    the ``obabel`` CLI from PATH. Raises ``RuntimeError`` if neither
    path produces a geometry.
    """
    pybel_err: Optional[Exception] = None
    try:
        from openbabel import pybel

        obmol = pybel.readstring("smi", smiles)
        obmol.addh()
        obmol.make3D()
        atoms = list(obmol.atoms)
        if not atoms:
            raise RuntimeError("OpenBabel produced an empty molecule")
        lines = [str(len(atoms)), "Initial geometry from OpenBabel"]
        for atom in atoms:
            symbol = pybel.ob.OBElementTable().GetSymbol(atom.atomicnum)
            x, y, z = atom.coords
            lines.append(f"{symbol} {x:.6f} {y:.6f} {z:.6f}")
        return "\n".join(lines)
    except Exception as exc:
        pybel_err = exc
        logger.info("OpenBabel pybel path failed (%s); trying CLI", exc)

    import shutil
    import subprocess

    obabel = shutil.which("obabel")
    if obabel is None:
        raise RuntimeError(
            f"OpenBabel pybel failed ({pybel_err!r}) and 'obabel' CLI "
            f"is not on PATH"
        )

    proc = subprocess.run(
        [obabel, f"-:{smiles}", "-oxyz", "--gen3d"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(
            f"obabel CLI failed (rc={proc.returncode}): {proc.stderr.strip()[:200]}"
        )

    # The CLI emits "<n>\n<title>\n<atoms>...". Title is empty by default
    # — normalise to a recognisable header.
    out_lines = proc.stdout.splitlines()
    if len(out_lines) < 3:
        raise RuntimeError("obabel CLI returned a malformed XYZ block")
    n_atoms = out_lines[0].strip()
    atom_lines = out_lines[2:]
    return "\n".join([n_atoms, "Initial geometry from OpenBabel CLI", *atom_lines])
