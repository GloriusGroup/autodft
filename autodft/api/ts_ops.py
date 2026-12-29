"""Creating and retrying transition-state reactions (the stage machine lives in engine/transition_states).

A reaction is deleted with its host molecule (``admin_ops.wipe_molecule``)."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from sqlmodel import Session, col, select

from autodft.api import project_jobs
from autodft.api.admin_ops import _delete_task_rows, _refuse_mid_sbatch, begin_write, in_flight_jobs
from autodft.config import Settings
from autodft.engine.transition_states import (
    ReactionRefused, create_reaction, host_state, host_tasks, reaction_options,
)
from autodft.models import ComputationJob, Molecule, MoleculeGeometry
from autodft.models.molecule import project_is_archived
from autodft.models.ts_reaction import STAGES, TsReaction
from autodft.ts import species

logger = logging.getLogger(__name__)


def refuse_write(session: Session, project: str) -> None:
    """409 while *project* is wiped, has a background job or is archived (call under ``creation_lock``)."""
    project_jobs.refuse_while_busy(session, project)
    if project_is_archived(session, project):
        raise ReactionRefused(f"project {project} is archived", 409)


def create_reactions(session: Session, settings: Settings, project: str, specs: list[dict],
                     dry_run: bool = False) -> list:
    """Create every reaction of *specs* or none (D20); commits and returns their ids, *dry_run* rolls back and
    returns the planned ones (``{"id": None, "reaction", "multiplicity", "reactants", "products"}``).

    A dry run holds the same locks as a create: the later checks read the earlier reactions' flushed rows.

    A spec holds ``reactants``, ``products`` (state ids) and optionally ``multiplicity``, ``mapped_smiles``.
    The first refusal rolls back all and raises, naming the reaction's 1-based position when there are several.
    """
    report = species.species_report(session, project)  # outside both locks; create_reaction re-checks
    with project_jobs.creation_lock():
        refuse_write(session, project)
        begin_write(session)
        created = []
        for n, spec in enumerate(specs, 1):
            try:
                reaction = create_reaction(session, settings, project, spec["reactants"], spec["products"],
                                           spec.get("multiplicity"), spec.get("mapped_smiles"), report=report,
                                           batch={r.id for r, _ in created})
            except ReactionRefused as exc:
                session.rollback()
                if len(specs) > 1:
                    raise ReactionRefused(f"reaction {n}: {exc.detail}; none was created", exc.status) from exc
                raise
            created.append((reaction, session.get(Molecule, reaction.host_molecule_id).smiles))
        if dry_run:
            planned = [{"id": None, "reaction": smiles, "multiplicity": r.multiplicity,
                        "reactants": json.loads(r.reactant_state_ids), "products": json.loads(r.product_state_ids)}
                       for r, smiles in created]
            session.rollback()
            return planned
        session.commit()
    for reaction, smiles in created:
        logger.info("Reaction %d created in %s: %s (M=%d)", reaction.id, project, smiles, reaction.multiplicity)
    return [reaction.id for reaction, _ in created]


def retry_reaction(session: Session, reaction: TsReaction) -> TsReaction:
    """Restart a failed reaction at the stage it failed: that stage's and later tasks and geometries go.

    Refused (409) unless failed, or while any of those tasks has a job SLURM may run. Flushes only.
    """
    begin_write(session)
    session.refresh(reaction)
    if reaction.status != "failed":
        raise ReactionRefused(f"reaction {reaction.id} has not failed", 409)
    state = host_state(session, reaction)
    stage = reaction.stage
    later = set(STAGES[STAGES.index(stage):])
    task_ids = [t.id for t, i in host_tasks(session, state) if i.get("stage") in later] if state is not None else []
    _refuse_mid_sbatch(session, task_ids)
    if in_flight_jobs(session, task_ids):
        raise ReactionRefused("the reaction still has jobs queued or running; cancel them first", 409)
    # Up to the endpoints every geometry goes; later only the dropped tasks' and the CI restart's.
    geometry_ids = []
    if state is not None:
        for geom in session.exec(select(MoleculeGeometry).where(MoleculeGeometry.state_id == state.id)).all():
            if (STAGES.index(stage) <= STAGES.index("endpoints") or geom.origin_task_id in task_ids
                    or (geom.label == "ts_ci" and STAGES.index(stage) <= STAGES.index("ts_opt"))):
                geometry_ids.append(geom.id)
    job_ids = list(session.exec(select(ComputationJob.id).where(col(ComputationJob.task_id).in_(task_ids))).all()) \
        if task_ids else []
    _delete_task_rows(session, task_ids, geometry_ids, job_ids)
    if stage == "mapping":
        reaction.mapping_json = reaction.active_bonds_json = None
    if STAGES.index(stage) <= STAGES.index("neb"):
        reaction.neb_level = reaction_options(reaction).get("neb_level", "gxtb")
    if STAGES.index(stage) <= STAGES.index("irc"):
        reaction.flag = None
    reaction.status = "created" if stage == "mapping" else "running"
    reaction.error = None
    reaction.updated_at = datetime.now(timezone.utc)
    session.add(reaction)
    session.flush()
    return reaction
