"""Retrying and deleting transition-state reactions (autodft.api.ts_ops)."""

from __future__ import annotations

import pytest
from sqlmodel import select

from autodft.api import admin_ops, ts_ops
from autodft.engine import transition_states as ts
from autodft.models import ComputationJob, Molecule, MoleculeState
from autodft.models.ts_reaction import TsReaction
from autodft.refusals import Refused
from tests.test_ts_engine import (  # noqa: F401
    _fail_task, _geom, _inputs, _tasks, _tick, _to_neb, _to_ts_opt, project,
)


def test_retry_restarts_a_failed_reaction_at_its_stage(session, project, tmp_path):  # noqa: F811
    reaction = _to_neb(session, project)
    [neb] = _tasks(session, reaction, "neb")
    _fail_task(session, neb, tmp_path, "['NEB Convergence']")
    _tick(session)
    _fail_task(session, _tasks(session, reaction, "neb")[1], tmp_path, "['NEB Convergence']")
    _tick(session)
    assert reaction.status == "failed"
    ends = (neb.input_geometry_id, _inputs(neb)["product_geometry_id"])
    ts_ops.retry_reaction(session, reaction)
    session.commit()
    with pytest.raises(ts.ReactionRefused) as info:
        ts_ops.retry_reaction(session, reaction)
    assert info.value.status == 409
    session.rollback()
    assert (reaction.stage, reaction.status, reaction.error, reaction.neb_level) == ("neb", "running", None, "gxtb")
    assert _tasks(session, reaction) == [] and all(_geom(session, g) is not None for g in ends)
    _tick(session)
    [again] = _tasks(session, reaction, "neb")
    assert (again.input_geometry_id, _inputs(again)["product_geometry_id"]) == ends


def test_retry_refuses_while_jobs_run(session, project, tmp_path):  # noqa: F811
    reaction = _to_neb(session, project)
    [neb] = _tasks(session, reaction, "neb")
    session.add(ComputationJob(task_id=neb.id, attempt=1, job_path=str(tmp_path), slurm_jobid="1",
                               slurm_status="RUNNING"))
    reaction.status = "failed"
    session.add(reaction)
    session.commit()
    with pytest.raises(ts.ReactionRefused, match="jobs queued or running"):
        ts_ops.retry_reaction(session, reaction)


def test_retry_and_delete_refuse_a_job_mid_sbatch(session, project, tmp_path):  # noqa: F811
    reaction = _to_neb(session, project)
    [neb] = _tasks(session, reaction, "neb")
    session.add(ComputationJob(task_id=neb.id, attempt=1, job_path=str(tmp_path), slurm_status="SUBMITTING"))
    reaction.status = "failed"
    session.add(reaction)
    session.commit()
    for call in (ts_ops.retry_reaction, lambda s, r: admin_ops.wipe_molecule(s, r.host_molecule_id, tmp_path)):
        with pytest.raises(Refused, match="no SLURM job id") as info:
            call(session, reaction)
        assert info.value.status == 409
        session.rollback()


def test_delete_removes_the_reaction_and_its_host(session, project, tmp_path):  # noqa: F811
    reaction = _to_ts_opt(session, project, tmp_path)
    [neb, opt] = _tasks(session, reaction)
    session.add(ComputationJob(task_id=opt.id, attempt=1, job_path=str(tmp_path), slurm_jobid="77",
                               slurm_status="RUNNING"))
    session.commit()
    host_id, reaction_id = reaction.host_molecule_id, reaction.id
    cancelled = []
    scheduler = type("S", (), {"cancel_many": lambda self, ids, timeout=None: cancelled.extend(ids) or len(ids)})()
    counts = admin_ops.wipe_molecule(session, host_id, tmp_path / "comp", scheduler=scheduler)["rows"]
    assert counts["ts_reactions"] == 1 and counts["molecules"] == 1 and counts["tasks"] == 2
    assert cancelled == ["77"]
    assert session.get(TsReaction, reaction_id) is None and session.get(Molecule, host_id) is None
    assert session.exec(select(MoleculeState).where(MoleculeState.molecule_id == host_id)).all() == []
    assert len(session.exec(select(Molecule)).all()) == 2


def test_wiping_a_host_molecule_deletes_its_reaction(session, project):  # noqa: F811
    reaction = _to_neb(session, project)
    species_ids = [m.id for m in session.exec(select(Molecule).where(Molecule.kind.is_(None))).all()]
    assert "ts_reactions" not in admin_ops._delete_molecule_rows(session, species_ids[:1])
    reaction_id = reaction.id
    counts = admin_ops._delete_molecule_rows(session, [reaction.host_molecule_id])
    session.commit()
    assert counts["ts_reactions"] == 1 and session.get(TsReaction, reaction_id) is None


def test_wipe_previews_count_hosted_reactions_only_when_there_are_any(session, project, tmp_path):  # noqa: F811
    reaction = _to_neb(session, project)
    species = session.exec(select(Molecule).where(Molecule.kind.is_(None))).first()
    # D22: a species the reaction uses takes it along.
    assert admin_ops.preview_molecule_wipe(session, species.id, tmp_path)["rows"]["ts_reactions"] == 1
    host = admin_ops.preview_molecule_wipe(session, reaction.host_molecule_id, tmp_path)
    assert host["rows"]["ts_reactions"] == 1
    project_rows = admin_ops.preview_project_wipe(session, species.project_name, tmp_path, tmp_path)["rows"]
    assert project_rows["ts_reactions"] == 1
    other = Molecule(smiles="C", project_name="nho/other")
    session.add(other)
    session.commit()
    assert "ts_reactions" not in admin_ops.preview_project_wipe(session, "nho/other", tmp_path, tmp_path)["rows"]
