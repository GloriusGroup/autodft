"""Engine rules: unchanged reruns, deterministic build errors, conformer energies, defaults."""

from __future__ import annotations

import pytest
from sqlmodel import select

from autodft.config import Settings
from autodft.engine import conformer_selection
from autodft.engine.entrypoint_processor import _new_state_metadata, get_charge_and_multiplicity
from autodft.engine.state_machine import (
    _build_job, _create_conformer_geometries, _followup_confsearch, create_retry_jobs,
)
from autodft.models import ComputationJob, ComputationTask, MoleculeGeometry, TaskStatus, TaskType
from autodft.qm.orca.parser import OrcaParser
from tests.test_uvvis_tasks import _s0_with_opt


def _singlepoint(session, tmp_path, header_text=None):
    state, opt = _s0_with_opt(session, {}, **({"header_text": header_text} if header_text else {}))
    task = ComputationTask(
        task_type=TaskType.singlepoint, status=TaskStatus.pending, state_id=state.id,
        header_id=state.singlepoint_header_id, input_geometry_id=opt.output_geometry_id,
        task_path=str(tmp_path / "sp"),
    )
    session.add(task)
    session.commit()
    return task


def _jobs(session, task):
    return session.exec(select(ComputationJob).where(ComputationJob.task_id == task.id)
                        .order_by(ComputationJob.attempt)).all()


def _fail_last(session, task, reason):
    job = _jobs(session, task)[-1]
    job.success, job.fail_reason = False, reason
    session.add(job)
    session.commit()


class TestUnchangedRerun:
    def _settings(self):
        settings = Settings()
        settings.pipeline.max_attempts = 5
        return settings

    def test_a_failure_no_strategy_changes_fails_after_one_unchanged_rerun(self, session, tmp_path):
        settings, task = self._settings(), _singlepoint(session, tmp_path)
        assert _build_job(session, task, 1, settings, OrcaParser())
        session.commit()
        _fail_last(session, task, "['No Error Banner']")
        create_retry_jobs(session, settings, OrcaParser())
        assert len(_jobs(session, task)) == 2 and task.status == TaskStatus.pending
        _fail_last(session, task, "['No Error Banner']")
        create_retry_jobs(session, settings, OrcaParser())
        jobs = _jobs(session, task)
        assert task.status == TaskStatus.failed and len(jobs) == 3 and jobs[-1].job_path is None
        assert jobs[-1].fail_reason == "['No Error Banner'] again after an unchanged rerun"

    @pytest.mark.parametrize("reason", ["['Crashed']", "['Stalled']", "['Copy-back']", "SLURM has no record of the job"])
    def test_infrastructure_failures_keep_rerunning(self, session, tmp_path, reason):
        settings, task = self._settings(), _singlepoint(session, tmp_path)
        assert _build_job(session, task, 1, settings, OrcaParser())
        session.commit()
        for _ in range(3):
            _fail_last(session, task, reason)
            create_retry_jobs(session, settings, OrcaParser())
        assert task.status == TaskStatus.pending and len(_jobs(session, task)) == 4

    def test_a_different_failure_is_retried(self, session, tmp_path):
        settings, task = self._settings(), _singlepoint(session, tmp_path)
        assert _build_job(session, task, 1, settings, OrcaParser())
        session.commit()
        for reason in ("['No Error Banner']", "['Absorption Spectrum']"):
            _fail_last(session, task, reason)
            create_retry_jobs(session, settings, OrcaParser())
        assert task.status == TaskStatus.pending and len(_jobs(session, task)) == 3


def test_a_header_conflict_fails_the_task_at_once(session, tmp_path):
    from autodft import categories

    state, opt = _s0_with_opt(session, {categories.DENSITIES: True},
                              header_text="!B3LYP def2-SVP\n%plots\n  Format Gaussian_Cube\nend\n")
    task = ComputationTask(
        task_type=TaskType.singlepoint, status=TaskStatus.created, state_id=state.id,
        header_id=state.singlepoint_header_id, input_geometry_id=opt.output_geometry_id,
        task_path=str(tmp_path / "sp"),
    )
    session.add(task)
    session.commit()
    assert not _build_job(session, task, 1, Settings(), OrcaParser())
    [job] = _jobs(session, task)
    assert task.status == TaskStatus.failed and job.job_path is None and "%plots" in job.fail_reason
    assert not any((tmp_path / "sp").glob("job_*"))


def test_conformer_energies_stay_out_of_the_absolute_energy_column(session, sample_state, sample_header):
    task = ComputationTask(task_type=TaskType.confsearch, state_id=sample_state.id, header_id=sample_header.id)
    session.add(task)
    session.commit()
    _create_conformer_geometries(session, task, ["b", "a"], -230.5, [0.0, 0.4])
    session.commit()
    geoms = session.exec(select(MoleculeGeometry).order_by(MoleculeGeometry.id)).all()
    assert [(g.energy, g.relative_energy) for g in geoms] == [(None, 0.0), (None, 0.4)]


def test_followups_order_new_and_old_conformer_rows_alike(session, sample_state, sample_header):
    sample_state.optimization_header_id = sample_header.id
    task = ComputationTask(task_type=TaskType.confsearch, state_id=sample_state.id, header_id=sample_header.id)
    session.add_all([sample_state, task])
    session.commit()
    # An older row kept GOAT's kcal/mol in energy.
    session.add_all([
        MoleculeGeometry(state_id=sample_state.id, xyz_data="new-high", relative_energy=0.9, origin_task_id=task.id),
        MoleculeGeometry(state_id=sample_state.id, xyz_data="old-low", energy=0.1, origin_task_id=task.id),
    ])
    session.commit()
    _followup_confsearch(session, task, sample_state, {"max_conformers_S0": 1})
    session.commit()
    [opt] = session.exec(select(ComputationTask).where(ComputationTask.task_type == TaskType.optimization)).all()
    assert session.get(MoleculeGeometry, opt.input_geometry_id).xyz_data == "old-low"


def test_one_max_conformers_default(session, sample_state, sample_header):
    assert _new_state_metadata("S0", {}, None)["max_conformers_S0"] == conformer_selection.MAX_CONFORMERS_DEFAULT
    sample_state.optimization_header_id = sample_header.id
    task = ComputationTask(task_type=TaskType.confsearch, state_id=sample_state.id, header_id=sample_header.id)
    session.add_all([sample_state, task])
    session.commit()
    for i in range(3):
        session.add(MoleculeGeometry(state_id=sample_state.id, xyz_data=str(i), relative_energy=float(i),
                                     origin_task_id=task.id))
    session.commit()
    _followup_confsearch(session, task, sample_state, {})
    session.commit()
    opts = session.exec(select(ComputationTask).where(ComputationTask.task_type == TaskType.optimization)).all()
    assert len(opts) == conformer_selection.MAX_CONFORMERS_DEFAULT


def test_an_unparsable_smiles_has_no_charge_or_multiplicity():
    with pytest.raises(ValueError, match="could not parse"):
        get_charge_and_multiplicity("C1CC(")


def test_without_rdkit_there_is_no_guess(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_rdkit(name, *args, **kwargs):
        if name.startswith("rdkit"):
            raise ImportError("no rdkit")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_rdkit)
    with pytest.raises(ValueError, match="RDKit is not installed"):
        get_charge_and_multiplicity("[CH3]")


def test_an_in_memory_database_makes_no_directory(monkeypatch, tmp_path):
    from autodft import db

    monkeypatch.chdir(tmp_path)
    made = []
    monkeypatch.setattr("pathlib.Path.mkdir", lambda self, *a, **k: made.append(self))
    settings = Settings()
    monkeypatch.setattr(type(settings), "database_url", property(lambda self: "sqlite:///:memory:"))
    db.reset_engine()
    try:
        db.get_engine(settings)
    finally:
        db.reset_engine()
    assert made == []
