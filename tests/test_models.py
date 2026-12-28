"""Tests for the AutoDFT ORM models."""

from __future__ import annotations

from datetime import datetime

from sqlmodel import Session

from autodft.models import (
    CalculationEntrypoint,
    ComputationJob,
    ComputationTask,
    Molecule,
    MoleculeGeometry,
    MoleculeState,
    SlurmStatus,
    TaskStatus,
    TaskType,
)


def test_rows_get_their_defaults(session: Session, sample_task: ComputationTask):
    mol = Molecule(smiles="C")
    job = ComputationJob(task_id=sample_task.id)
    entry = CalculationEntrypoint(smiles="CCO", request_metadata="{}", priority=5)
    task = ComputationTask(task_type=TaskType.singlepoint, state_id=sample_task.state_id,
                           header_id=sample_task.header_id)
    session.add_all([mol, job, entry, task])
    session.commit()
    for row in (mol, job, entry, task):
        session.refresh(row)

    assert mol.project_name == "default"
    assert isinstance(mol.created_at, datetime)
    assert task.status == TaskStatus.created
    assert (job.attempt, job.success, job.fail_reason) == (1, None, None)
    assert entry.time_started is None


def test_relationships_link_both_ways(
    session: Session, sample_molecule: Molecule, sample_state: MoleculeState,
    sample_geometry: MoleculeGeometry, sample_task: ComputationTask, sample_job: ComputationJob,
):
    session.add(MoleculeState(molecule_id=sample_molecule.id, description="T1", multiplicity=3, charge=0))
    session.add(ComputationJob(task_id=sample_task.id, attempt=2))
    session.commit()
    for row in (sample_molecule, sample_state, sample_task, sample_job):
        session.refresh(row)

    assert {s.description for s in sample_molecule.states} == {"S0", "T1"}
    assert sample_state.molecule.id == sample_molecule.id
    assert [g.id for g in sample_state.geometries] == [sample_geometry.id]
    assert [t.id for t in sample_state.tasks] == [sample_task.id]
    assert sample_task.state.id == sample_state.id
    assert sorted(j.attempt for j in sample_task.jobs) == [1, 2]
    assert sample_job.task.id == sample_task.id


def test_every_task_type_and_status_round_trips(session: Session, sample_state: MoleculeState, sample_header):
    tasks = [ComputationTask(task_type=t, state_id=sample_state.id, header_id=sample_header.id) for t in TaskType]
    tasks += [ComputationTask(task_type=TaskType.optimization, status=s, state_id=sample_state.id,
                              header_id=sample_header.id) for s in TaskStatus]
    session.add_all(tasks)
    session.commit()
    ids = [t.id for t in tasks]
    session.expire_all()

    stored = [session.get(ComputationTask, i) for i in ids]
    assert [t.task_type for t in stored[:len(TaskType)]] == list(TaskType)
    assert [t.status for t in stored[len(TaskType):]] == list(TaskStatus)


def test_status_values_are_their_names():
    assert all(s.value == s.name for s in TaskStatus)
    assert all(s.value == s.name for s in SlurmStatus)
