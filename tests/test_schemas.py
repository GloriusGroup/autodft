"""The five view models validate on a FakeCluster database, and every refusal carries detail, code and status."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError
from sqlmodel import col, select

from autodft import accounts, paths, schemas
from autodft.analysis import densities
from autodft.api import admin_ops, project_jobs, submission
from autodft.api.submission import SubmitBatchRequest, plan_batch, queue_entries
from autodft.controller_lock import LockHeld
from autodft.db import get_session
from autodft.engine import entrypoint_processor
from autodft.engine.transition_states import ReactionRefused
from autodft.extraction import results as stored
from autodft.models import (
    ComputationJob, ComputationTask, JobResult, Molecule, MoleculeState, ProjectJob, ProjectJobKind, ProjectJobStatus,
    TaskStatus, TaskType,
)
from autodft.models.state import state_metadata
from autodft.qm.orca import versions
from autodft.qm.orca.parser import failed_checks
from autodft.refusals import CODES, Refused, confirmation_mismatch
from tests.fakes import BUTANONE_XYZ, fake_cluster, run_until_idle

# The workflow markers the reconcilers write into a state's metadata (engine.photophysics.mark).
PROGRESS = ("esd_seed", "esd_done", "esd_skipped", "s0_seed", "s0_verticals")


@pytest.fixture()
def finished(tmp_path, monkeypatch):
    """Butanone S0 with T1, its optimisations and singlepoints run to completion."""
    monkeypatch.setattr(entrypoint_processor, "_generate_initial_xyz", lambda smiles: BUTANONE_XYZ)
    with fake_cluster(tmp_path) as (worker, _, _):
        body = SubmitBatchRequest(smiles_list=["CCC(C)=O"], project="p", request_t1=True, skip_confsearch=True,
                                  request_singlepoint_vertical_excitations=False, imag_freq_tolerance=-50)
        with get_session() as session:
            project, accepted, _ = plan_batch(session, body, "admin", body.smiles_list, True)
            queue_entries(session, project, [entry for _, entry, _ in accepted], owner="admin")
        run_until_idle(worker)
        yield


def _round_trip(model):
    return type(model).model_validate_json(model.model_dump_json())


def _molecule(session, row: Molecule) -> schemas.Molecule:
    states = session.exec(select(MoleculeState).where(MoleculeState.molecule_id == row.id)
                          .order_by(col(MoleculeState.id))).all()
    out = []
    for st in states:
        meta = state_metadata(st)
        tasks = session.exec(select(ComputationTask).where(ComputationTask.state_id == st.id)).all()
        out.append({
            "id": st.id, "label": st.description, "charge": st.charge, "multiplicity": st.multiplicity,
            "method": {"header_ids": dict(zip(("confsearch", "optimization", "singlepoint"), stored.method_family(st))),
                       "advanced": meta.get("advanced"), "orca_version": versions.of(meta)},
            "request": {k: v for k, v in meta.items() if k not in PROGRESS + ("advanced", "orca_version")},
            "progress": {k: meta[k] for k in PROGRESS if k in meta},
            "counts": {s.value: sum(t.status == s for t in tasks) for s in TaskStatus},
        })
    return schemas.Molecule(id=row.id, smiles=row.smiles, project=row.project_name, kind=row.kind or "species",
                            archived=row.archived, priority=row.priority, created_at=row.created_at, states=out)


def _task(session, task: ComputationTask) -> schemas.Task:
    jobs = session.exec(select(ComputationJob).where(ComputationJob.task_id == task.id)).all()
    return schemas.Task(
        id=task.id, molecule_id=session.get(MoleculeState, task.state_id).molecule_id, state_id=task.state_id,
        type=task.task_type, status=task.status, depends_on=task.depends_on_task_id,
        input_geometry_id=task.input_geometry_id, output_geometry_id=task.output_geometry_id,
        jobs=[{"id": j.id, "attempt": j.attempt, "slurm_jobid": j.slurm_jobid, "slurm_status": j.slurm_status,
               "success": j.success, "failed_checks": sorted(failed_checks(j.fail_reason)),
               "fail_reason": j.fail_reason, "orca_version": j.orca_version, "path": j.job_path,
               "started": j.time_start, "ended": j.time_end, "counts": j.attempt > (task.retry_base or 0)}
              for j in jobs])


def _result(session, job: ComputationJob) -> schemas.Result:
    row = session.exec(select(JobResult).where(JobResult.job_id == job.id)).one()
    record = json.loads(row.data_json)
    task = session.get(ComputationTask, job.task_id)
    state = session.get(MoleculeState, task.state_id)
    return schemas.Result(
        task_id=task.id, job_id=job.id, parser_version=row.parser_version, orca_version=job.orca_version,
        energy_eh=record.pop("energy"), g_minus_e_el_eh=record.pop("free_energy_correction"), observables=record,
        exclusion=stored.record_exclusion(record, state) if task.task_type == TaskType.optimization else None)


def test_the_view_models_validate_on_a_finished_run(finished):
    with get_session() as session:
        [row] = session.exec(select(Molecule)).all()
        molecule = _round_trip(_molecule(session, row))
        tasks = [_round_trip(_task(session, t)) for t in session.exec(select(ComputationTask)).all()]
        results = [_round_trip(_result(session, j)) for j in session.exec(select(ComputationJob)).all()]
        session.add(ProjectJob(qualified_name="admin/p", kind=ProjectJobKind.export_csv, params_json='{"a": 1}'))
        session.commit()
        operation = _round_trip(schemas.Operation.model_validate(
            project_jobs.serialize(session.exec(select(ProjectJob)).one())))

    assert (molecule.project, molecule.kind) == ("admin/p", "species")
    assert [(s.label, s.charge, s.multiplicity) for s in molecule.states] == [("S0", 0, 1), ("T1", 0, 3)]
    s0 = molecule.states[0]
    assert s0.method["header_ids"]["confsearch"] is None and s0.method["orca_version"]
    assert s0.counts == {"created": 0, "pending": 0, "successful": 2, "failed": 0}
    assert s0.request["imag_freq_tolerance"] == -50 and "orca_version" not in s0.request and s0.progress == {}

    assert {(t.type, t.status) for t in tasks} == {(TaskType.optimization, TaskStatus.successful),
                                                   (TaskType.singlepoint, TaskStatus.successful)}
    assert all(t.molecule_id == molecule.id and [j.attempt for j in t.jobs] == [1] for t in tasks)
    assert all(j.counts and j.failed_checks == [] and j.retry_actions == [] for t in tasks for j in t.jobs)

    assert len(results) == 4 and all(r.energy_eh < 0 and r.parser_version for r in results)
    opts = [r for r in results if "imaginary" in r.observables]
    assert len(opts) == 2 and all(r.exclusion is None for r in opts)

    assert (operation.project, operation.kind, operation.status) == ("admin/p", ProjectJobKind.export_csv,
                                                                   ProjectJobStatus.running)
    assert operation.params == {"a": 1}


def test_a_submission_takes_molecules_or_reactions():
    one = schemas.Submission(smiles="C=O", project="p")
    many = schemas.Submission(smiles_list=["C=O", "CO"], extend=True)
    reactions = schemas.Submission(reactions=[{"reactants": [1], "products": [2, 3], "multiplicity": 1}])
    assert (one.smiles, many.smiles_list, many.extend) == ("C=O", ["C=O", "CO"], True)
    assert reactions.reactions[0].products == [2, 3]
    with pytest.raises(ValidationError):
        schemas.Submission(smiles="C", request_tl=True)
    with pytest.raises(ValidationError):
        schemas.Submission(reactions=[{"reactants": [], "products": [1]}])


# One instance of every refusal type, with the status and code it carries.
REFUSALS = [
    (submission.SubmissionRefused("bad option"), 400, "invalid_option"),
    (ReactionRefused("the products are the reactants"), 400, "invalid_request"),
    (ReactionRefused("reaction 1 has not failed", 409), 409, "conflict"),
    (project_jobs.JobInProgress("busy"), 409, "project_busy"),
    (project_jobs.ProjectGone("gone"), 404, "not_found"),
    (admin_ops.WipeInProgress("wiping"), 409, "project_busy"),
    (admin_ops.WipeRefused("protected"), 409, "conflict"),
    (accounts.AccountError("exists"), 400, "invalid_request"),
    (paths.InvalidProjectName("../x"), 400, "invalid_name"),
    (densities.CubeBusy("busy"), 503, "unavailable"),
    (LockHeld("held"), 409, "conflict"),
    (confirmation_mismatch("p", "q"), 400, "confirmation_required"),
]


@pytest.mark.parametrize("refusal, status, code", REFUSALS, ids=lambda x: type(x).__name__ if isinstance(x, Exception)
                         else None)
def test_every_refusal_carries_detail_code_and_status(refusal, status, code):
    assert isinstance(refusal, Refused)
    assert (refusal.status, refusal.code) == (status, code)
    assert refusal.body() == {"detail": str(refusal), "code": code}


def test_extra_fields_follow_the_code():
    refused = submission.SubmissionRefused("RDKit could not parse 'C1'.", code="invalid_smiles", validation={"v": 0})
    assert list(refused.body()) == ["detail", "code", "validation"]
    assert set(CODES.values()) >= {"invalid_request", "forbidden", "not_found", "conflict"}
