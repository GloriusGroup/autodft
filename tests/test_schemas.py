"""The five view models validate on a FakeCluster database, and every refusal carries detail, code and status."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
from pydantic import ValidationError
from sqlmodel import select

from autodft import accounts, paths, schemas, service
from autodft.analysis import densities
from autodft.api import admin_ops, project_jobs, submission
from autodft.api.identity import local_admin
from autodft.api.submission import SubmitBatchRequest, plan_batch, queue_entries
from autodft.controller_lock import LockHeld
from autodft.db import get_session
from autodft.engine import entrypoint_processor
from autodft.engine.transition_states import ReactionRefused
from autodft.models import Molecule, ProjectJob, ProjectJobKind, ProjectJobStatus, TaskStatus, TaskType
from autodft.refusals import CODES, Refused, confirmation_mismatch
from tests.fakes import BUTANONE_XYZ, fake_cluster, run_until_idle

ADMIN = local_admin()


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


def test_the_view_models_validate_on_a_finished_run(finished):
    with get_session() as session:
        [row] = session.exec(select(Molecule)).all()
    found = service.status(ADMIN, molecule_id=row.id)
    molecule = schemas.Molecule.model_validate_json(json.dumps(found["molecule"]))
    tasks = [schemas.Task.model_validate_json(json.dumps(t)) for t in found["tasks"]]
    results = [schemas.Result.model_validate_json(json.dumps(r))
               for r in service.results(ADMIN, "admin/p", "conformers")["results"]]
    with get_session() as session:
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


def test_search_pages_and_refuses_what_it_cannot_list(finished):
    jobs = service.search(ADMIN, "jobs", project="admin/p", limit=1)
    assert len(jobs["items"]) == 1 and jobs["total"] == 4
    assert service.search(ADMIN, "tasks", project="admin/p", offset=3)["total"] == 4
    json.dumps(service.search(ADMIN, "projects"))
    for kind in ("operations", "nothing"):
        with pytest.raises(Refused):
            service.search(ADMIN, kind)
    for bad in ({"limit": -1}, {"offset": -1}, {"status": "failed"}):
        with pytest.raises(Refused):
            service.search(ADMIN, "queue", **bad)


@pytest.mark.parametrize("call", [
    lambda: service.status(ADMIN, view="nothing"),
    lambda: service.status(ADMIN, view="molecules"),
    lambda: service.status(ADMIN, molecule_id=1, project="admin/p"),
    lambda: service.results(ADMIN, "admin/p", "nothing"),
    lambda: service.results(ADMIN, "admin/p", "energies", molecule_id=1),
    lambda: service.results(ADMIN, "admin/p", "file", task_id=1),
])
def test_the_verbs_refuse_arguments_they_do_not_take(finished, call):
    with pytest.raises(Refused):
        call()


def test_the_library_imports_no_web_stack():
    loaded = subprocess.run(
        [sys.executable, "-c", "import sys, autodft.service; "
         "print(sorted({m.split('.')[0] for m in sys.modules} & {'fastapi', 'starlette'}))"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    assert loaded == "[]"
