"""The write verbs submit, export, rerun and cancel: dry runs, typed refusals, and every verb's --json contract."""

from __future__ import annotations

import json

import pytest
from sqlmodel import select
from typer.testing import CliRunner

from autodft import service
from autodft.api.identity import local_admin
from autodft.cli.main import app
from autodft.db import get_session
from autodft.engine import entrypoint_processor
from autodft.models import (
    CalculationEntrypoint, ComputationTask, ProjectJob, ProjectJobKind, ProjectJobStatus, TaskStatus, TaskType,
)
from autodft.refusals import Refused
from tests.fakes import BUTANONE_XYZ, fake_cluster, run_until_idle

ADMIN = local_admin()
runner = CliRunner()


@pytest.fixture()
def config(tmp_path, monkeypatch):
    """Butanone S0 in admin/p, optimised and singlepointed; the --config of its database."""
    monkeypatch.setattr(entrypoint_processor, "_generate_initial_xyz", lambda smiles: BUTANONE_XYZ)
    with fake_cluster(tmp_path) as (worker, _, settings):
        service.submit(ADMIN, service.Submission(smiles_list=["CCC(C)=O"], project="p", skip_confsearch=True,
                                                 imag_freq_tolerance=-50,
                                                 request_singlepoint_vertical_excitations=False))
        run_until_idle(worker)
        path = tmp_path / "config.toml"
        path.write_text(f'[storage]\ndata_path = "{settings.data_path}"\n')
        yield path


def _task(task_type: TaskType) -> ComputationTask:
    with get_session() as session:
        return session.exec(select(ComputationTask).where(ComputationTask.task_type == task_type)).one()


def _fail(task_id: int) -> None:
    with get_session() as session:
        session.get(ComputationTask, task_id).status = TaskStatus.failed
        session.commit()


def _count(model) -> int:
    with get_session() as session:
        return len(session.exec(select(model)).all())


@pytest.mark.parametrize("args, verb", [
    (["status"], lambda: service.status(ADMIN)),
    (["status", "--molecule", "1"], lambda: service.status(ADMIN, molecule_id=1)),
    (["status", "--project", "admin/p"], lambda: service.status(ADMIN, project="admin/p")),
    (["status", "--project", "admin/p", "--view", "extend"],
     lambda: service.status(ADMIN, project="admin/p", view="extend")),
    (["search", "molecules", "--project", "admin/p"],
     lambda: service.search(ADMIN, "molecules", project="admin/p", limit=20)),
    (["search", "tasks", "--status", "successful"],
     lambda: service.search(ADMIN, "tasks", status="successful", limit=20)),
    (["search", "jobs", "--task", "1"], lambda: service.search(ADMIN, "jobs", task_id=1, limit=20)),
    (["search", "queue"], lambda: service.search(ADMIN, "queue", limit=20)),
    (["search", "reactions", "--project", "admin/p"],
     lambda: service.search(ADMIN, "reactions", project="admin/p", limit=20)),
    (["results", "--project", "admin/p", "--view", "conformers"],
     lambda: service.results(ADMIN, "admin/p", "conformers")),
    (["results", "--project", "admin/p", "--view", "energies"], lambda: service.results(ADMIN, "admin/p", "energies")),
    (["rerun", "--project", "admin/p", "--dry-run"], lambda: service.rerun(ADMIN, project="admin/p", dry_run=True)),
    (["rerun", "--all", "--dry-run"], lambda: service.rerun(ADMIN, all_projects=True, dry_run=True)),
    (["rerun", "--task", "1", "--force", "--dry-run"],
     lambda: service.rerun(ADMIN, task_id=1, force=True, dry_run=True)),
    (["cancel", "--molecule", "1"], lambda: service.cancel(ADMIN, molecule_id=1)),
    (["cancel", "--project", "admin/p"], lambda: service.cancel(ADMIN, project="admin/p")),
    (["submit", "--smiles", "CCO", "--project", "q", "--dry-run"],
     lambda: service.submit(ADMIN, service.Submission(smiles_list=["CCO"], project="q"), dry_run=True, atomic=True)),
    (["submit", "--extend", "--project", "p", "--request-t1", "--dry-run"],
     lambda: service.submit(ADMIN, service.Submission(extend=True, project="admin/p", request_t1=True), dry_run=True,
                            atomic=True)),
])
def test_json_prints_exactly_what_the_verb_returns(config, args, verb):
    result = runner.invoke(app, [*args, "--json", "--config", str(config)])
    assert result.exit_code == 0, result.output
    got, want = json.loads(result.stdout), json.loads(json.dumps(verb()))
    # The overview's clock moves between the two calls.
    for found in (got, want):
        found.pop("server_time", None)
    assert got == want


def test_export_json_prints_exactly_what_the_verb_returned(config, tmp_path, monkeypatch):
    """The finished Operation carries its timestamps, so the CLI's own call is compared."""
    returned = []
    real = service.export
    monkeypatch.setattr(service, "export", lambda *a, **k: returned.append(real(*a, **k)) or returned[-1])
    out = tmp_path / "p.json"
    result = runner.invoke(app, ["export", "--project", "admin/p", "--format", "json", "-o", str(out), "--json",
                                 "--config", str(config)])
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == json.dumps(returned[0]) and returned[0]["status"] == "successful"
    assert out.exists()


def test_a_refusal_prints_its_envelope_with_json(config):
    result = runner.invoke(app, ["rerun", "--task", "999", "--json", "--config", str(config)])
    assert result.exit_code == 1
    assert json.loads(result.stdout) == {"detail": "Task #999 not found; search kind tasks lists their ids.",
                                         "code": "not_found", "status": 404}


def test_a_submit_with_a_refused_line_is_refused_whole_and_queues_nothing(config, tmp_path):
    batch = tmp_path / "m.csv"
    batch.write_text("CCO\nnot-a-smiles\n")
    before = _count(CalculationEntrypoint)
    result = runner.invoke(app, ["submit", "--file", str(batch), "--project", "q", "--json",
                                 "--config", str(config)])
    assert result.exit_code == 1
    out = json.loads(result.stdout)
    assert (out["code"], out["status"], out["detail"]) == ("invalid_smiles", 400, "Nothing queued: 1 of 2 refused.")
    assert [r["smiles"] for r in out["rejected"]] == ["not-a-smiles"] and set(out["validation"]) == {
        "CCO", "not-a-smiles"}
    assert _count(CalculationEntrypoint) == before


def test_atomic_queues_nothing_when_a_line_is_refused_at_queueing_time(config, monkeypatch):
    """A line that passed a dry run but is refused when queued (another submission came first): nothing goes in."""
    from autodft.api.submission import SubmissionRefused
    from autodft.models import Project

    spec = service.Submission(smiles_list=["CCO", "CCN"], project="q")
    assert [q["smiles"] for q in service.submit(ADMIN, spec, dry_run=True, atomic=True)["queued"]] == ["CCO", "CCN"]
    real = service.check_molecule

    def conflicting(session, body, smiles, *args):
        if smiles == "CCN":
            raise SubmissionRefused("CCN is already in the project.", code="conflict", validation={})
        return real(session, body, smiles, *args)

    monkeypatch.setattr(service, "check_molecule", conflicting)
    before = (_count(CalculationEntrypoint), _count(Project))
    with pytest.raises(Refused) as refused:
        service.submit(ADMIN, spec, atomic=True)
    assert refused.value.code == "conflict" and [r["smiles"] for r in refused.value.extra["rejected"]] == ["CCN"]
    assert (_count(CalculationEntrypoint), _count(Project)) == before


def test_rerun_of_a_busy_project_is_refused_with_its_code(config):
    sp = _task(TaskType.singlepoint)
    _fail(sp.id)
    with get_session() as session:
        session.add(ProjectJob(qualified_name="admin/p", kind=ProjectJobKind.export_csv,
                               status=ProjectJobStatus.running))
        session.commit()
    with pytest.raises(Refused) as refused:
        service.rerun(ADMIN, task_id=sp.id)
    assert (refused.value.status, refused.value.code) == (409, "project_busy")
    assert service.rerun(ADMIN, project="admin/p")["skipped"]["blocked"] == 1


def test_a_rerun_dry_run_writes_nothing(config):
    opt, sp = _task(TaskType.optimization), _task(TaskType.singlepoint)
    _fail(sp.id)
    assert service.rerun(ADMIN, task_id=opt.id, force=True, dry_run=True)["deleted"] == {
        "tasks": 1, "jobs": 2, "geometries": 1, "folders": 2}
    assert service.rerun(ADMIN, all_projects=True, dry_run=True)["reset"] == [sp.id]
    assert service.rerun(ADMIN, task_id=sp.id, dry_run=True)["reset"] == [sp.id]
    assert (_task(TaskType.optimization).status, _task(TaskType.singlepoint).status) == (
        TaskStatus.successful, TaskStatus.failed)
    assert service.rerun(ADMIN, task_id=sp.id)["reset"] == [sp.id]
    assert _task(TaskType.singlepoint).status == TaskStatus.created


def test_a_requeue_all_dry_run_sends_no_write(config):
    from sqlalchemy import event

    from autodft.db import get_engine

    sp, opt = _task(TaskType.singlepoint), _task(TaskType.optimization)
    _fail(sp.id)
    _fail(opt.id)
    writes = []

    def record(conn, cursor, statement, *args):
        if statement.lstrip().upper().startswith(("UPDATE", "INSERT", "DELETE")):
            writes.append(statement)

    event.listen(get_engine(), "before_cursor_execute", record)
    try:
        out = service.rerun(ADMIN, all_projects=True, dry_run=True)
    finally:
        event.remove(get_engine(), "before_cursor_execute", record)
    assert out["reset"] and writes == []


@pytest.mark.parametrize("kwargs, code", [
    ({}, "invalid_request"),
    ({"dry_run": True}, "invalid_request"),
    ({"task_id": 1, "all_projects": True}, "invalid_request"),
    ({"task_id": 1, "project": "admin/p"}, "invalid_request"),
    ({"project": "admin/p", "force": True}, "invalid_request"),
    ({"task_id": 999}, "not_found"),
])
def test_rerun_refusals_are_typed(config, kwargs, code):
    call = service.rerun if kwargs else service.cancel
    with pytest.raises(Refused) as refused:
        call(ADMIN, **kwargs)
    assert refused.value.code == code


def test_tasks_rerun_only_for_admin(config):
    from autodft.api.identity import Identity

    with pytest.raises(Refused) as refused:
        service.rerun(Identity(username="nho", is_admin=False, user_id=99), project="admin/p")
    assert refused.value.status in (403, 404)


def test_cancel_previews_by_default_and_deletes_only_on_the_confirmation(config):
    preview = service.cancel(ADMIN, project="admin/p")
    assert preview["confirmation_required"] == "admin/p" and preview["rows"]["molecules"] == 1
    with pytest.raises(Refused) as refused:
        service.cancel(ADMIN, project="admin/p", confirm="p", dry_run=False)
    assert refused.value.code == "confirmation_required"
    assert service.cancel(ADMIN, molecule_id=1)["confirmation_required"] == "CCC(C)=O"
    assert service.cancel(ADMIN, molecule_id=1, confirm="CCC(C)=O", dry_run=False)["wiped"] is True
    assert service.search(ADMIN, "molecules")["total"] == 0


def test_export_with_wait_runs_here_and_records_nothing(config, tmp_path):
    job = service.export(ADMIN, "admin/p", "csv", wait=True, output=str(tmp_path / "out.csv"))
    assert (job["id"], job["status"], job["result"]["path"]) == (None, "successful", str(tmp_path / "out.csv"))
    assert (tmp_path / "out.csv").read_text().startswith("molecule_id,smiles,")
    assert _count(ProjectJob) == 0
    for kwargs, code in (({"format": "pdf"}, "invalid_request"), ({"output": "x.csv"}, "invalid_request"),
                         ({"archive": True, "confirm": "p"}, "confirmation_required")):
        with pytest.raises(Refused) as refused:
            service.export(ADMIN, "admin/p", **kwargs)
        assert refused.value.code == code


def test_an_extend_dry_run_plans_and_writes_nothing(config):
    before = _count(CalculationEntrypoint)
    spec = service.Submission(project="admin/p", extend=True, request_ox=True)
    out = service.submit(ADMIN, spec, dry_run=True)
    assert ([q["smiles"] for q in out["queued"]], out["dry_run"]) == (["CCC(C)=O"], True)
    assert _count(CalculationEntrypoint) == before
    assert [q["smiles"] for q in service.submit(ADMIN, spec)["queued"]] == ["CCC(C)=O"]
    assert [s["smiles"] for s in service.submit(ADMIN, spec)["skipped"]] == ["CCC(C)=O"]


def test_a_lone_smiles_is_refused_whole_with_its_validation(config):
    with pytest.raises(Refused) as refused:
        service.submit(ADMIN, service.Submission(smiles="C1CC", project="p"))
    assert refused.value.code == "invalid_smiles" and refused.value.extra["validation"]["valid"] is False
    with pytest.raises(Refused) as refused:
        service.submit(ADMIN, service.Submission(smiles="CCO", project="p", reactions=[{"reactants": [1],
                                                                                      "products": [2]}]))
    assert refused.value.code == "invalid_request"


def test_cancel_previews_and_deletes_only_with_the_confirmation(config, monkeypatch):
    from autodft.api import admin_ops
    from autodft.models import Molecule

    monkeypatch.setattr(admin_ops, "admin_scheduler", lambda settings: None)
    args = ["cancel", "--molecule", "1", "--config", str(config)]
    preview = runner.invoke(app, args)
    assert preview.exit_code == 0, preview.output
    assert "Would delete" in preview.output and "--confirm 'CCC(C)=O'" in preview.output
    assert runner.invoke(app, [*args, "--confirm", "CCO"]).exit_code == 1 and _count(Molecule) == 1
    result = runner.invoke(app, [*args, "--confirm", "CCC(C)=O"])
    assert result.exit_code == 0 and "Deleted" in result.output, result.output
    assert _count(Molecule) == 0


def test_results_file_prints_the_path(config):
    sp = _task(TaskType.singlepoint)
    result = runner.invoke(app, ["results", "--project", "admin/p", "--view", "file", "--task", str(sp.id),
                                 "--file", "out", "--config", str(config)], terminal_width=400)
    assert result.exit_code == 0, result.output
    assert "output.out" in result.output and "bytes" in result.output


def test_results_file_takes_an_export(config):
    import time

    started = service.export(ADMIN, "admin/p", "csv")
    while service.status(ADMIN, operation_id=started["id"])["status"] == "running":
        time.sleep(0.1)
    args = ["results", "--project", "admin/p", "--view", "file", "--operation", str(started["id"]),
            "--config", str(config)]
    result = runner.invoke(app, [*args, "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == service.results(ADMIN, "admin/p", "file", operation_id=started["id"])


def test_results_file_takes_a_reaction(config):
    args = ["results", "--project", "admin/p", "--view", "file", "--reaction", "99", "--file", "mep",
            "--config", str(config)]
    result = runner.invoke(app, [*args, "--json"])
    with pytest.raises(Refused) as refused:
        service.results(ADMIN, "admin/p", "file", reaction_id=99, file="mep")
    assert result.exit_code == 1 and json.loads(result.stdout) == {**refused.value.body(), "status": 404}


@pytest.mark.parametrize("args, message", [
    (["rerun", "--project", "admin/p", "--force"], "--force is for --task"),
    (["export", "--project", "admin/p", "--keep-gbw"], "--keep-gbw is for --format files"),
    (["cancel", "--molecule", "1", "--delete-exports"], "--delete-exports is for --project"),
])
def test_a_flag_without_its_target_is_refused(config, args, message):
    result = runner.invoke(app, [*args, "--config", str(config)], terminal_width=400)
    assert result.exit_code == 2 and message in result.output


def test_submit_names_the_entry_of_one_molecule_and_counts_a_batch(config, tmp_path):
    result = runner.invoke(app, ["submit", "--smiles", "CCO", "--project", "q", "--config", str(config)])
    assert result.exit_code == 0 and "CCO (queue entry #" in result.output, result.output
    batch = tmp_path / "m.csv"
    batch.write_text("\n".join(["C" * n for n in range(2, 9)]) + "\n")
    result = runner.invoke(app, ["submit", "--file", str(batch), "--project", "q", "--config", str(config)],
                           terminal_width=400)
    assert result.exit_code == 0 and "7 molecule(s): CC, CCC" in result.output and ", …" in result.output
    assert "CCCCCCCC," not in result.output


def test_status_operation_prints_the_operation(config):
    with get_session() as session:
        job = ProjectJob(qualified_name="admin/p", kind=ProjectJobKind.export_csv, status=ProjectJobStatus.running)
        session.add(job)
        session.commit()
        job_id = job.id
    args = ["status", "--operation", str(job_id), "--config", str(config)]
    result = runner.invoke(app, [*args, "--json"])
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == json.dumps(service.status(ADMIN, operation_id=job_id))
    result = runner.invoke(app, args)
    assert result.exit_code == 0 and '"export_csv"' in result.output, result.output


@pytest.mark.parametrize("options", [{"wait": True}, {"output": "/tmp/x.csv"}])
def test_an_in_process_export_or_an_output_path_is_admins(config, options):
    from autodft import accounts
    from autodft.api.identity import Identity

    with get_session() as session:
        user, _ = accounts.create_user(session, "bob")
        accounts.get_or_create_project(session, user, "b")
        session.commit()
        bob = Identity(username="bob", is_admin=False, user_id=user.id)
    with pytest.raises(Refused) as refused:
        service.export(bob, "bob/b", "csv", **({"wait": True} | options))
    assert (refused.value.status, refused.value.code) == (403, "forbidden")
