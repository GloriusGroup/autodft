"""Workflow-graph tests on a FakeCluster: real ticks and submit scripts, fixture outputs (refactor Tier 1 item 5)."""

from __future__ import annotations

import csv
import json
import re
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlmodel import col, select

from autodft import service
from autodft.api.identity import local_admin
from autodft.db import get_session
from autodft.engine import entrypoint_processor, state_machine
from autodft.models import CalculationEntrypoint, ComputationJob, ComputationTask, MoleculeState, TaskStatus
from tests.fakes import BUTANONE_XYZ, ORCA7, fake_cluster, run_until_idle

ORDER = [TaskStatus.created, TaskStatus.pending, TaskStatus.successful]
# S0 only, from the embedded geometry, no verticals: optimisation then singlepoint.
LEAN = {"skip_confsearch": True, "request_singlepoint_vertical_excitations": False, "imag_freq_tolerance": -50}


@pytest.fixture()
def run(tmp_path, monkeypatch):
    """``(worker, cluster, settings)`` of a FakeCluster on a fresh database."""
    monkeypatch.setattr(entrypoint_processor, "_generate_initial_xyz", lambda smiles: BUTANONE_XYZ)
    with fake_cluster(tmp_path) as triple:
        yield triple


def _submit(**options) -> None:
    out = service.submit(local_admin(), service.Submission(smiles_list=["CCC(C)=O"], project="p", **options))
    assert out["rejected"] == []


def _tasks() -> list[dict]:
    """Every task with its state, parent task type and jobs (oldest first)."""
    with get_session() as session:
        tasks = session.exec(select(ComputationTask).order_by(col(ComputationTask.id))).all()
        types = {t.id: t.task_type.value for t in tasks}
        out = []
        for t in tasks:
            state = session.get(MoleculeState, t.state_id)
            jobs = session.exec(select(ComputationJob).where(ComputationJob.task_id == t.id)
                                .order_by(col(ComputationJob.attempt))).all()
            out.append({"id": t.id, "state": state.description, "charge": state.charge,
                        "multiplicity": state.multiplicity, "type": t.task_type.value, "status": t.status,
                        "parent": types.get(t.depends_on_task_id), "jobs": jobs})
        return out


def _task(state: str, task_type: str) -> dict:
    [task] = [t for t in _tasks() if (t["state"], t["type"]) == (state, task_type)]
    return task


def _input(job: ComputationJob) -> str:
    return (Path(job.job_path) / "input.inp").read_text()


# -- the whole graph ----------------------------------------------------------------

# (state, task type) -> (parent task type, charge and multiplicity it runs at)
FULL_GRAPH = {
    ("S0", "confsearch"): (None, "0 1"), ("S0", "optimization"): ("confsearch", "0 1"),
    ("S0", "singlepoint"): ("optimization", "0 1"), ("S0", "singlepoint_vert_ox"): ("optimization", "1 2"),
    ("S0", "singlepoint_vert_red"): ("optimization", "-1 2"),
    ("S0", "singlepoint_vert_spin_change"): ("optimization", "0 3"),
    ("S0", "singlepoint_uvvis"): ("optimization", "0 1"),
    ("T1", "confsearch"): (None, "0 3"), ("T1", "optimization"): ("confsearch", "0 3"),
    ("T1", "singlepoint"): ("optimization", "0 3"), ("T1", "singlepoint_vert_spin_change"): ("optimization", "0 1"),
    ("ox", "confsearch"): (None, "1 2"), ("ox", "optimization"): ("confsearch", "1 2"),
    ("ox", "singlepoint"): ("optimization", "1 2"), ("ox", "singlepoint_vert_red"): ("optimization", "0 1"),
    ("red", "confsearch"): (None, "-1 2"), ("red", "optimization"): ("confsearch", "-1 2"),
    ("red", "singlepoint"): ("optimization", "-1 2"), ("red", "singlepoint_vert_ox"): ("optimization", "0 1"),
}


def test_s0_t1_ox_red_with_verticals_and_uvvis_run_to_completion(run):
    worker, cluster, _ = run
    _submit(request_t1=True, request_ox=True, request_red=True, request_spec_uvvis=True, imag_freq_tolerance=-50)
    history: dict[int, list] = {}
    for _ in range(10):
        worker.tick()
        for t in _tasks():
            seen = history.setdefault(t["id"], [])
            if not seen or seen[-1] != t["status"]:
                seen.append(t["status"])
    tasks = _tasks()

    assert {(t["state"], t["type"]): t["parent"] for t in tasks} == {k: v[0] for k, v in FULL_GRAPH.items()}
    assert len(tasks) == len(FULL_GRAPH)
    assert {t["state"]: (t["charge"], t["multiplicity"]) for t in tasks} == {
        "S0": (0, 1), "T1": (0, 3), "ox": (1, 2), "red": (-1, 2)}
    for t in tasks:
        # Statuses only move forward, and every task ends successful on its first attempt.
        assert [ORDER.index(s) for s in history[t["id"]]] == sorted(ORDER.index(s) for s in history[t["id"]])
        assert history[t["id"]][-1] == TaskStatus.successful
        [job] = t["jobs"]
        assert (job.attempt, job.success, job.slurm_status, job.fail_reason) == (1, True, "COMPLETED", None)
        assert f"*xyzfile {FULL_GRAPH[t['state'], t['type']][1]} input.xyz" in _input(job)
    # One submission per task, a geometry for every optimisation, and nothing more to do.
    assert len(cluster.submitted) == len(FULL_GRAPH)
    with get_session() as session:
        [entry] = session.exec(select(CalculationEntrypoint)).all()
        assert entry.time_started is not None and entry.processing_error is None
        opts = session.exec(select(ComputationTask).where(ComputationTask.task_type == "optimization")).all()
        assert all(opt.output_geometry_id is not None for opt in opts)
    assert run_until_idle(worker) == 1
    assert len(cluster.submitted) == len(FULL_GRAPH)


# -- retries ------------------------------------------------------------------------


def _scf_recovery(run) -> list[ComputationJob]:
    """A singlepoint whose SCF fails once: the jobs of its task."""
    worker, cluster, _ = run
    cluster.play("singlepoint", "scf_not_converged")
    _submit(**LEAN)
    run_until_idle(worker)
    task = _task("S0", "singlepoint")
    assert task["status"] == TaskStatus.successful
    return task["jobs"]


def test_an_scf_failure_is_retried_with_scf_recovery(run):
    first, second = _scf_recovery(run)
    assert first.success is False and "SCF Convergence" in first.fail_reason
    assert second.success is True and second.attempt == 2
    assert "# autodft: SCF recovery" in _input(second)
    assert "# autodft: SCF recovery" not in _input(first)


def test_an_scf_recovery_is_recorded_on_the_retry(run):
    first, second = _scf_recovery(run)
    assert not first.retry_actions
    # The failure was also an abnormal termination, so more cores and time come with it.
    assert [a["strategy"] for a in json.loads(second.retry_actions)] == [
        "IncreaseResources", "RecoverSinglepointSCF"]


def _imaginary_mode(run) -> dict:
    """An optimisation that keeps its imaginary mode (tolerance 0): its task after three attempts."""
    worker, _, _ = run
    _submit(**{**LEAN, "imag_freq_tolerance": 0.0})
    run_until_idle(worker)
    return _task("S0", "optimization")


GEOM_TIGHT = re.compile(r"%geom\s+Convergence\s+tight\s+end", re.IGNORECASE)


def test_an_imaginary_mode_tightens_and_perturbs_on_every_retry(run):
    task = _imaginary_mode(run)
    assert task["status"] == TaskStatus.failed
    first, second, third = task["jobs"]
    assert {job.fail_reason for job in task["jobs"]} == {"['Imaginary Frequencies']"}
    assert not GEOM_TIGHT.search(_input(first)) and GEOM_TIGHT.search(_input(second)) and GEOM_TIGHT.search(_input(third))
    # Each retry embeds the failed attempt's geometry displaced along its mode.
    assert "*xyzfile 0 1 input.xyz" in _input(first)
    assert all("*xyzfile" not in _input(j) and "*xyz 0 1\n" in _input(j) for j in (second, third))
    assert [t["type"] for t in _tasks()] == ["optimization"]


def test_tightening_and_the_perturbation_are_recorded(run):
    first, second, third = _imaginary_mode(run)["jobs"]
    for job in (second, third):
        assert [a["strategy"] for a in json.loads(job.retry_actions)] == ["TightenConvergence", "PerturbImaginaryMode"]


def _opt_case(tmp_path: Path, name: str, imaginary: bool, converged: bool) -> Path:
    """The opt_freq fixture with its one soft mode imaginary or not, and converged or not."""
    case = tmp_path / name
    shutil.copytree(ORCA7 / "opt_freq", case)
    text = (case / "output.out").read_text()
    if not imaginary:
        text = text.replace("6:     -31.60 cm**-1  ***imaginary mode***", "6:      31.60 cm**-1")
    if not converged:
        text = text.replace("*** OPTIMIZATION RUN DONE ***", "")
    (case / "output.out").write_text(text)
    return case


def test_task_176_imaginary_then_unconverged_still_gets_the_displacement(run, tmp_path):
    """Attempt 1 imaginary, 2 not converged: the displacement came only from attempt 3 on, the last one."""
    worker, cluster, _ = run
    cluster.play("optimization", _opt_case(tmp_path, "imag", True, True), _opt_case(tmp_path, "slow", False, False),
                 _opt_case(tmp_path, "done", False, True))
    _submit(**{**LEAN, "imag_freq_tolerance": 0.0})
    run_until_idle(worker)
    task = _task("S0", "optimization")
    first, second, third = task["jobs"]
    assert [j.fail_reason for j in task["jobs"]] == [
        "['Imaginary Frequencies']", "['Optimization Convergence']", None]
    assert task["status"] == TaskStatus.successful
    # Attempt 2: tightened and displaced; attempt 3: MaxIter on top, from attempt 2's last (displaced) geometry.
    assert GEOM_TIGHT.search(_input(second)) and "*xyz 0 1\n" in _input(second)
    assert [a["strategy"] for a in json.loads(second.retry_actions)] == ["TightenConvergence", "PerturbImaginaryMode"]
    assert [a["strategy"] for a in json.loads(third.retry_actions)] == ["TightenConvergence", "IncreaseMaxIter"]
    assert "*xyzfile 0 1 input.xyz" in _input(third) and re.search(r"MaxIter\s+1000", _input(third))


def test_an_imaginary_mode_on_attempt_1_is_displaced_on_attempt_2(run, tmp_path):
    worker, cluster, _ = run
    cluster.play("optimization", _opt_case(tmp_path, "imag", True, True), _opt_case(tmp_path, "done", False, True))
    _submit(**{**LEAN, "imag_freq_tolerance": 0.0})
    run_until_idle(worker)
    task = _task("S0", "optimization")
    first, second = task["jobs"]
    assert task["status"] == TaskStatus.successful and second.success
    assert GEOM_TIGHT.search(_input(second)) and "*xyz 0 1\n" in _input(second)


def _job_files(root: Path) -> dict[str, str]:
    """Every job's input.inp, input.xyz and submit.cmd under *root*, with *root* masked."""
    return {str(path.relative_to(root)): path.read_text().replace(str(root), "<root>")
            for name in ("input.inp", "input.xyz", "submit.cmd") for path in sorted(root.rglob(f"job_*/{name}"))}


@pytest.mark.parametrize("scenario", ["scf", "imaginary"])
def test_recording_leaves_the_retried_files_unchanged(tmp_path, monkeypatch, scenario):
    from autodft.qm.orca import retry

    monkeypatch.setattr(entrypoint_processor, "_generate_initial_xyz", lambda smiles: BUTANONE_XYZ)
    files = []
    for record in (True, False):
        if not record:
            plain = retry.apply_retry_strategies
            monkeypatch.setattr(retry, "apply_retry_strategies",
                                lambda *args, actions=None, **kwargs: plain(*args, **kwargs))
        root = tmp_path / str(record)
        with fake_cluster(root) as triple:
            jobs = _scf_recovery(triple) if scenario == "scf" else _imaginary_mode(triple)["jobs"]
            assert bool(json.loads(jobs[-1].retry_actions)) is record
            files.append(_job_files(root))
    assert files[0] == files[1] and any("job_" in name for name in files[0])


def test_the_retries_reach_the_exports_results_and_methods(run, tmp_path):
    from autodft import service
    from autodft.analysis.methods import project_methods
    from autodft.api.identity import local_admin
    from autodft.extraction.extractor import PipelineExtractor

    first, second = _scf_recovery(run)
    _, _, settings = run
    PipelineExtractor("admin/p").export_tree(tmp_path / "export")
    [summary] = (tmp_path / "export").rglob("p.csv")
    [row] = list(csv.DictReader(summary.open()))
    assert row["retry_actions"] == "singlepoint: IncreaseResources, RecoverSinglepointSCF"
    [manifest] = [json.loads(p.read_text()) for p in (tmp_path / "export").rglob("molecule.json")]
    tasks = manifest["states"][0]["conformers"][0]["tasks"]
    assert tasks["optimization"]["retry_actions"] == []
    assert tasks["singlepoint"]["retry_actions"] == json.loads(second.retry_actions)
    results = service.results(local_admin(), "admin/p", "conformers")["results"]
    assert [r["retry_actions"] for r in results if r["job_id"] == second.id] == [json.loads(second.retry_actions)]
    with get_session() as session:
        inputs = project_methods(session, settings, "admin/p")["groups"][0]["inputs"]
    assert {i["task_type"]: i["retry_strategies"] for i in inputs} == {
        "optimization": {}, "singlepoint": {"IncreaseResources": 1, "RecoverSinglepointSCF": 1}}


def test_an_unchanged_rerun_stops_the_task(run):
    """The resources retry reaches its cap at attempt 2, so 3 reruns it unchanged and 4 is never sent."""
    worker, cluster, settings = run
    settings.pipeline.max_attempts = 4
    cluster.play("singlepoint", *["libxc_needed"] * 4)
    _submit(**LEAN)
    run_until_idle(worker)
    task = _task("S0", "singlepoint")
    assert task["status"] == TaskStatus.failed
    first, second, third, fourth = task["jobs"]
    assert _input(first) != _input(second) == _input(third)
    assert fourth.job_path is None and fourth.slurm_jobid is None
    assert fourth.fail_reason == "['Termination'] again after an unchanged rerun"
    assert [s[1] for s in cluster.submitted] == ["optimization"] + ["singlepoint"] * 3


# -- reruns and submissions ---------------------------------------------------------


def test_a_forced_rerun_deletes_the_dependents_and_rebuilds_them(run):
    worker, cluster, settings = run
    _submit(**{**LEAN, "request_singlepoint_vertical_excitations": True})
    run_until_idle(worker)
    before = _tasks()
    opt = _task("S0", "optimization")
    assert {t["type"] for t in before if t["parent"] == "optimization"} == {
        "singlepoint", "singlepoint_vert_ox", "singlepoint_vert_red", "singlepoint_vert_spin_change"}

    out = service.rerun(local_admin(), task_id=opt["id"], force=True)
    assert out["reset"] == [opt["id"]] and out["deleted"]["tasks"] == len(before) - 1
    [reset] = _tasks()
    assert (reset["id"], reset["status"], reset["jobs"]) == (opt["id"], TaskStatus.created, [])

    run_until_idle(worker)
    after = _tasks()
    assert {(t["type"], t["parent"]) for t in after} == {(t["type"], t["parent"]) for t in before}
    assert all(t["status"] == TaskStatus.successful and len(t["jobs"]) == 1 for t in after)
    # SQLite hands the deleted ids out again; the SLURM ids say every job ran anew.
    assert sorted(t["jobs"][0].slurm_jobid for t in after) == list(range(len(before) + 1, 2 * len(before) + 1))


def test_a_dry_run_submission_writes_nothing(run, tmp_path):
    from autodft.api.identity import Identity
    from autodft.models import Project

    def rows():
        with get_session() as session:
            return [len(session.exec(select(model)).all())
                    for model in (CalculationEntrypoint, ComputationTask, ComputationJob, Project)]

    before = rows()
    result = service.submit(Identity(username="admin", is_admin=True, user_id=None),
                            service.Submission(smiles_list=["CCC(C)=O", "C1CC"], project="fresh"), dry_run=True)
    assert result["dry_run"] is True and [r["smiles"] for r in result["rejected"]] == ["C1CC"]
    assert rows() == before
    assert sorted(p.name for p in Path(tmp_path, "comp_data").iterdir()) == []


# -- an output.out the controller sees incomplete -----------------------------------


def _cut_short(tmp_path: Path) -> Path:
    """The singlepoint fixture with output.out cut to a third, as a stale NFS view shows it."""
    case = tmp_path / "cut_short"
    shutil.copytree(ORCA7 / "sp_reactivity", case)
    text = (case / "output.out").read_text()
    (case / "output.out").write_text(text[: len(text) // 3])
    return case


@pytest.mark.parametrize("arrives", [True, False])
def test_a_cut_short_output_waits_through_ticks(run, tmp_path, arrives):
    """Within the grace the job stays unjudged and nothing is resubmitted; past it, it fails and retries."""
    worker, cluster, _ = run
    state_machine.OUTPUT_GRACE_SECONDS = 120  # fake_cluster restores it on exit
    cluster.play("singlepoint", _cut_short(tmp_path))
    _submit(**LEAN)
    for _ in range(8):
        worker.tick()
    task = _task("S0", "singlepoint")
    [job] = task["jobs"]
    assert (task["status"], job.success) == (TaskStatus.pending, None)
    assert [s[1] for s in cluster.submitted].count("singlepoint") == 1
    if arrives:
        shutil.copy(ORCA7 / "sp_reactivity" / "output.out", Path(job.job_path) / "output.out")
    else:
        with get_session() as session:
            stored = session.get(ComputationJob, job.id)
            stored.time_end = datetime.now(timezone.utc) - timedelta(seconds=200)
            session.add(stored)
            session.commit()
    run_until_idle(worker)
    task = _task("S0", "singlepoint")
    assert task["status"] == TaskStatus.successful
    assert [(j.attempt, j.success, j.fail_reason) for j in task["jobs"]] == (
        [(1, True, None)] if arrives else [(1, False, "['Termination']"), (2, True, None)])


# -- ORCA input errors and unfinished molecules ---------------------------------------


def test_an_orca_input_error_fails_at_once_and_names_the_error(run):
    from autodft.api.identity import local_admin

    worker, cluster, settings = run
    cluster.play("singlepoint", Path(__file__).parent / "fixtures" / "input_error")
    _submit(**LEAN)
    run_until_idle(worker)
    task = _task("S0", "singlepoint")
    assert task["status"] == TaskStatus.failed and len(task["jobs"]) == 1
    assert [s[1] for s in cluster.submitted] == ["optimization", "singlepoint"]
    error = "INPUT ERROR / UNRECOGNIZED OR DUPLICATED KEYWORD(S) IN SIMPLE INPUT LINE / E2EBOGUSKEYWORD"
    [molecule] = service.search(local_admin(), "molecules")["items"]
    [job] = [j for t in service.status(local_admin(), molecule_id=molecule["id"])["tasks"] if t["id"] == task["id"]
             for j in t["jobs"]]
    assert job["orca_error"] == error
    [found] = service.search(local_admin(), "jobs", task_id=task["id"])["items"]
    assert found["orca_error"] == error
    out = service.results(local_admin(), "admin/p", "file", task_id=task["id"], file="out")
    assert out["path"] == str(Path(task["jobs"][0].job_path) / "output.out")


def test_cancel_unfinished_previews_and_deletes_every_unfinished_molecule_with_one_confirm(run):
    from autodft.api.identity import local_admin
    from autodft.refusals import Refused

    worker, cluster, settings = run
    _submit(**LEAN)
    run_until_idle(worker)
    out = service.submit(local_admin(), service.Submission(smiles_list=["CCO", "CCN"], project="p", **LEAN))
    assert len(out["queued"]) == 2
    worker.tick()
    preview = service.cancel(local_admin(), project="admin/p", unfinished=True)
    assert sorted(m["smiles"] for m in preview["molecules"]) == ["CCN", "CCO"]
    assert preview["confirm"] == "unfinished in admin/p"
    with pytest.raises(Refused, match="send confirm 'unfinished in admin/p'"):
        service.cancel(local_admin(), project="admin/p", unfinished=True, dry_run=False)
    done = service.cancel(local_admin(), project="admin/p", unfinished=True, dry_run=False,
                          confirm="unfinished in admin/p")
    assert sorted(m["smiles"] for m in done["molecules"]) == ["CCN", "CCO"]
    assert all(m["deleted"] and "jobs_cancelled" in m for m in done["molecules"])
    assert done["jobs_cancelled"] == sum(m["jobs_cancelled"] for m in done["molecules"])
    assert "bytes_freed" in done
    assert [m["smiles"] for m in service.search(local_admin(), "molecules", project="admin/p")["items"]] == [
        "CCC(C)=O"]
