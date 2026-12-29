"""Tests for the destructive admin operations.

These functions delete data that cannot be recovered, and until now nothing
executed them. Each test here pins one property that a wipe must have:

* rows and files both go, and only for the requested project
* rows are committed **before** the filesystem is touched, so a failure
  during rmtree leaves recoverable orphans rather than an emptied disk with
  every row still pointing at it
* two destructive operations never run at once
* jobs SLURM still has are cancelled before their directories vanish
"""

from __future__ import annotations

import threading

import pytest
from sqlmodel import Session, select

from autodft.api import admin_ops
from autodft.models import (
    ComputationHeader,
    ComputationJob,
    ComputationTask,
    Molecule,
    MoleculeState,
    SlurmStatus,
    TaskStatus,
    TaskType,
)
from autodft.refusals import Refused
from tests.conftest import init_test_db


class _StubScheduler:
    """Records what it was asked to cancel."""

    def __init__(self):
        self.cancelled: list[str] = []

    def cancel(self, job_id):
        self.cancelled.append(str(job_id))
        return True

    def cancel_many(self, job_ids, timeout=None):
        self.cancelled.extend(str(j) for j in job_ids)
        return len(job_ids)


@pytest.fixture()
def project(session: Session, tmp_path):
    """A two-molecule project with files on disk, plus a bystander project."""
    header = ComputationHeader(header_text="!B3LYP\n", description="t", validated=True)
    session.add(header)
    session.commit()
    session.refresh(header)

    comp_root = tmp_path / "comp_data"
    export_root = tmp_path / "export_data"
    (export_root / "victim").mkdir(parents=True)
    (export_root / "victim" / "results.csv").write_text("a,b\n1,2\n")

    made = {}
    for project_name, smiles in (("victim", "CCO"), ("victim", "CCC"), ("bystander", "CCN")):
        mol = Molecule(smiles=smiles, project_name=project_name)
        session.add(mol)
        session.commit()
        session.refresh(mol)

        state = MoleculeState(
            molecule_id=mol.id, description="S0", multiplicity=1, charge=0,
            optimization_header_id=header.id,
        )
        session.add(state)
        session.commit()
        session.refresh(state)

        task = ComputationTask(
            state_id=state.id, task_type=TaskType.optimization,
            status=TaskStatus.pending, header_id=header.id,
        )
        session.add(task)
        session.commit()
        session.refresh(task)

        job_dir = comp_root / f"mol_{mol.id}" / "tasks" / f"{task.id}_optimization"
        job_dir.mkdir(parents=True)
        (job_dir / "output.out").write_text("x" * 1000)

        session.add(ComputationJob(
            task_id=task.id, attempt=1, job_path=str(job_dir),
            slurm_jobid=5000 + mol.id, slurm_status=SlurmStatus.RUNNING,
        ))
        session.commit()
        made.setdefault(project_name, []).append(mol.id)

    return {
        "comp_root": comp_root, "export_root": export_root,
        "victim": made["victim"], "bystander": made["bystander"],
    }


class TestRemoveTree:
    def test_reports_what_it_freed(self, tmp_path):
        target = tmp_path / "mol_1"
        (target / "tasks" / "1_opt").mkdir(parents=True)
        (target / "tasks" / "1_opt" / "output.out").write_text("x" * 500)
        (target / "geometries").mkdir()

        removed, freed = admin_ops._remove_tree(target)

        assert removed is True
        assert freed == 500
        assert not target.exists()

    def test_a_missing_tree_is_not_an_error(self, tmp_path):
        assert admin_ops._remove_tree(tmp_path / "nope") == (False, 0)

    def test_a_symlinked_dir_loses_only_the_link(self, tmp_path):
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "keep.txt").write_text("keep")
        target = tmp_path / "mol_1"
        target.mkdir()
        (target / "linked").symlink_to(outside, target_is_directory=True)

        assert admin_ops._remove_tree(target)[0] is True
        assert not target.exists()
        assert (outside / "keep.txt").read_text() == "keep"


class TestExclusive:
    def test_a_second_operation_is_refused_not_queued(self):
        """Two concurrent wipes raced through the same directories and piled
        two long write transactions onto SQLite's single writer."""
        with admin_ops.exclusive("wipe of project 'a'"):
            assert admin_ops.current_operation() == "wipe of project 'a'"
            with pytest.raises(admin_ops.WipeInProgress) as exc:
                with admin_ops.exclusive("wipe of project 'b'"):
                    pytest.fail("the second operation should not have started")
            assert "still running" in str(exc.value)

    def test_the_lock_is_released_after_a_failure(self):
        with pytest.raises(RuntimeError):
            with admin_ops.exclusive("failing wipe"):
                raise RuntimeError("boom")
        assert admin_ops.current_operation() is None
        with admin_ops.exclusive("next wipe"):
            pass


class TestWipeProject:
    def test_removes_rows_and_files_for_that_project_only(self, session, project):
        result = admin_ops.wipe_project(
            session, "victim", project["comp_root"], project["export_root"],
            delete_exports=True, background=False,
        )

        assert result["rows"]["molecules"] == 2
        assert result["comp_data_dirs_removed"] == 2
        assert result["export_removed"] is True
        assert result["bytes_freed"] > 0

        remaining = session.exec(select(Molecule)).all()
        assert [m.project_name for m in remaining] == ["bystander"]
        assert session.exec(select(ComputationJob)).all() != []  # bystander's survives

        for mid in project["victim"]:
            assert not (project["comp_root"] / f"mol_{mid}").exists()
        for mid in project["bystander"]:
            assert (project["comp_root"] / f"mol_{mid}").exists()

    def test_cancels_jobs_slurm_still_has(self, session, project):
        """Otherwise they keep writing into a directory that no longer exists."""
        scheduler = _StubScheduler()
        result = admin_ops.wipe_project(
            session, "victim", project["comp_root"], project["export_root"],
            scheduler=scheduler, background=False,
        )
        assert result["jobs_cancelled"] == 2
        assert sorted(scheduler.cancelled) == sorted(
            str(5000 + mid) for mid in project["victim"]
        )

    def test_rows_are_gone_even_if_the_files_cannot_be_removed(
        self, session, project, monkeypatch,
    ):
        """The old order deleted files first: a failure partway through left
        an emptied filesystem with every row intact, after which the pipeline
        marked every job 'Job path missing' en masse."""
        def _boom(path):
            raise OSError("network mount went away")

        monkeypatch.setattr(admin_ops, "_remove_tree", _boom)
        result = admin_ops.wipe_project(
            session, "victim", project["comp_root"], project["export_root"],
            delete_exports=True, background=False,
        )

        assert result["rows"]["molecules"] == 2
        assert len(result["orphaned_dirs"]) == 3  # two mol dirs + the export dir
        assert [m.project_name for m in session.exec(select(Molecule)).all()] == ["bystander"]

    def test_protected_projects_are_refused(self, session, project):
        with pytest.raises(ValueError, match="protected"):
            admin_ops.wipe_project(
                session, "default", project["comp_root"], project["export_root"],
            )

    def test_an_unknown_project_is_refused(self, session, project):
        with pytest.raises(ValueError, match="no molecules"):
            admin_ops.wipe_project(
                session, "nosuch", project["comp_root"], project["export_root"],
            )

    def test_exports_can_be_kept(self, session, project):
        admin_ops.wipe_project(
            session, "victim", project["comp_root"], project["export_root"],
            delete_exports=False, background=False,
        )
        assert (project["export_root"] / "victim" / "results.csv").exists()


class TestWipeMolecule:
    def test_leaves_the_rest_of_the_project_alone(self, session, project):
        target, sibling = project["victim"]
        result = admin_ops.wipe_molecule(session, target, project["comp_root"])

        assert result["wiped"] is True
        assert session.get(Molecule, target) is None
        assert session.get(Molecule, sibling) is not None
        assert not (project["comp_root"] / f"mol_{target}").exists()
        assert (project["comp_root"] / f"mol_{sibling}").exists()

    def test_cancels_its_own_job(self, session, project):
        target = project["victim"][0]
        scheduler = _StubScheduler()
        result = admin_ops.wipe_molecule(
            session, target, project["comp_root"], scheduler=scheduler,
        )
        assert result["jobs_cancelled"] == 1
        assert scheduler.cancelled == [str(5000 + target)]

    def test_an_unknown_molecule_is_refused(self, session, project):
        with pytest.raises(ValueError, match="does not exist"):
            admin_ops.wipe_molecule(session, 9999, project["comp_root"])

    def test_the_folder_name_is_free_before_its_files_go(self, session, project, monkeypatch):
        # SQLite gives the next molecule the wiped id back; it must not write into the tree being deleted.
        target = project["victim"][0]
        folder, seen, real = project["comp_root"] / f"mol_{target}", [], admin_ops._remove_tree
        monkeypatch.setattr(admin_ops, "_remove_tree", lambda path: seen.append(folder.exists()) or real(path))
        result = admin_ops.wipe_molecule(session, target, project["comp_root"])
        assert seen == [False] and result["comp_data_removed"] and not folder.exists()
        assert not (project["comp_root"] / admin_ops._TRASH_DIRNAME).exists()

    def test_the_folder_name_is_free_before_the_jobs_are_cancelled(self, session, project, monkeypatch):
        # scancel can take seconds after the rows are committed; the id may be handed out meanwhile.
        target = project["victim"][0]
        folder, seen, real = project["comp_root"] / f"mol_{target}", [], admin_ops._cancel_scheduled_jobs
        monkeypatch.setattr(admin_ops, "_cancel_scheduled_jobs",
                            lambda *a, **k: seen.append(folder.exists()) or real(*a, **k))
        admin_ops.wipe_molecule(session, target, project["comp_root"], scheduler=_StubScheduler())
        assert seen == [False]

    def test_a_failed_commit_puts_the_folder_back(self, session, project, monkeypatch):
        target = project["victim"][0]
        folder = project["comp_root"] / f"mol_{target}"

        def fail():
            raise RuntimeError("commit failed")

        monkeypatch.setattr(session, "commit", fail)
        with pytest.raises(RuntimeError):
            admin_ops.wipe_molecule(session, target, project["comp_root"])
        assert folder.is_dir()


def _wipe(op, session, project, scheduler=None):
    roots = project["comp_root"], project["export_root"]
    if op == "project":
        return admin_ops.wipe_project(session, "victim", *roots, scheduler=scheduler, background=False)
    if op == "molecule":
        return admin_ops.wipe_molecule(session, project["victim"][0], roots[0], scheduler=scheduler)
    return admin_ops.reset_database(session, *roots, data_path=roots[0].parent, scheduler=scheduler, background=False)


class TestMidSbatch:
    """A job SLURM may have but no job id to scancel: the wipe waits, or SLURM runs an orphan."""

    @pytest.mark.parametrize("op", ["project", "molecule", "reset"])
    @pytest.mark.parametrize("fields", [
        {"slurm_status": SlurmStatus.SUBMITTING},
        {"slurm_status": None, "fail_reason": "sbatch failed (retrying): Socket timed out"},
    ])
    def test_refused_and_nothing_deleted(self, session, project, op, fields):
        job = session.exec(select(ComputationJob)).first()
        job.slurm_jobid = None
        for key, value in fields.items():
            setattr(job, key, value)
        session.add(job)
        session.commit()
        scheduler = _StubScheduler()

        with pytest.raises(ValueError, match="no SLURM job id"):
            _wipe(op, session, project, scheduler)
        session.rollback()
        assert len(session.exec(select(Molecule)).all()) == 3
        assert scheduler.cancelled == []
        assert all((project["comp_root"] / f"mol_{m}").exists() for m in project["victim"])


class TestWriteLock:
    """The check and the delete run under one write lock, so no sbatch claim lands between them."""

    @pytest.fixture()
    def engine(self, tmp_path):
        from sqlmodel import SQLModel, create_engine

        eng = create_engine(f"sqlite:///{tmp_path / 'lock.db'}", connect_args={"check_same_thread": False})
        SQLModel.metadata.create_all(eng)
        yield eng
        eng.dispose()

    @staticmethod
    def _write(tmp_path) -> str:
        """What a claim from another connection meets: 'written' or SQLite's error."""
        import sqlite3

        other = sqlite3.connect(tmp_path / "lock.db", timeout=0)
        try:
            other.execute("UPDATE computation_jobs SET slurm_status = 'SUBMITTING'")
            return "written"
        except sqlite3.OperationalError as exc:
            return str(exc)
        finally:
            other.close()

    @pytest.mark.parametrize("op", ["project", "molecule", "reset"])
    def test_a_claim_waits_between_the_check_and_the_delete(self, session, project, tmp_path, op,
                                                            monkeypatch):
        seen, real = [], admin_ops._live_slurm_ids

        def probe(*args):
            seen.append(self._write(tmp_path))
            return real(*args)

        monkeypatch.setattr(admin_ops, "_live_slurm_ids", probe)
        _wipe(op, session, project, _StubScheduler())
        assert seen == ["database is locked"]

    @pytest.mark.parametrize("op", ["project", "molecule", "reset"])
    def test_scancel_runs_after_the_commit_and_before_the_files_go(self, session, project, tmp_path, op):
        seen = []
        test = self

        name = f"mol_{project['victim'][0]}"

        class _Probe(_StubScheduler):
            def cancel_many(self, job_ids, timeout=None):
                # Still on disk, in place or staged (renamed, so running jobs keep their files).
                present = (project["comp_root"] / name).exists() or any(
                    (project["comp_root"] / admin_ops._TRASH_DIRNAME).glob(f"*/{name}"))
                seen.append((test._write(tmp_path), timeout, present))
                return super().cancel_many(job_ids, timeout)

        _wipe(op, session, project, _Probe())
        assert seen == [("written", admin_ops.SCANCEL_TIMEOUT_S, True)]
        assert not (project["comp_root"] / f"mol_{project['victim'][0]}").exists()

    @pytest.mark.parametrize("op", ["project", "molecule", "reset"])
    def test_a_hung_scancel_is_given_up_and_said(self, session, project, op):
        import subprocess

        class _Hung(_StubScheduler):
            def cancel_many(self, job_ids, timeout=None):
                raise subprocess.TimeoutExpired(["scancel", *job_ids], timeout)

        result = _wipe(op, session, project, _Hung())
        assert result["jobs_cancelled"] == 0
        assert result["scancel_warning"].startswith("scancel gave no answer within 60 s; SLURM may still run")
        assert not (project["comp_root"] / f"mol_{project['victim'][0]}").exists()


def test_slurm_scancel_is_bounded_by_its_timeout(monkeypatch):
    import subprocess

    from autodft.engine import scheduler

    def run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(scheduler.subprocess, "run", run)
    with pytest.raises(subprocess.TimeoutExpired):
        scheduler.SlurmScheduler().cancel_many(["1", "2"], timeout=60.0)


class TestMeasuringFiles:
    """Sizing the data directory must never be able to hang the dashboard.

    It used to run inside the reset preview, which the admin page fetched
    on every render: five minutes of stat calls over the network mount,
    holding a pooled database connection, uncancellable, and started afresh
    on every reload until the pool was empty and the whole site stalled.
    """

    def test_the_reset_preview_reads_no_files(self, session, project, monkeypatch):
        def _explode(*args, **kwargs):
            raise AssertionError("preview_database_reset walked the filesystem")

        monkeypatch.setattr(admin_ops, "_scan", _explode)
        preview = admin_ops.preview_database_reset(session)

        assert preview["rows"]["molecules"] == 3
        assert "files" not in preview

    def test_a_preview_stops_at_its_time_budget(self, session, project, monkeypatch):
        # Zero budget: the deadline has already passed when the walk starts.
        monkeypatch.setattr(admin_ops, "PREVIEW_MEASURE_SECONDS", 0.0)
        preview = admin_ops.preview_project_wipe(
            session, "victim", project["comp_root"], project["export_root"],
        )

        assert preview["files"]["measured_completely"] is False
        # Still counts the rows it is about to delete -- only the walk is cut.
        assert preview["files"]["comp_data_dirs"] == 2

    def test_a_preview_that_finishes_says_so(self, session, project):
        preview = admin_ops.preview_project_wipe(
            session, "victim", project["comp_root"], project["export_root"],
        )
        assert preview["files"]["measured_completely"] is True
        assert preview["files"]["comp_data_bytes"] > 0

    def test_scan_totals_a_tree(self, tmp_path):
        (tmp_path / "a" / "b").mkdir(parents=True)
        (tmp_path / "a" / "one").write_bytes(b"x" * 10)
        (tmp_path / "a" / "b" / "two").write_bytes(b"y" * 5)

        assert admin_ops._scan(tmp_path, None) == (15, 2, True)
        assert admin_ops._scan(tmp_path / "missing", None) == (0, 0, True)
        # A file, not a directory: its own size, not zero.
        assert admin_ops._scan(tmp_path / "a" / "one", None) == (10, 1, True)


class TestDiskUsage:
    """The on-demand replacement: off the request, off the database."""

    @pytest.fixture(autouse=True)
    def _clear(self):
        admin_ops._reset_disk_usage()
        yield
        admin_ops._reset_disk_usage()

    def test_nobody_has_asked_yet(self):
        assert admin_ops.disk_usage_status() is None

    def test_it_measures_both_roots(self, project):
        admin_ops.start_disk_usage(project["comp_root"], project["export_root"])
        admin_ops._disk_usage.join(timeout=10)

        usage = admin_ops.disk_usage_status()
        assert usage["state"] == "ready"
        assert usage["comp_data_bytes"] > 0
        assert usage["export_bytes"] > 0
        assert usage["total_bytes"] == usage["comp_data_bytes"] + usage["export_bytes"]
        assert usage["files"] > 0
        assert usage["dirs_done"] == usage["dirs_total"]
        assert usage["measured_at"] is not None

    def test_a_second_request_joins_the_walk_it_finds(self, project, monkeypatch):
        started = threading.Event()
        release = threading.Event()
        real_scan = admin_ops._scan

        def _slow(path, deadline):
            started.set()
            release.wait(timeout=10)
            return real_scan(path, deadline)

        monkeypatch.setattr(admin_ops, "_scan", _slow)
        admin_ops.start_disk_usage(project["comp_root"], project["export_root"])
        assert started.wait(timeout=10)
        first = admin_ops._disk_usage

        second = admin_ops.start_disk_usage(
            project["comp_root"], project["export_root"],
        )
        assert second["state"] == "running"
        # The same walk, not a competing stat storm on the same mount.
        assert admin_ops._disk_usage is first

        release.set()
        first.join(timeout=10)

    def test_a_wipe_invalidates_the_cached_total(self, session, project):
        admin_ops.start_disk_usage(project["comp_root"], project["export_root"])
        admin_ops._disk_usage.join(timeout=10)
        assert admin_ops.disk_usage_status()["state"] == "ready"

        admin_ops.wipe_project(
            session, "victim", project["comp_root"], project["export_root"],
            background=False,
        )
        # A number describing a tree that has since shrunk is worse than none.
        assert admin_ops.disk_usage_status() is None

    def test_a_failure_is_reported_not_raised(self, project, monkeypatch):
        def _explode(*args, **kwargs):
            raise OSError("mount went away")

        monkeypatch.setattr(admin_ops.Path, "iterdir", _explode)
        admin_ops.start_disk_usage(project["comp_root"], project["export_root"])
        admin_ops._disk_usage.join(timeout=10)

        usage = admin_ops.disk_usage_status()
        # iterdir failures are swallowed per root, so this still completes;
        # what matters is that the thread never dies with the state stuck
        # on "running" forever.
        assert usage["state"] in {"ready", "failed"}
        assert usage["state"] != "running"


class TestResetDatabase:
    def test_empties_every_table_but_keeps_headers(self, session, project):
        result = admin_ops.reset_database(
            session, project["comp_root"], project["export_root"], data_path=project["comp_root"].parent,
            background=False,
        )

        assert result["rows"]["molecules"] == 3
        assert session.exec(select(Molecule)).all() == []
        assert session.exec(select(MoleculeState)).all() == []
        assert session.exec(select(ComputationTask)).all() == []
        assert session.exec(select(ComputationJob)).all() == []
        assert session.exec(select(ComputationHeader)).all() != []  # kept by default
        assert list(project["comp_root"].iterdir()) == []

    def test_files_can_be_kept(self, session, project):
        admin_ops.reset_database(
            session, project["comp_root"], project["export_root"], data_path=project["comp_root"].parent,
            delete_files=False, background=False,
        )
        assert list(project["comp_root"].iterdir()) != []

    def test_cancels_everything_running(self, session, project):
        scheduler = _StubScheduler()
        result = admin_ops.reset_database(
            session, project["comp_root"], project["export_root"], data_path=project["comp_root"].parent,
            scheduler=scheduler, background=False,
        )
        assert result["jobs_cancelled"] == 3
        assert len(scheduler.cancelled) == 3

    @pytest.mark.parametrize("root", ["comp_root", "export_root"])
    def test_a_data_root_holding_the_database_is_not_emptied(self, session, project, root):
        data_path = project[root]
        (data_path / "autodft.db").write_text("db")
        admin_ops.reset_database(
            session, project["comp_root"], project["export_root"], data_path=data_path, background=False,
        )
        assert (data_path / "autodft.db").read_text() == "db"


class TestBackgroundRemoval:
    """The default path: rows go, directories are staged aside, files are
    unlinked on a separate thread. ~65 ms per file on the network mount is
    minutes for a real project, and the request used to wait all of it."""

    @staticmethod
    def _blocking_remove(gate):
        """A ``_remove_tree`` that will not finish until *gate* is set."""
        real = admin_ops._remove_tree

        def _remove(path):
            gate.wait(timeout=10)
            return real(path)
        return _remove

    def test_the_request_returns_before_the_files_are_deleted(
        self, session, project, monkeypatch,
    ):
        gate = threading.Event()
        monkeypatch.setattr(admin_ops, "_remove_tree", self._blocking_remove(gate))

        result = admin_ops.wipe_project(
            session, "victim", project["comp_root"], project["export_root"],
        )
        # Returned while the deleter is still blocked on the gate.
        assert result["file_removal"]["state"] == "running"
        assert result["file_removal"]["background"] is True

        # ...yet the project is already gone from comp_data: the trees were
        # renamed into the trash, so nothing can collide with their names.
        for mid in project["victim"]:
            assert not (project["comp_root"] / f"mol_{mid}").exists()
        for mid in project["bystander"]:
            assert (project["comp_root"] / f"mol_{mid}").exists()

        gate.set()
        admin_ops._removal.join(timeout=10)
        assert admin_ops.removal_status()["state"] == "finished"
        assert admin_ops.removal_status()["bytes_freed"] > 0
        assert list(project["comp_root"].iterdir()) == [
            project["comp_root"] / f"mol_{project['bystander'][0]}"
        ]

    def test_a_second_wipe_is_refused_until_the_deleter_finishes(
        self, session, project, monkeypatch,
    ):
        """The operation is not over when the response is sent."""
        gate = threading.Event()
        monkeypatch.setattr(admin_ops, "_remove_tree", self._blocking_remove(gate))

        with admin_ops.exclusive("wipe of project 'victim'"):
            admin_ops.wipe_project(
                session, "victim", project["comp_root"], project["export_root"],
            )
        # The `with` block has exited, but the deleter still holds the lock.
        assert admin_ops.current_operation() is not None
        with pytest.raises(admin_ops.WipeInProgress):
            with admin_ops.exclusive("wipe of project 'bystander'"):
                pytest.fail("started while files were still being deleted")

        gate.set()
        admin_ops._removal.join(timeout=10)
        assert admin_ops.current_operation() is None
        with admin_ops.exclusive("the next wipe"):
            pass

    def test_reset_frees_the_directory_names_immediately(self, session, project):
        """Molecule ids restart at 1 after a reset and the worker shares this
        process, so mol_1 gets recreated within a tick. If the deleter were
        still walking the old mol_1 it would be walking the new one."""
        comp_root = project["comp_root"]
        result = admin_ops.reset_database(session, comp_root, project["export_root"], data_path=comp_root.parent)

        # comp_data itself was renamed aside and recreated empty -- one
        # rename for the whole tree, not one per molecule.
        assert result["file_removal"]["dirs_total"] == 2  # comp_data, export_data
        assert list(comp_root.iterdir()) == []
        assert (comp_root.parent / admin_ops._TRASH_DIRNAME).is_dir()

        recreated = comp_root / "mol_1"
        recreated.mkdir()
        (recreated / "input.xyz").write_text("fresh")

        admin_ops._removal.join(timeout=10)
        assert (recreated / "input.xyz").read_text() == "fresh"
        assert not (comp_root.parent / admin_ops._TRASH_DIRNAME).exists()

    def test_a_dead_process_leaves_trash_that_the_next_wipe_sweeps(
        self, session, project,
    ):
        stranded = project["comp_root"] / admin_ops._TRASH_DIRNAME / "999-1"
        stranded.mkdir(parents=True)
        (stranded / "mol_leftover").mkdir()

        admin_ops.wipe_project(
            session, "victim", project["comp_root"], project["export_root"],
            background=False,
        )
        assert not stranded.exists()


class TestConcurrentWipeOverHttp:
    def test_the_route_answers_409_instead_of_piling_up(
        self, admin_identity, tmp_path,
    ):
        """What the user hits: start one wipe, try a second while it runs."""
        from autodft import config as autodft_config
        from autodft.api.routes.admin import WipeRequest, api_project_wipe
        from autodft.config import Settings
        from autodft.db import init_db, reset_engine

        settings = Settings()
        settings.storage.data_path = str(tmp_path)
        reset_engine()
        init_db(settings)
        autodft_config.set_active_settings(settings)

        with admin_ops.exclusive("wipe of project 'victim'"), pytest.raises(admin_ops.WipeInProgress) as refused:
            api_project_wipe("other", WipeRequest(confirm="other", delete_exports=True), admin_identity)

        assert refused.value.status == 409
        assert "still running" in refused.value.detail
        reset_engine()


class TestProtectedProjects:
    """`default` stays unwipeable after it becomes `admin/default`.

    The check was a literal set membership test, so namespacing silently
    unprotected it -- the one project that must never be wiped became
    wipeable by the migration that renamed it.
    """

    @pytest.mark.parametrize("name", [
        "default",          # a database that predates the migration
        "admin/default",    # what the migration renames it to
        "admin:default",    # the URL spelling of the same thing
    ])
    def test_the_shared_default_is_protected_in_every_spelling(self, name):
        assert admin_ops.is_protected(name) is True

    @pytest.mark.parametrize("name", [
        "phenols", "admin/phenols", "admin/defaults", "default_2",
    ])
    def test_other_projects_are_not(self, name):
        assert admin_ops.is_protected(name) is False

    @pytest.mark.parametrize("name", ["nhoelter/default", "alice/default"])
    def test_a_users_own_default_is_wipeable(self, name):
        """`project` defaults to "default" on every submission, so each
        user acquires one. Protecting the bare segment would have left
        every user with a project nobody could ever remove."""
        assert admin_ops.is_protected(name) is False

    def test_the_wipe_refuses_the_qualified_form(self, session, project, tmp_path):
        session.add(Molecule(smiles="CCO", project_name="admin/default"))
        session.commit()
        with pytest.raises(ValueError, match="protected"):
            admin_ops.wipe_project(
                session, "admin/default", project["comp_root"], project["export_root"],
            )


class TestReassign:
    """Reassign moves exports, frozen archive data and job rows with the molecules."""

    @pytest.fixture()
    def archived(self, tmp_path, monkeypatch):
        import json
        import shutil

        from autodft import accounts, categories
        from autodft.analysis import spectroscopy
        from autodft import config as autodft_config
        from autodft.api import project_jobs
        from autodft.config import Settings
        from autodft.db import get_session, reset_engine
        from autodft.models import ProjectJob, ProjectJobKind, ProjectJobStatus
        from tests.test_spectroscopy_analysis import _conformer

        settings = Settings()
        settings.storage.data_path = str(tmp_path)
        reset_engine()
        init_test_db(settings)
        autodft_config.set_active_settings(settings)
        with get_session() as session:
            nho, _ = accounts.create_user(session, "nho")
            accounts.create_user(session, "lab")
            accounts.get_or_create_project(session, nho, "p")
            mol = Molecule(smiles="c1ccccc1", project_name="nho/p")
            session.add(mol)
            session.commit()
            state = MoleculeState(molecule_id=mol.id, description="S0", multiplicity=1, charge=0,
                                  metadata_json=json.dumps({categories.UVVIS: True}))
            session.add(state)
            session.commit()
            _conformer(session, tmp_path, state, 1, -100.0, TaskStatus.successful)
            nho_id = nho.id
        live = spectroscopy.analyze_spectra("nho/p", use_cache=False)
        monkeypatch.setattr(project_jobs, "_wait_for_quiescence", lambda name: None)
        archive = project_jobs.execute(ProjectJobKind.archive, "nho/p", {}, settings)
        xlsx = project_jobs.execute(ProjectJobKind.export_xlsx, "nho/p", {}, settings)
        with get_session() as session:
            for kind, result in ((ProjectJobKind.archive, archive), (ProjectJobKind.export_xlsx, xlsx)):
                session.add(ProjectJob(qualified_name="nho/p", owner_id=nho_id, kind=kind,
                                       status=ProjectJobStatus.successful, result_json=json.dumps(result)))
            session.commit()
        shutil.rmtree(tmp_path / "jobs")  # stands for the deleted comp_data
        yield {"settings": settings, "live": live, "export_root": settings.export_data_path.resolve()}
        autodft_config.set_active_settings(None)
        reset_engine()

    @staticmethod
    def _reassign(admin_identity, owner="lab"):
        from autodft.api.routes.admin import ReassignRequest, api_reassign_project

        return api_reassign_project("nho/p", ReassignRequest(owner=owner), admin_identity)

    @staticmethod
    def _unmoved(archived):
        from autodft.db import get_session
        from autodft.models import ProjectJob

        root = archived["export_root"]
        assert (root / "nho" / "p" / "photophysics").is_dir()
        with get_session() as session:
            assert {m.project_name for m in session.exec(select(Molecule)).all()} == {"nho/p"}
            assert {j.qualified_name for j in session.exec(select(ProjectJob)).all()} == {"nho/p"}

    def test_an_archived_project_stays_browsable_for_its_new_owner(self, archived, admin_identity):
        from pathlib import Path

        from autodft.analysis import spectroscopy
        from autodft.analysis.state_analysis import analyze_project
        from autodft.api import project_jobs
        from autodft.db import get_session
        from autodft.models import ProjectJob

        assert self._reassign(admin_identity) == {"project": "lab/p", "owner": "lab"}

        root = archived["export_root"]
        assert not (root / "nho" / "p").exists()
        after = spectroscopy.analyze_spectra("lab/p", use_cache=False)
        assert [m["archived"] for m in after["molecules"]] == [True]
        assert after["molecules"][0]["uvvis"] == archived["live"]["molecules"][0]["uvvis"]
        assert analyze_project("lab/p", use_cache=False)["archive_source"].startswith(str(root / "lab" / "p"))
        with get_session() as session:
            jobs = [project_jobs.serialize(j) for j in session.exec(select(ProjectJob)).all()]
        assert {j["qualified_name"] for j in jobs} == {"lab/p"}
        xlsx = next(j["result"] for j in jobs if j["kind"] == "export_xlsx")
        assert Path(xlsx["path"]).is_file() and Path(xlsx["path"]).parent == root / "lab" / "p"

    def test_refused_while_a_job_runs(self, archived, admin_identity):
        from autodft.db import get_session
        from autodft.models import ProjectJob, ProjectJobKind, ProjectJobStatus

        with get_session() as session:
            session.add(ProjectJob(qualified_name="nho/p", kind=ProjectJobKind.export_csv,
                                   status=ProjectJobStatus.running))
            session.commit()

        with pytest.raises(Refused) as refused:
            self._reassign(admin_identity)

        assert refused.value.status == 409
        self._unmoved(archived)

    def test_refused_when_the_target_export_directory_exists(self, archived, admin_identity):
        (archived["export_root"] / "lab" / "p").mkdir(parents=True)

        with pytest.raises(Refused) as refused:
            self._reassign(admin_identity)

        assert refused.value.status == 409
        self._unmoved(archived)

    def test_refused_when_the_target_project_exists(self, archived, admin_identity):
        from autodft import accounts
        from autodft.db import get_session

        with get_session() as session:
            accounts.get_or_create_project(session, accounts.get_user_by_username(session, "lab"), "p")

        with pytest.raises(Refused) as refused:
            self._reassign(admin_identity)

        assert refused.value.status == 409
        self._unmoved(archived)

    def test_a_failed_commit_moves_the_files_back(self, archived, monkeypatch):
        from sqlalchemy.exc import OperationalError

        from autodft import accounts
        from autodft.db import get_session

        def boom():
            raise OperationalError("COMMIT", {}, Exception("disk I/O error"))

        with get_session() as session:
            monkeypatch.setattr(session, "commit", boom)
            with pytest.raises(OperationalError):
                accounts.reassign_project(session, "nho/p", accounts.get_user_by_username(session, "lab"),
                                          export_root=archived["settings"].export_data_path)

        assert not (archived["export_root"] / "lab" / "p").exists()
        self._unmoved(archived)

    def test_a_failed_move_changes_no_row(self, archived, monkeypatch):
        from pathlib import Path

        from autodft import accounts
        from autodft.db import get_session

        def boom(self, target):
            raise OSError("stale file handle")

        monkeypatch.setattr(Path, "rename", boom)
        with get_session() as session:
            with pytest.raises(OSError):
                accounts.reassign_project(session, "nho/p", accounts.get_user_by_username(session, "lab"),
                                          export_root=archived["settings"].export_data_path)
        monkeypatch.undo()

        self._unmoved(archived)

    def test_a_job_started_mid_reassign_is_refused_under_the_old_name(
        self, archived, admin_identity, monkeypatch,
    ):
        from autodft import accounts
        from autodft.api import project_jobs
        from autodft.db import get_session
        from autodft.models import ProjectJob, ProjectJobKind

        ran: list[str] = []
        monkeypatch.setattr(project_jobs, "execute", lambda kind, name, params, settings: ran.append(name) or {})
        rewrite = accounts._rewrite_project_name
        starter: list[threading.Thread] = []
        raised: list[BaseException] = []

        def start():
            try:
                project_jobs.start_job(owner_id=None, qualified_name="nho/p", kind=ProjectJobKind.export_csv,
                                       params={}, settings=archived["settings"])
            except BaseException as exc:  # noqa: BLE001
                raised.append(exc)

        def racing_rewrite(session, old, new):
            # After the active-job check, before the job rows are relabelled.
            thread = threading.Thread(target=start)
            thread.start()
            thread.join(1.0)
            starter.append(thread)
            return rewrite(session, old, new)

        monkeypatch.setattr(accounts, "_rewrite_project_name", racing_rewrite)
        assert self._reassign(admin_identity) == {"project": "lab/p", "owner": "lab"}
        starter[0].join(5.0)
        project_jobs.join_all(5.0)

        assert [type(exc) for exc in raised] == [project_jobs.ProjectGone] and ran == []
        with get_session() as session:
            assert session.exec(select(ProjectJob).where(ProjectJob.kind == ProjectJobKind.export_csv)).all() == []
        assert not (archived["export_root"] / "nho" / "p").exists()

    def test_the_new_owner_downloads_a_moved_export(self, archived, admin_identity):
        from autodft import accounts
        from autodft.api.identity import Identity
        from autodft.api.routes.projects import api_job_download
        from autodft.db import get_session
        from autodft.models import ProjectJob, ProjectJobKind

        self._reassign(admin_identity)
        with get_session() as session:
            job_id = session.exec(select(ProjectJob).where(ProjectJob.kind == ProjectJobKind.export_xlsx)).one().id
            lab = accounts.get_user_by_username(session, "lab")
            nho = accounts.get_user_by_username(session, "nho")
            as_lab = Identity(username="lab", is_admin=False, user_id=lab.id)
            as_nho = Identity(username="nho", is_admin=False, user_id=nho.id)

        response = api_job_download(job_id, as_lab)
        assert response.status_code == 200
        assert str(response.path) == str(archived["export_root"] / "lab" / "p" / "p_state_analysis.xlsx")
        with pytest.raises(Refused) as refused:
            api_job_download(job_id, as_nho)
        assert refused.value.status == 404


class TestStartupCleanup:
    """``clean_up_at_start``: dead processes' export trash and archived molecules' raw folders."""

    @pytest.fixture()
    def live(self, tmp_path):
        from autodft.config import Settings
        from autodft.db import reset_engine

        settings = Settings()
        settings.storage.data_path = str(tmp_path / "data")
        settings.api.enabled = False
        reset_engine()
        init_test_db(settings)
        yield settings
        reset_engine()

    @staticmethod
    def _dead_pid() -> int:
        """Above pid_max, so never a running process."""
        with open("/proc/sys/kernel/pid_max") as f:
            return int(f.read()) + 1

    def _trash_layout(self, export_root):
        import os

        trash = export_root / "alice" / admin_ops._TRASH_DIRNAME
        dead = trash / f"{self._dead_pid()}-3"
        (dead / "screening" / "mol_1").mkdir(parents=True)
        (dead / "screening" / "mol_1" / "opt.out").write_text("x" * 100)
        kept = {
            "export": export_root / "alice" / "screening" / "results.csv",
            "lookalike": export_root / "alice" / "wipe-trash" / f"{self._dead_pid()}-1" / "f",
            "sibling": export_root / "alice" / ".wipe-trash-old" / f"{self._dead_pid()}-1" / "f",
            "not_a_batch": trash / "keep-me" / "f",
            "unicode_digits": trash / "\u0661\u0662-1" / "f",
            "live_batch": trash / f"{os.getpid()}-1" / "f",
            "overflow": trash / "99999999999999999999-1" / "f",
        }
        for path in kept.values():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("keep")
        return dead, kept

    @staticmethod
    def _archived(settings, project="alice/p", *, archived=True, export=True, job_root=None):
        """An archived molecule with a job under its comp_data folder (or under *job_root*)."""
        from autodft.db import get_session

        with get_session(settings) as session:
            header = ComputationHeader(header_text="!B3LYP\n", description="t", validated=True)
            mol = Molecule(smiles="CCO", project_name=project, archived=archived)
            session.add_all([header, mol])
            session.commit()
            state = MoleculeState(
                molecule_id=mol.id, description="S0", multiplicity=1, charge=0,
                optimization_header_id=header.id,
            )
            session.add(state)
            session.commit()
            task = ComputationTask(
                state_id=state.id, task_type=TaskType.optimization,
                status=TaskStatus.successful, header_id=header.id,
            )
            session.add(task)
            session.commit()
            mol_dir = settings.comp_data_path / f"mol_{mol.id}"
            job_dir = (job_root or mol_dir) / "tasks" / f"{task.id}_optimization"
            session.add(ComputationJob(task_id=task.id, attempt=1, job_path=str(job_dir)))
            session.commit()
        (mol_dir / "tasks").mkdir(parents=True)
        (mol_dir / "tasks" / "o.out").write_text("x")
        if export:
            (settings.export_data_path / project).mkdir(parents=True, exist_ok=True)
        return mol_dir

    def test_dead_wipe_trash_under_an_owner_is_removed(self, live, caplog):
        dead, kept = self._trash_layout(live.export_data_path)

        with caplog.at_level("INFO", logger="autodft.api.admin_ops"):
            admin_ops.clean_up_at_start(live).join(10)

        assert not dead.exists()
        assert {k: p.read_text() for k, p in kept.items()} == dict.fromkeys(kept, "keep")
        assert any(str(dead) in r.getMessage() for r in caplog.records)
        assert not any(r.levelname == "ERROR" for r in caplog.records)

    def test_an_emptied_trash_directory_is_pruned(self, live):
        trash = live.export_data_path / "bob" / admin_ops._TRASH_DIRNAME
        (trash / f"{self._dead_pid()}-1" / "p").mkdir(parents=True)

        admin_ops.clean_up_at_start(live).join(10)

        assert not trash.exists()
        assert (live.export_data_path / "bob").is_dir()

    def test_a_symlinked_batch_loses_only_the_link(self, live, tmp_path):
        target = tmp_path / "outside"
        (target / "p").mkdir(parents=True)
        (target / "p" / "f").write_text("keep")
        trash = live.export_data_path / "bob" / admin_ops._TRASH_DIRNAME
        trash.mkdir(parents=True)
        link = trash / f"{self._dead_pid()}-1"
        link.symlink_to(target)

        admin_ops.clean_up_at_start(live).join(10)

        assert not link.is_symlink()
        assert (target / "p" / "f").read_text() == "keep"

    def test_a_symlinked_owner_is_not_followed(self, live, tmp_path):
        outside = tmp_path / "outside"
        batch = outside / admin_ops._TRASH_DIRNAME / f"{self._dead_pid()}-1"
        batch.mkdir(parents=True)
        live.export_data_path.mkdir(parents=True, exist_ok=True)
        (live.export_data_path / "carol").symlink_to(outside)

        admin_ops.clean_up_at_start(live).join(10)

        assert batch.is_dir()

    def test_an_unreadable_owner_does_not_stop_the_rest(self, live, monkeypatch):
        from pathlib import Path

        bad = live.export_data_path / "aaa" / admin_ops._TRASH_DIRNAME
        bad.mkdir(parents=True)
        dead, _ = self._trash_layout(live.export_data_path)
        mol_dir = self._archived(live)
        real = Path.iterdir

        def flaky(self):
            if self == bad:
                raise PermissionError(13, "denied", str(self))
            return real(self)

        monkeypatch.setattr(Path, "iterdir", flaky)
        admin_ops.clean_up_at_start(live).join(10)

        assert not dead.exists()
        assert not mol_dir.exists()

    def test_an_archived_molecules_raw_folder_goes_and_nothing_else(self, live, caplog):
        from autodft.db import get_session

        gone = self._archived(live)
        alive = self._archived(live, archived=False)
        with get_session(live) as session:
            session.add(Molecule(smiles="CCN", project_name="alice/p", archived=True))
            session.commit()
        stranger = live.comp_data_path / "mol_999"
        stranger.mkdir()

        with caplog.at_level("INFO", logger="autodft.api.admin_ops"):
            admin_ops.clean_up_at_start(live).join(10)

        assert not gone.exists()
        assert (alive / "tasks" / "o.out").exists()
        assert stranger.is_dir()
        assert any(gone.name in r.getMessage() for r in caplog.records)

    def test_without_an_export_folder_the_raw_folder_is_kept(self, live, caplog):
        mol_dir = self._archived(live, export=False)

        with caplog.at_level("INFO", logger="autodft.api.admin_ops"):
            admin_ops.clean_up_at_start(live).join(10)

        assert (mol_dir / "tasks" / "o.out").exists()
        assert [r.getMessage() for r in caplog.records if mol_dir.name in r.getMessage()] == [
            f"Start-up cleanup: kept {mol_dir}, 'alice/p' has no export folder"
        ]

    def test_job_paths_elsewhere_keep_the_raw_folder(self, live, tmp_path, caplog):
        """The DB belongs to another comp_data: its ids say nothing about this one."""
        mol_dir = self._archived(live, job_root=tmp_path / "other_comp" / "mol_1")

        with caplog.at_level("INFO", logger="autodft.api.admin_ops"):
            admin_ops.clean_up_at_start(live).join(10)

        assert (mol_dir / "tasks" / "o.out").exists()
        assert len([r for r in caplog.records if mol_dir.name in r.getMessage()]) == 1

    def test_a_symlinked_archived_folder_loses_only_the_link(self, live, tmp_path):
        mol_dir = self._archived(live)
        target = tmp_path / "elsewhere"
        mol_dir.rename(target)
        mol_dir.symlink_to(target)

        admin_ops.clean_up_at_start(live).join(10)

        assert not mol_dir.is_symlink()
        assert (target / "tasks" / "o.out").read_text() == "x"

    def test_a_symlink_loop_does_not_stop_the_rest(self, live, caplog):
        import shutil

        looping = self._archived(live)
        shutil.rmtree(looping)
        looping.symlink_to(looping.name)
        gone = self._archived(live)

        with caplog.at_level("INFO", logger="autodft.api.admin_ops"):
            admin_ops.clean_up_at_start(live).join(10)

        assert not gone.exists()
        assert looping.is_symlink()
        assert not any("Start-up cleanup failed" in r.getMessage() for r in caplog.records)

    def test_a_dangling_symlinked_archived_folder_is_unlinked(self, live, tmp_path, caplog):
        import shutil

        mol_dir = self._archived(live)
        shutil.rmtree(mol_dir)
        mol_dir.symlink_to(tmp_path / "vanished")

        with caplog.at_level("INFO", logger="autodft.api.admin_ops"):
            admin_ops.clean_up_at_start(live).join(10)

        assert not mol_dir.is_symlink()
        assert any("removed archived molecule" in r.getMessage() and mol_dir.name in r.getMessage()
                   for r in caplog.records)

    def test_a_molecule_unflagged_before_the_delete_keeps_its_folder(self, live, monkeypatch):
        """A wipe and a reused id between the scan and the delete."""
        import contextlib

        from autodft.api import project_jobs
        from autodft.db import get_session

        mol_dir = self._archived(live)
        mol_id = int(mol_dir.name.split("_")[1])
        real = project_jobs.wiping

        @contextlib.contextmanager
        def reused(name):
            with get_session(live) as session:
                mol = session.get(Molecule, mol_id)
                mol.archived = False
                session.add(mol)
                session.commit()
            with real(name):
                yield
        monkeypatch.setattr(project_jobs, "wiping", reused)

        admin_ops.clean_up_at_start(live).join(10)

        assert (mol_dir / "tasks" / "o.out").exists()

    def test_a_project_with_a_running_job_is_left_alone(self, live):
        from autodft.db import get_session
        from autodft.models import ProjectJob, ProjectJobKind, ProjectJobStatus

        mol_dir = self._archived(live)
        with get_session(live) as session:
            session.add(ProjectJob(
                qualified_name="alice/p", kind=ProjectJobKind.archive,
                status=ProjectJobStatus.running,
            ))
            session.commit()

        admin_ops.clean_up_at_start(live).join(10)

        assert mol_dir.is_dir()

    def test_the_run_command_starts_it(self, live, monkeypatch):
        from autodft import config
        from autodft.cli import run as run_cmd
        from autodft.engine import pipeline

        dead, _ = self._trash_layout(live.export_data_path)
        threads = []
        real = admin_ops.clean_up_at_start

        class _Worker:
            def __init__(self, **_):
                pass

            def tick(self):
                pass

        monkeypatch.setattr(config, "load_settings", lambda _path=None: live)
        monkeypatch.setattr(run_cmd, "_log_to_file", lambda _s: None)
        monkeypatch.setattr(pipeline, "PipelineWorker", _Worker)
        monkeypatch.setattr(admin_ops, "clean_up_at_start", lambda s: threads.append(real(s)) or threads[-1])

        run_cmd.run(config=None, scheduler="local", once=True)

        assert len(threads) == 1
        threads[0].join(10)
        assert not dead.exists()
