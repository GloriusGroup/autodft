"""Extract energies and raw ORCA files for one project — in-process.

Three flows, all built on ``PipelineExtractor``, and the progress from ``autodft.service``:

* ``export_summary`` — CSV + JSON of energies.
* ``export_files``   — the export tree: summary files and ``molecules/<id>/``
                        with each state's final ORCA files ("Export Project").
* ``archive``        — DESTRUCTIVE: the export tree, then wipe the
                        project's ``comp_data`` trees and flag it archived.
                        The database rows stay, so the Molecules page keeps
                        the history; only the raw files go. In-process it
                        runs only with the controller stopped and nothing of
                        the project in flight; with a controller running use
                        ``05_export_via_rest_api.py``, whose archive holds the
                        project and waits for its jobs.

Run it on the controller host: like the CLI, it refuses to open the database
when ``controller.lock`` names another host. Set the configuration at the
top, then import / call the helpers — or just execute the file to run the demo.

Projects are owned. They are stored — and matched by the extractor —
under the qualified name ``owner/project``, and their exports live in
``<export_data>/<owner>/<project>/``. There is no request here to say who
is calling, so ``USER`` below names the owner, the way
``autodft submit --user`` does.
"""

from __future__ import annotations

import json
from functools import cache

from _database import open_database
from sqlmodel import col, func, select

from autodft import service
from autodft.analysis import spectroscopy
from autodft.api.admin_ops import is_protected
from autodft.api.identity import Identity
from autodft.config import Settings
from autodft.controller_lock import lock_path
from autodft.db import get_session
from autodft.extraction.extractor import PipelineExtractor
from autodft.models import ComputationJob, ComputationTask, Molecule, MoleculeState, TaskStatus
from autodft.models.user import qualify
from autodft.paths import project_file_stem, safe_subdirectory


# ---------------------------------------------------------------------------
# Configuration — edit these for your environment.
# ---------------------------------------------------------------------------

USER = "admin"      # owner of PROJECT
PROJECT = "Test"    # bare name — qualified with USER below

# Whether to include every conformer per state (True) or only the
# lowest-energy one per state (False).
ALL_CONFORMERS = False

# Whether the export tree keeps singlepoint .gbw files. For the archive,
# everything not in the tree is deleted with comp_data/mol_*.
KEEP_GBW = False
# Set to True to actually run the destructive archive when this script
# is executed directly. Leave False during development.
RUN_ARCHIVE = False


@cache
def settings() -> Settings:
    """config/reaction.toml with its database opened."""
    return open_database()


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def qualified(project: str = PROJECT, user: str = USER) -> str:
    """``owner/project`` — the only form the extractor recognises.

    Pure string work, no database round-trip: unlike a submission this
    reads an existing project, so there is nothing to create.
    """
    return qualify(user, project)


def project_progress(project: str = PROJECT, user: str = USER) -> dict:
    """Submission progress + success rate, from the project detail the dashboard shows."""
    settings()
    found = service.status(Identity(username="admin", is_admin=True), project=qualified(project, user))
    return {key: found[key] for key in ("submission_progress", "success_rate")}


def export_summary(
    project: str = PROJECT,
    user: str = USER,
    all_conformers: bool = ALL_CONFORMERS,
) -> dict:
    """Write CSV + JSON energy summaries under ``<export_data>/<owner>/<project>/``.

    ``safe_subdirectory`` nests the owner segment and checks both halves
    stay inside the export root; ``project_file_stem`` is the bare name,
    because the directory already carries the owner — naming the files
    after the qualified name would point them at a directory that does
    not exist.
    """
    name = qualified(project, user)
    ext = PipelineExtractor(name, settings())
    out_root = safe_subdirectory(settings().export_data_path, name)
    out_root.mkdir(parents=True, exist_ok=True)
    stem = project_file_stem(name)
    csv_path = out_root / f"{stem}.csv"
    json_path = out_root / f"{stem}.json"
    ext.export_summary_csv(csv_path, all_conformers=all_conformers)
    ext.export_summary_json(json_path, all_conformers=all_conformers)
    return {"csv": str(csv_path), "json": str(json_path)}


def export_files(
    project: str = PROJECT,
    user: str = USER,
    all_conformers: bool = ALL_CONFORMERS,
    keep_gbw: bool = KEEP_GBW,
) -> dict:
    """The export tree in ``<export_data>/<owner>/<project>/``; returns ``{molecules, files_copied, root}``."""
    return PipelineExtractor(qualified(project, user), settings()).export_tree(
        settings().export_data_path, all_conformers=all_conformers, keep_gbw=keep_gbw,
    )


def archive(
    project: str = PROJECT,
    user: str = USER,
    all_conformers: bool = ALL_CONFORMERS,
    keep_gbw: bool = KEEP_GBW,
) -> dict:
    """**Destructive**: the export tree, then the comp_data wipe; DB rows kept, flagged archived.

    Refused (RuntimeError) while a controller holds the lock, while any task or job
    of the project is in flight, for a protected project and while an NMR
    reference is pending. No interactive confirmation: the caller guards it.
    Returns the summary dict from ``archive_project``.
    """
    name = qualified(project, user)
    current = settings()
    if lock_path(current).exists():
        raise RuntimeError(f"{lock_path(current)} exists: stop the controller first, or archive through "
                           "05_export_via_rest_api.py, which holds the project and waits for its jobs.")
    if is_protected(name):
        raise RuntimeError(f"Project {name!r} is protected.")
    busy = in_flight(name)
    if busy:
        raise RuntimeError(f"Project {name!r} has {busy} task(s) or job(s) in flight; archive it once they finish.")
    waiting = spectroscopy.pending_nmr_references(name, current)
    if waiting:
        raise RuntimeError(f"Project {name!r} waits for NMR references ({', '.join(waiting)}).")
    spectroscopy.freeze(name, current)  # the archive deletes the outputs these are read from
    return PipelineExtractor(name, current).archive_project(
        export_root=current.export_data_path,
        comp_root=current.comp_data_path,
        all_conformers=all_conformers,
        keep_gbw=keep_gbw,
    )


def in_flight(name: str) -> int:
    """*name*'s tasks not finished plus its jobs not yet judged."""
    settings()
    in_project = (
        select(ComputationTask.id)
        .join(MoleculeState, col(MoleculeState.id) == col(ComputationTask.state_id))
        .join(Molecule, col(Molecule.id) == col(MoleculeState.molecule_id))
        .where(Molecule.project_name == name)
    )
    with get_session() as session:
        tasks = session.exec(
            select(func.count()).select_from(in_project.where(
                col(ComputationTask.status).in_([TaskStatus.created, TaskStatus.pending])).subquery())
        ).one()
        jobs = session.exec(
            select(func.count()).select_from(ComputationJob).where(
                col(ComputationJob.task_id).in_(in_project), col(ComputationJob.success).is_(None))
        ).one()
    return tasks + jobs


# ---------------------------------------------------------------------------
# Examples — run when this file is executed directly.
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    print(f"project: {qualified()}")
    print(json.dumps(project_progress(), indent=2))

    summary = export_summary()
    print(f"\nsummaries written:\n  {summary['csv']}\n  {summary['json']}")

    files = export_files()
    print(f"copied {files['files_copied']} file(s) into {files['root']}")

    if RUN_ARCHIVE:
        print(f"\nRUN_ARCHIVE=True — archiving {qualified()} now...")
        print(json.dumps(archive(), indent=2))
    else:
        print(
            "\n(skipping archive — set RUN_ARCHIVE = True at the top of the "
            "file or call archive() to run the destructive flow)"
        )
