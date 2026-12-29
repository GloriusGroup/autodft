"""Extract energies and raw ORCA files for one project — in-process, through ``autodft.service.export``.

Three flows, each ``service.export(..., wait=True)``, and the progress from ``service.status``:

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

Each returns the finished Operation: ``status`` "successful" or "failed" (with ``error``) and the
``result`` of the export. A refusal raises ``autodft.refusals.Refused``.

Run it on the controller host with ``AUTODFT_CONFIG`` naming the config you
pass the CLI as ``--config`` (there is no default): like the CLI, it refuses
to open the database when ``controller.lock`` names another host. Set the
configuration at the top, then import / call the helpers — or just execute
the file to run the demo.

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

from autodft import service
from autodft.api.identity import local_admin
from autodft.config import Settings
from autodft.models.user import qualify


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
    found = service.status(local_admin(), project=qualified(project, user))
    return {key: found[key] for key in ("submission_progress", "success_rate")}


def export_summary(
    project: str = PROJECT,
    user: str = USER,
    all_conformers: bool = ALL_CONFORMERS,
) -> dict:
    """CSV + JSON energy summaries in ``<export_data>/<owner>/<project>/``; ``{"csv", "json"}`` Operations."""
    settings()
    return {fmt: service.export(local_admin(), qualified(project, user), fmt, all_conformers=all_conformers,
                                wait=True) for fmt in ("csv", "json")}


def export_files(
    project: str = PROJECT,
    user: str = USER,
    all_conformers: bool = ALL_CONFORMERS,
    keep_gbw: bool = KEEP_GBW,
) -> dict:
    """The export tree in ``<export_data>/<owner>/<project>/``; its result is ``{molecules, files_copied, root}``."""
    settings()
    return service.export(local_admin(), qualified(project, user), "files", all_conformers=all_conformers,
                          keep_gbw=keep_gbw, wait=True)


def archive(
    project: str = PROJECT,
    user: str = USER,
    all_conformers: bool = ALL_CONFORMERS,
    keep_gbw: bool = KEEP_GBW,
) -> dict:
    """**Destructive**: the export tree, then the comp_data wipe; DB rows kept, flagged archived.

    Refused while a controller holds the lock, while any task or job of the project is in flight
    and for a protected project; it fails while an NMR reference is pending. The confirmation is
    the qualified name, given here: the caller guards it.
    """
    settings()
    name = qualified(project, user)
    return service.export(local_admin(), name, archive=True, confirm=name, all_conformers=all_conformers,
                          keep_gbw=keep_gbw, wait=True)


# ---------------------------------------------------------------------------
# Examples — run when this file is executed directly.
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    print(f"project: {qualified()}")
    print(json.dumps(project_progress(), indent=2))

    summary = export_summary()
    print("\nsummaries written:\n" + "\n".join(f"  {op['result'].get('path') or op['result'].get('message')}"
                                                for op in summary.values()))

    files = export_files()["result"]
    print(f"copied {files['files_copied']} file(s) into {files['root']}")

    if RUN_ARCHIVE:
        print(f"\nRUN_ARCHIVE=True — archiving {qualified()} now...")
        print(json.dumps(archive(), indent=2))
    else:
        print(
            "\n(skipping archive — set RUN_ARCHIVE = True at the top of the "
            "file or call archive() to run the destructive flow)"
        )
