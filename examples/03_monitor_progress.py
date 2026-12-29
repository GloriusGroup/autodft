"""Monitor pipeline progress.

Two equivalent ways to look at what the controller is doing:

* ``snapshot_via_db`` — the library's ``autodft.service`` read verbs. Only on
  the controller host: like the CLI, it refuses when ``controller.lock`` names another.
  ``AUTODFT_CONFIG`` names the config you pass the CLI as ``--config``; there is no default.
* ``snapshot_via_api`` — pure HTTP. Use this from anywhere else.

Configure ``BASE_URL`` / ``USER`` / ``PROJECT`` at the top, then import
the helpers or run the file directly.

Projects are owned, and stored as ``owner/project``. The two backends
spell that differently: the database holds the slash form, while a URL
writes it ``owner:project`` (a slash would be a second path segment, and
percent-encoding one is rejected).
"""

from __future__ import annotations

import json
import os
import time
from urllib import error, request

from _database import open_database

from autodft import service
from autodft.api.identity import local_admin
from autodft.models.user import qualify


# ---------------------------------------------------------------------------
# Configuration — edit these for your environment.
# ---------------------------------------------------------------------------

BASE_URL = "http://localhost:8085"
# Your API key ("adft_..."), read from the environment so the script can
# be shared without it:  export AUTODFT_API_KEY=adft_...
# It is sent as X-AutoDFT-API-Key and identifies the account, which is
# what limits the counts below to your own projects. An admin key sees
# everything.
API_KEY = os.environ.get("AUTODFT_API_KEY", "")
USER = "admin"              # owner of PROJECT
PROJECT = "Test"            # bare name; set to None to skip per-project block
WATCH_INTERVAL = 0           # >0 = refresh every N seconds; 0 = one shot
HTTP_TIMEOUT = 10


# ---------------------------------------------------------------------------
# Direct DB snapshot — the same verbs the REST routes call, so the same
# shape; failed entrypoints are listed so silent SMILES errors can't be missed.
# ---------------------------------------------------------------------------


def snapshot_via_db(project: str | None = None, user: str = USER) -> dict:
    """The REST snapshot's picture, read in-process. *project* is the bare name.

    A direct read has no caller, so it reads as admin: the counts are
    pipeline-wide. The project is qualified with *user* (``owner/project``).
    """
    open_database()
    caller = local_admin()
    overview = service.status(caller)
    snap: dict = {
        "overview": {k: v for k, v in overview.items() if k != "cluster"},
        "cluster": overview["cluster"],
        "failed_entrypoints": service.search(caller, "failed_submissions", limit=None)["items"],
    }
    if project:
        snap["project"] = service.status(caller, project=qualify(user, project))
    return snap


# ---------------------------------------------------------------------------
# REST API snapshot — composes /api/overview with /api/entrypoints/failed
# and /api/projects/{name} when a project is configured.
# ---------------------------------------------------------------------------


def _http_get(path: str) -> object:
    req = request.Request(BASE_URL + path, headers={
        "Accept": "application/json",
        "X-AutoDFT-API-Key": API_KEY,
    })
    try:
        with request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
            return json.loads(resp.read().decode())
    except (error.URLError, error.HTTPError) as exc:
        return {"error": str(exc), "path": path}


def snapshot_via_api(project: str | None = None, user: str = USER) -> dict:
    """The same picture over HTTP, already scoped to the key's account.

    ``/api/cluster`` is the one honest global reading a non-admin gets:
    queue depth plus whether the caller's failure circuit breaker has
    tripped, so "my jobs are stuck" can be told apart from "the pipeline is
    halted".
    """
    snap: dict = {
        "whoami": _http_get("/api/whoami"),
        "overview": _http_get("/api/overview"),
        "cluster": _http_get("/api/cluster"),
        "failed_entrypoints": _http_get("/api/entrypoints/failed"),
    }
    if project:
        # owner:project — the URL spelling of the stored "owner/project".
        snap["project"] = _http_get(f"/api/projects/{user}:{project}")
    return snap


# ---------------------------------------------------------------------------
# Watch loop helper
# ---------------------------------------------------------------------------


def watch(via: str = "db", interval: int = WATCH_INTERVAL, project: str | None = PROJECT) -> None:
    """Print snapshots either once (interval ≤ 0) or in a loop."""
    snap_fn = snapshot_via_db if via == "db" else snapshot_via_api
    if interval <= 0:
        print(json.dumps(snap_fn(project), indent=2, default=str))
        return
    try:
        while True:
            print(json.dumps(snap_fn(project), indent=2, default=str))
            print(f"--- refresh in {interval}s (Ctrl-C to stop) ---")
            time.sleep(interval)
    except KeyboardInterrupt:
        pass


# ---------------------------------------------------------------------------
# Examples — run when this file is executed directly.
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    # Quick demo: show both backends side-by-side, one snapshot each.
    if not API_KEY:
        print("(AUTODFT_API_KEY is unset — the REST snapshot will 401)")

    print("=== snapshot via DB ===")
    print(json.dumps(snapshot_via_db(PROJECT), indent=2, default=str))

    print("\n=== snapshot via REST API ===")
    print(json.dumps(snapshot_via_api(PROJECT), indent=2, default=str))

    # To watch continuously, change WATCH_INTERVAL at the top of the file
    # (or call watch() directly), e.g.: watch(via="api", interval=30).
