"""Export and archive AutoDFT projects over the REST API.

HTTP counterpart of ``04_export_results.py`` — no autodft import, just
``urllib`` + the running controller. Configure at the top, then call
the helpers or run this file directly.

Endpoints exercised:

* ``GET  /api/projects``                  — list with summary counts
* ``GET  /api/projects/{name}``           — molecules + progress + status
* ``POST /api/projects/{name}/export``    — CSV / JSON / the export tree (``files``), a background job
* ``GET  /api/jobs/{id}``                 — that job, polled until it finishes
* ``POST /api/projects/{name}/archive``   — DESTRUCTIVE: export tree, then comp_data wiped;
  the body's ``confirm`` must be the qualified ``owner/project`` name

``{name}`` is a project, and projects belong to accounts: they are stored
as ``owner/project`` and written ``owner:project`` in a URL. A slash would
split the path, and a percent-encoded one is normalised back to a
separator before routing, so the colon is the only spelling that reaches
the handler.
"""

from __future__ import annotations

import json
import os
import time
from urllib import error, parse, request


# ---------------------------------------------------------------------------
# Configuration — edit these for your environment.
# ---------------------------------------------------------------------------

BASE_URL = "http://localhost:8085"
# Your API key ("adft_..."), from the environment so the script carries no
# credential:  export AUTODFT_API_KEY=adft_...
# Sent as X-AutoDFT-API-Key; it tells the controller which account is
# calling, and hence which projects are yours to export or archive. It
# is the only credential: there is no shared password.
API_KEY = os.environ.get("AUTODFT_API_KEY", "")
OWNER = "admin"     # namespace PROJECT lives in
PROJECT = "Test"    # bare name
ALL_CONFORMERS = False

# Whether the export tree keeps singlepoint .gbw files. For the archive,
# everything not in the tree is deleted with comp_data/mol_*.
KEEP_GBW = False
# Hard gate — leave False so re-running this script can't accidentally
# nuke a project.
RUN_ARCHIVE = False

HTTP_TIMEOUT = 30


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


class APIError(RuntimeError):
    def __init__(self, status: int, body: object) -> None:
        super().__init__(f"HTTP {status}: {body}")
        self.status = status
        self.body = body


def project_path(project: str = PROJECT, owner: str = OWNER) -> str:
    """The URL segment for a project: ``owner:project``.

    Deliberately not percent-encoded and deliberately not a slash — see
    the module docstring.
    """
    return f"{owner}:{project}"


def call(method: str, path: str, body: dict | None = None,
         params: dict | None = None) -> object:
    if not API_KEY:
        raise RuntimeError(
            "Set AUTODFT_API_KEY to your API key. Ask an administrator for "
            "one, or run: autodft admin rotate-key <you> --config <config>."
        )
    url = BASE_URL + path
    if params:
        url += "?" + parse.urlencode({k: v for k, v in params.items() if v is not None})
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Accept": "application/json", "X-AutoDFT-API-Key": API_KEY}
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = request.Request(url, data=data, method=method, headers=headers)
    try:
        with request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
            return json.loads(resp.read().decode())
    except error.HTTPError as exc:
        payload = exc.read().decode(errors="replace")
        try:
            payload = json.loads(payload)
        except ValueError:
            pass
        raise APIError(exc.code, payload) from None
    except error.URLError as exc:
        raise RuntimeError(f"Cannot reach {BASE_URL}: {exc}") from None


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def list_projects() -> list:
    """``GET /api/projects`` — only the ones your key may see.

    The ``name`` of each row is the stored, qualified ``owner/project``.
    """
    return call("GET", "/api/projects")


def inspect_project(project: str = PROJECT, owner: str = OWNER) -> dict:
    return call("GET", f"/api/projects/{project_path(project, owner)}")


def export_project(
    project: str = PROJECT,
    owner: str = OWNER,
    fmt: str = "csv",
    all_conformers: bool = ALL_CONFORMERS,
    keep_gbw: bool = KEEP_GBW,
) -> dict:
    """Non-destructive ``POST /api/projects/{name}/export?format=…``.

    ``fmt`` is one of ``"csv"``, ``"json"``, ``"files"`` (the export tree).
    Output lands in ``<export_data>/<owner>/<project>/``.
    """
    return call(
        "POST",
        f"/api/projects/{project_path(project, owner)}/export",
        params={"format": fmt, "all_conformers": str(bool(all_conformers)).lower(),
                "keep_gbw": str(bool(keep_gbw)).lower()},
    )


def job(job_id: int) -> dict:
    """``GET /api/jobs/{id}`` — one background job."""
    return call("GET", f"/api/jobs/{job_id}")


def wait_for(started: dict, poll_seconds: float = 2.0) -> dict:
    """Poll the job of *started* (an export's 202 body, ``{"project", "job"}``) until it is no longer ``running``.

    A project runs one job at a time: another export started meanwhile is refused with 409 ``project_busy``.
    """
    current = started["job"]
    while current["status"] == "running":
        time.sleep(poll_seconds)
        current = job(current["id"])
    return current


def archive_project(
    project: str = PROJECT,
    owner: str = OWNER,
    all_conformers: bool = ALL_CONFORMERS,
    keep_gbw: bool = KEEP_GBW,
) -> dict:
    """**Destructive** ``POST /api/projects/{name}/archive``.

    Sends ``confirm``, the qualified ``owner/project`` name; without it, or
    any other spelling, the API answers 400. Raises ``APIError`` with HTTP
    409 for a protected or archived project or while a job or wipe of it
    runs, and 404 for a project outside your namespace — 404 rather than
    403, so the API never confirms that someone else's project exists.
    """
    return call(
        "POST",
        f"/api/projects/{project_path(project, owner)}/archive",
        body={
            "confirm": f"{owner}/{project}",
            "all_conformers": bool(all_conformers),
            "keep_gbw": bool(keep_gbw),
        },
    )


# ---------------------------------------------------------------------------
# Examples — run when this file is executed directly.
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    # 1) Project listing. Names come back qualified as "owner/project".
    projects = list_projects()
    print(f"{'name':<32} {'mols':>5} {'tasks':>6} {'ok':>5} {'failed':>7}")
    for p in projects:
        print(f"{p['name']:<32} {p['molecules']:>5} {p['tasks_total']:>6} "
              f"{p['tasks_successful']:>5} {p['tasks_failed']:>7}")

    target = f"{OWNER}/{PROJECT}"
    if not any(p["name"] == target for p in projects):
        print(f"\nproject {target!r} not found on the server — nothing else to do.")
        raise SystemExit(0)

    # 2) Per-project view, including the running/complete status banner
    #    the dashboard renders.
    detail = inspect_project(PROJECT)
    print(f"\nproject: {detail['name']}")
    print(f"  status:               {detail['status']}")
    print(f"  total_molecules:      {detail['total_molecules']}")
    print(f"  completed_molecules:  {detail['completed_molecules']}")
    print(f"  in_flight_molecules:  {detail['in_flight_molecules']}")
    print(f"  in_flight_tasks:      {detail['in_flight_tasks']}")
    print(f"  submission_progress:  {detail['submission_progress']}")
    print(f"  success_rate:         {detail['success_rate']}")

    # 3) Non-destructive exports, one after the other: each waits for the one before.
    for fmt in ("csv", "json", "files"):
        done = wait_for(export_project(PROJECT, fmt=fmt))
        print(f"export {fmt:<5}: {done['status']}  {done['result'] or done['error']}")

    # 4) Destructive archive, gated behind RUN_ARCHIVE.
    if RUN_ARCHIVE:
        print(f"\nRUN_ARCHIVE=True — archiving {target} now...")
        try:
            print(json.dumps(archive_project(PROJECT), indent=2))
        except APIError as exc:
            if exc.status == 409:
                print("archive refused (409 — in-flight tasks still present):", exc.body)
            else:
                raise
    else:
        print(
            "\n(skipping archive — set RUN_ARCHIVE = True at the top of the "
            "file or call archive_project() to run the destructive flow)"
        )
