"""Golden JSON of every dashboard REST endpoint on one seeded database (Tier 1 item 3 of the refactor).

The seed is real work: butanone through the whole pipeline on a FakeCluster, a project whose
optimisation fails, a failed and a queued entrypoint, and transition-state reactions walked
through their stages. Timestamps, temporary paths and API keys are normalised; nothing else is.

Regenerate after a reviewed change: ``REGEN_GOLDENS=1 pytest tests/test_rest_goldens.py``.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlmodel import col, select

GOLDENS = Path(__file__).parent / "fixtures" / "goldens"
REGEN = os.environ.get("REGEN_GOLDENS") == "1"

_ISO = re.compile(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(\.\d+)?([+-]\d\d:\d\d|Z)?")
_SECRET_KEYS = {"api_key", "api_key_prefix"}
# Disk sizes (some files hold the temporary path) and wall-clock durations.
_SIZE_KEYS = {"bytes", "bytes_freed", "freed_human", "comp_data_bytes", "comp_data_human", "export_bytes",
              "export_human", "total_bytes", "total_human", "human", "elapsed_seconds"}
# Keys a background thread may or may not have reached when the request answers.
_VOLATILE = {"disk_usage_start": {"state", "dirs_total", "dirs_done", "files", "measured_at"},
             "reset_database": {"state", "dirs_removed", "dirs_pending", "message"}}
_TEXT_INLINE = 4000

# (name, caller, method, route, values for the route's fields beyond the seeded ids, query, json body)
READS = [
    ("whoami_nho", "nho", "GET", "/api/whoami", {}, None, None),
    ("whoami_admin", "admin", "GET", "/api/whoami", {}, None, None),
    ("overview_nho", "nho", "GET", "/api/overview", {}, None, None),
    ("overview_admin", "admin", "GET", "/api/overview", {}, None, None),
    ("cluster", "nho", "GET", "/api/cluster", {}, None, None),
    ("molecules", "nho", "GET", "/api/molecules", {}, None, None),
    ("molecules_of_p", "admin", "GET", "/api/molecules", {}, "project=nho:p", None),
    ("molecule_detail", "nho", "GET", "/api/molecules/{molecule_id}", {}, None, None),
    ("molecule_detail_failed", "nho", "GET", "/api/molecules/{molecule_id}", {"molecule_id": "fail_molecule"},
     None, None),
    ("tasks", "nho", "GET", "/api/tasks", {}, "limit=500", None),
    ("tasks_failed", "nho", "GET", "/api/tasks", {}, "status=failed", None),
    ("tasks_bad_status", "nho", "GET", "/api/tasks", {}, "status=nope", None),
    ("jobs", "nho", "GET", "/api/jobs", {}, "limit=500", None),
    ("jobs_completed", "admin", "GET", "/api/jobs", {}, "status=COMPLETED&limit=3", None),
    ("queue", "nho", "GET", "/api/queue", {}, None, None),
    ("entrypoints_failed", "nho", "GET", "/api/entrypoints/failed", {}, None, None),
    ("projects_nho", "nho", "GET", "/api/projects", {}, None, None),
    ("projects_admin", "admin", "GET", "/api/projects", {}, None, None),
    ("project_p", "nho", "GET", "/api/projects/{name}", {}, None, None),
    ("project_fail", "nho", "GET", "/api/projects/{name}", {"name": "nho:fail"}, None, None),
    ("project_ts", "nho", "GET", "/api/projects/{name}", {"name": "nho:ts"}, None, None),
    ("molecules_detail", "nho", "GET", "/api/projects/{name}/molecules-detail", {}, None, None),
    ("sp_energies", "nho", "GET", "/api/projects/{name}/sp-energies", {}, None, None),
    ("sp_densities", "nho", "GET", "/api/projects/{name}/sp-densities", {}, None, None),
    ("density_not_requested", "nho", "POST", "/api/projects/{name}/densities/{task_id}/{kind}",
     {"task_id": "s0_singlepoint", "kind": "eldens"}, None, None),
    ("state_analysis", "nho", "GET", "/api/projects/{name}/state-analysis", {}, None, None),
    ("methods", "nho", "GET", "/api/projects/{name}/methods", {}, None, None),
    ("photophysics", "nho", "GET", "/api/projects/{name}/photophysics", {}, None, None),
    ("photophysics_molecule", "nho", "GET", "/api/projects/{name}/photophysics", {}, "molecule_id={molecule_id}",
     None),
    ("task_file_out", "nho", "GET", "/api/projects/{name}/tasks/{task_id}/files/{kind}",
     {"task_id": "s0_singlepoint", "kind": "out"}, None, None),
    ("task_file_xyz", "nho", "GET", "/api/projects/{name}/tasks/{task_id}/files/{kind}",
     {"task_id": "s0_optimization", "kind": "xyz"}, None, None),
    ("extend_info", "nho", "GET", "/api/projects/{name}/extend-info", {}, None, None),
    ("project_jobs_none", "nho", "GET", "/api/projects/{name}/jobs", {}, None, None),
    ("project_wipe_preview", "nho", "GET", "/api/projects/{name}/wipe-preview", {"name": "nho:fail"}, None, None),
    ("molecule_wipe_preview", "nho", "GET", "/api/molecules/{molecule_id}/wipe-preview", {}, None, None),
    ("wipe_status_admin", "admin", "GET", "/api/wipe-status", {}, None, None),
    ("wipe_status_nho", "nho", "GET", "/api/wipe-status", {}, None, None),
    ("advanced_defaults", "nho", "GET", "/api/advanced-defaults", {}, None, None),
    ("headers", "nho", "GET", "/api/headers", {}, None, None),
    ("headers_optimization", "admin", "GET", "/api/headers", {}, "kind=optimization&include_deleted=true", None),
    ("validate_smiles", "nho", "POST", "/api/validate-smiles", {}, None, {"smiles": "c1ccccc1O"}),
    ("validate_smiles_invalid", "nho", "POST", "/api/validate-smiles", {}, None, {"smiles": "C1CC"}),
    ("validate_smiles_batch", "nho", "POST", "/api/validate-smiles-batch", {}, None,
     {"smiles_list": ["CCO", "[Na+].[Cl-]", "XYZ"]}),
    ("admin_users", "admin", "GET", "/api/admin/users", {}, None, None),
    ("admin_users_refused", "nho", "GET", "/api/admin/users", {}, None, None),
    ("circuit_breaker", "admin", "GET", "/api/admin/circuit-breaker", {}, None, None),
    ("submission_hold", "admin", "GET", "/api/admin/submission-hold", {}, None, None),
    ("reset_preview", "admin", "GET", "/api/admin/reset-preview", {}, None, None),
    ("disk_usage_none", "admin", "GET", "/api/admin/disk-usage", {}, None, None),
    ("ts_species", "nho", "GET", "/api/projects/{name}/ts/species", {"name": "nho:ts"}, None, None),
    ("ts_candidates", "nho", "GET", "/api/projects/{name}/ts/candidates", {"name": "nho:ts"},
     "reactants={hcn}", None),
    ("ts_preview", "nho", "POST", "/api/projects/{name}/ts/preview", {"name": "nho:ts"}, None,
     {"reactants": ["hcn"], "products": ["hnc"]}),
    ("ts_list", "nho", "GET", "/api/projects/{name}/ts", {"name": "nho:ts"}, None, None),
    ("ts_detail_done", "nho", "GET", "/api/projects/{name}/ts/{reaction_id}", {"name": "nho:ts"}, None, None),
    ("ts_detail_failed", "nho", "GET", "/api/projects/{name}/ts/{reaction_id}",
     {"name": "nho:ts", "reaction_id": "failed_reaction"}, None, None),
    ("ts_delete_preview", "nho", "GET", "/api/projects/{name}/ts/{reaction_id}/delete-preview",
     {"name": "nho:ts"}, None, None),
    ("ts_file_xyz", "nho", "GET", "/api/projects/{name}/ts/{reaction_id}/files/{kind}",
     {"name": "nho:ts", "kind": "xyz"}, None, None),
    ("ts_file_out", "nho", "GET", "/api/projects/{name}/ts/{reaction_id}/files/{kind}",
     {"name": "nho:ts", "kind": "out"}, None, None),
    ("ts_file_mep", "nho", "GET", "/api/projects/{name}/ts/{reaction_id}/files/{kind}",
     {"name": "nho:ts", "kind": "mep"}, None, None),
]


# -- seeding ---------------------------------------------------------------------


def _initial_xyz(smiles: str) -> str:
    from tests.fakes import BUTANONE_XYZ

    if smiles == "C1CC1":
        raise ValueError("embedding failed (seeded)")
    return BUTANONE_XYZ


class _NoSlurm:
    def cancel_many(self, slurm_ids, timeout=None):
        return len(slurm_ids)


def _seed_ts(client, keys, settings, root, record) -> dict:
    """nho/ts: HCN and HNC species, one reaction walked to done, one whose NEB failed twice."""
    from autodft.db import get_session
    from autodft.engine import transition_states as ts
    from autodft.models import ComputationTask, MoleculeState, TsReaction
    from tests.test_ts_api import _species
    from tests.test_ts_engine import TS_XYZ, _fail_task, _finish, _judge, _moved, _tasks

    with get_session() as session:
        ids = {name: _species(session, name, smiles, project="nho/ts")
               for name, smiles in (("hcn", "C#N"), ("hnc", "[C-]#[NH+]"))}
        session.commit()
    url = "/api/projects/nho:ts/ts"
    done = record("ts_create", client.post(url, json={"reactants": [ids["hcn"]], "products": [ids["hnc"]]},
                                           headers=keys["nho"]))["body"]["created"][0]["id"]
    failed = record("ts_create_list", client.post(url, json={"reactions": [
        {"reactants": [ids["hnc"]], "products": [ids["hcn"]]}]}, headers=keys["nho"]))["body"]["created"][0]["id"]
    work = root / "ts_jobs"

    def tick(session):
        ts.advance_transition_states(session, settings)
        session.commit()

    with get_session() as session:
        reaction = session.get(TsReaction, done)
        tick(session)
        [neb] = _tasks(session, reaction, "neb")
        _finish(session, neb, work, TS_XYZ, files={ts.NEB_CI_XYZ: _moved(TS_XYZ, [2], [0.05, 0, 0]),
                                                   "input_MEP_trj.xyz": "MEP\n", "output.out": "NEB OUT\n"})
        tick(session)
        [opt] = _tasks(session, reaction, "ts_opt")
        _judge(session, opt, "ts_opt", work)
        tick(session)
        [irc] = _tasks(session, reaction, "irc")
        _judge(session, irc, "ts_irc", work)
        tick(session)
        [goat] = _tasks(session, reaction, "confsearch")
        other = _moved(TS_XYZ, [1], [0, 1.0, 0])
        _finish(session, goat, work, conformers=[(TS_XYZ, 0.0), (other, 1.0)])
        tick(session)
        [conf] = _tasks(session, reaction, "conf_opt")
        _finish(session, conf, work, other, energy=-93.2, record={"energy": -93.2, "free_energy_correction": 0.01})
        tick(session)
        for sp, energy in zip(_tasks(session, reaction, "singlepoint"), (-93.5, -93.4)):
            _finish(session, sp, work, record={"energy": energy})
        tick(session)
        assert (reaction.stage, reaction.status) == ("done", "successful"), reaction.error

        reaction = session.get(TsReaction, failed)
        tick(session)
        [neb] = _tasks(session, reaction, "neb")
        _fail_task(session, neb, work, "['NEB Convergence']")
        tick(session)
        _fail_task(session, _tasks(session, reaction, "neb")[1], work, "['TS Mode Too Soft']")
        tick(session)
        assert reaction.status == "failed"
        # The TS host molecules' tasks are all settled: no tick of the FakeCluster builds them.
        assert not session.exec(select(ComputationTask).join(MoleculeState).where(
            col(ComputationTask.status).in_(["created", "pending"]))).all()
    return {"reaction_id": done, "failed_reaction": failed, **ids}


@pytest.fixture(scope="module")
def seeded(tmp_path_factory):
    from fastapi.testclient import TestClient

    from autodft import accounts
    from autodft.analysis import spectroscopy, state_analysis
    from autodft.api import admin_ops
    from autodft.api.app import create_app
    from autodft.api.routes import admin as admin_routes
    from autodft.db import get_session
    from autodft.engine import entrypoint_processor
    from autodft.extraction import extractor
    from autodft.extraction.extractor import ConformerResult
    from autodft.models import ComputationTask, Molecule, MoleculeState, TaskType
    from tests.fakes import fake_cluster, run_until_idle

    root = tmp_path_factory.mktemp("goldens")
    mp = pytest.MonkeyPatch()
    mp.setattr(entrypoint_processor, "_generate_initial_xyz", _initial_xyz)
    mp.setattr(admin_routes, "_admin_scheduler", lambda settings: _NoSlurm())
    mp.setattr(admin_ops, "_disk_usage", None)
    mp.setattr(admin_ops, "_removal", None)
    mp.setattr(state_analysis, "_ANALYSIS_CACHE", {})
    mp.setattr(spectroscopy, "_CACHE", {})
    real_results = extractor.extract_state_results

    def state_results(session, mol, state, *args, **kwargs):
        # The TS species have no jobs: each reports its optimisation as its one conformer.
        if mol.project_name != "nho/ts":
            return real_results(session, mol, state, *args, **kwargs)
        opt = session.exec(select(ComputationTask).where(ComputationTask.state_id == state.id,
                                                         ComputationTask.task_type == TaskType.optimization)).first()
        return [ConformerResult(molecule_id=mol.id, smiles=mol.smiles, state=state.description, conformer_index=1,
                                opt_task_id=opt.id, e_singlepoint=-1.0, e_combined=-0.9)]

    mp.setattr(extractor, "extract_state_results", state_results)
    recorded: dict = {}

    def record(name, response):
        recorded[name] = _snapshot(response, root)
        return {"body": response.json()} if "json" in response.headers.get("content-type", "") else {}

    try:
        with fake_cluster(root) as (worker, cluster, settings):
            with get_session() as session:
                keys = {"admin": {"X-AutoDFT-API-Key": accounts.rotate_api_key(
                    session, accounts.get_user_by_username(session, "admin"))}}
                nho, key = accounts.create_user(session, "nho", display_name="N. H.")
                for project in ("p", "ts"):
                    accounts.get_or_create_project(session, nho, project)
                keys["nho"] = {"X-AutoDFT-API-Key": key}
                session.commit()
            with TestClient(create_app(settings)) as client:
                full = {"project": "p", "request_t1": True, "request_ox": True, "request_red": True,
                        "request_spec_uvvis": True, "imag_freq_tolerance": -50}
                record("submit_batch", client.post("/api/submit-batch", headers=keys["nho"], json={
                    **full, "smiles_list": ["CCC(C)=O", "not a smiles"]}))
                record("submit_batch_failing", client.post("/api/submit-batch", headers=keys["nho"], json={
                    "project": "fail", "smiles_list": ["CCC(C)=O"], "skip_confsearch": True,
                    "request_singlepoint_vertical_excitations": False}))
                record("submit_unembeddable", client.post("/api/submit", headers=keys["nho"], json={
                    "project": "fail", "smiles": "C1CC1", "skip_confsearch": True}))
                run_until_idle(worker)
                ids = _seed_ts(client, keys, settings, root, record)
                with get_session() as session:
                    [mol] = session.exec(select(Molecule).where(Molecule.project_name == "nho/p")).all()
                    [failing] = session.exec(select(Molecule).where(Molecule.project_name == "nho/fail")).all()
                    s0 = session.exec(select(MoleculeState).where(MoleculeState.molecule_id == mol.id,
                                                                  MoleculeState.description == "S0")).one()
                    s0_tasks = {t.task_type.value: t.id for t in session.exec(
                        select(ComputationTask).where(ComputationTask.state_id == s0.id)).all()}
                ids.update(name="nho:p", molecule_id=mol.id, fail_molecule=failing.id,
                           s0_singlepoint=s0_tasks["singlepoint"], s0_optimization=s0_tasks["optimization"])
                yield SimpleNamespace(client=client, keys=keys, ids=ids, root=root, recorded=recorded)
    finally:
        mp.undo()


# -- snapshot and comparison -------------------------------------------------------


def _normalise(value, root: Path, masked: frozenset = frozenset()):
    if isinstance(value, dict):
        return {k: (f"<{k}>" if k in masked or (k in _SECRET_KEYS or k in _SIZE_KEYS) and v is not None
                    else _normalise(v, root, masked))
                for k, v in value.items()}
    if isinstance(value, list):
        return [_normalise(v, root, masked) for v in value]
    if isinstance(value, str):
        return _normalise_text(value, root)
    return value


def _normalise_text(text: str, root: Path) -> str:
    for path in {str(root.resolve()), str(root)}:
        text = text.replace(path, "<tmp>")
    return _ISO.sub("<datetime>", text)


def _snapshot(response, root: Path, masked: frozenset = frozenset()) -> dict:
    """Status, content type, the headers a client reads, and the normalised body (*masked* keys hidden)."""
    kind = response.headers.get("content-type", "")
    out = {"status": response.status_code, "content_type": kind}
    headers = {k: _normalise_text(response.headers[k], root)
               for k in ("x-total-count", "content-disposition") if k in response.headers}
    if headers:
        out["headers"] = headers
    if "json" in kind:
        out["body"] = _normalise(response.json(), root, masked)
    else:
        text = _normalise_text(response.text, root)
        out["body"] = text if len(text) <= _TEXT_INLINE else {
            "sha256": hashlib.sha256(text.encode()).hexdigest(), "length": len(text),
            "head": text[:400]}
    return out


def _check(name: str, snapshot: dict) -> list[str]:
    """[] when *snapshot* equals the golden *name* (written instead under REGEN_GOLDENS=1), else the diff."""
    path = GOLDENS / f"{name}.json"
    text = json.dumps(snapshot, indent=1, ensure_ascii=False) + "\n"
    if REGEN:
        GOLDENS.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return []
    if not path.exists():
        return [f"{name}: no golden {path.name}; run with REGEN_GOLDENS=1 to create it"]
    expected = path.read_text(encoding="utf-8")
    if expected == text:
        return []
    diff = difflib.unified_diff(expected.splitlines(), text.splitlines(),
                                f"goldens/{path.name}", "response", lineterm="", n=2)
    return [f"{name} differs from its golden:\n" + "\n".join(diff)]


def _assert_matches(name: str, snapshot: dict) -> None:
    problems = _check(name, snapshot)
    if problems:
        pytest.fail("\n\n".join(problems) + "\n\n(REGEN_GOLDENS=1 rewrites the goldens once a change is reviewed)",
                    pytrace=False)


def _url(route: str, fields: dict, ids: dict, query) -> str:
    values = {**ids, **{k: ids.get(v, v) for k, v in fields.items()}}
    url = route.format(**values)
    return url + ("?" + query.format(**values) if query else "")


def _body(body, ids: dict):
    if isinstance(body, dict):
        return {k: _body(v, ids) for k, v in body.items()}
    if isinstance(body, list):
        return [_body(v, ids) for v in body]
    return ids.get(body, body) if isinstance(body, str) and body in ("hcn", "hnc") else body


def _call(seeded, name, who, method, route, fields=None, query=None, body=None):
    url = _url(route, fields or {}, seeded.ids, query)
    kwargs = {"headers": seeded.keys[who]}
    if body is not None:
        kwargs["json"] = _body(body, seeded.ids)
    return _snapshot(seeded.client.request(method, url, **kwargs), seeded.root, frozenset(_VOLATILE.get(name, ())))


# -- the tests ---------------------------------------------------------------------


@pytest.mark.parametrize("name", ["submit_batch", "submit_batch_failing", "submit_unembeddable",
                                  "ts_create", "ts_create_list"])
def test_seeding_requests(seeded, name):
    _assert_matches(name, seeded.recorded[name])


@pytest.mark.parametrize("name, who, method, route, fields, query, body", READS, ids=[r[0] for r in READS])
def test_read(seeded, name, who, method, route, fields, query, body):
    _assert_matches(name, _call(seeded, name, who, method, route, fields, query, body))


def _wait_for_project_jobs(seeded, name: str) -> None:
    deadline = time.monotonic() + 60
    while seeded.client.get(f"/api/projects/{name}/jobs", headers=seeded.keys["admin"]).json()["active"]:
        assert time.monotonic() < deadline, f"{name}'s background job did not finish"
        time.sleep(0.05)


def _wait_for_disk_usage() -> None:
    from autodft.api import admin_ops

    admin_ops._disk_usage.join(60)


def _wait_for_file_removal() -> None:
    from autodft.api import admin_ops

    if admin_ops._removal is not None:
        admin_ops._removal.join(60)
    deadline = time.monotonic() + 60
    while admin_ops.current_operation() is not None:
        assert time.monotonic() < deadline, "the background file removal did not finish"
        time.sleep(0.05)


# Writes in order, each followed by what it changed; the last one empties the database.
WRITES = [
    ("submit", "nho", "POST", "/api/submit", {}, None,
     {"project": "p2", "smiles": "CCO", "request_ox": True, "priority": 10}),
    ("submit_refused", "nho", "POST", "/api/submit", {}, None, {"project": "p2", "smiles": "C1CC"}),
    ("submit_batch_empty", "nho", "POST", "/api/submit-batch", {}, None, {"project": "p2", "smiles_list": []}),
    ("queue_after_submit", "nho", "GET", "/api/queue", {}, None, None),
    ("extend", "nho", "POST", "/api/projects/{name}/extend", {}, None, {"request_spec_ir": True}),
    ("extend_refused", "nho", "POST", "/api/projects/{name}/extend", {}, None, {"orca_version": "6.1"}),
    ("export_csv", "nho", "POST", "/api/projects/{name}/export", {}, "format=csv", None),
    ("wait", "project_jobs", "nho:p"),
    ("project_jobs_after_export", "nho", "GET", "/api/projects/{name}/jobs", {}, None, None),
    ("job_detail", "nho", "GET", "/api/jobs/{job_id}", {"job_id": 1}, None, None),
    ("job_download", "nho", "GET", "/api/jobs/{job_id}/download", {"job_id": 1}, None, None),
    ("export_bad_format", "nho", "POST", "/api/projects/{name}/export", {}, "format=pdf", None),
    ("state_analysis_export", "nho", "POST", "/api/projects/{name}/state-analysis/export", {}, None, None),
    ("wait", "project_jobs", "nho:p"),
    ("job_detail_xlsx", "nho", "GET", "/api/jobs/{job_id}", {"job_id": 2}, None, None),
    ("header_create", "admin", "POST", "/api/headers", {}, None,
     {"header_text": "! B3LYP def2-SVP\n", "kind": "singlepoint", "description": "golden"}),
    ("header_update", "admin", "PUT", "/api/headers/{header_id}", {"header_id": "new_header"}, None,
     {"description": "golden, renamed"}),
    ("header_delete", "admin", "DELETE", "/api/headers/{header_id}", {"header_id": "new_header"}, None, None),
    ("user_create", "admin", "POST", "/api/admin/users", {}, None, {"username": "eve", "display_name": "Eve"}),
    ("user_rotate_key", "admin", "POST", "/api/admin/users/{username}/rotate-key", {"username": "eve"}, None, None),
    ("user_deactivate", "admin", "POST", "/api/admin/users/{username}", {"username": "eve"}, None,
     {"active": False}),
    ("hold", "admin", "POST", "/api/admin/submission-hold", {}, None, {"reason": "golden maintenance"}),
    ("cluster_held", "nho", "GET", "/api/cluster", {}, None, None),
    ("hold_release", "admin", "POST", "/api/admin/submission-hold/release", {}, None, None),
    ("breaker_reset", "admin", "POST", "/api/admin/circuit-breaker/reset", {}, None, {"owner": "nho"}),
    ("disk_usage_start", "admin", "POST", "/api/admin/disk-usage", {}, None, None),
    ("wait", "disk_usage"),
    ("disk_usage", "admin", "GET", "/api/admin/disk-usage", {}, None, None),
    ("ts_retry", "nho", "POST", "/api/projects/{name}/ts/{reaction_id}/retry",
     {"name": "nho:ts", "reaction_id": "failed_reaction"}, None, None),
    ("ts_retry_refused", "nho", "POST", "/api/projects/{name}/ts/{reaction_id}/retry", {"name": "nho:ts"}, None,
     None),
    ("ts_create_refused", "nho", "POST", "/api/projects/{name}/ts", {"name": "nho:ts"}, None,
     {"reactants": ["hcn"], "products": ["hcn"]}),
    ("ts_delete_mismatch", "nho", "POST", "/api/projects/{name}/ts/{reaction_id}/delete",
     {"name": "nho:ts", "reaction_id": "failed_reaction"}, None, {"confirm": "nope"}),
    ("ts_delete", "nho", "POST", "/api/projects/{name}/ts/{reaction_id}/delete",
     {"name": "nho:ts", "reaction_id": "failed_reaction"}, None, {"confirm": "ts_host_smiles"}),
    ("wait", "file_removal"),
    ("ts_list_after_delete", "nho", "GET", "/api/projects/{name}/ts", {"name": "nho:ts"}, None, None),
    ("reassign", "admin", "POST", "/api/admin/projects/{name}/reassign", {"name": "nho:fail"}, None,
     {"owner": "eve"}),
    ("molecule_wipe_mismatch", "admin", "POST", "/api/molecules/{molecule_id}/wipe",
     {"molecule_id": "fail_molecule"}, None, {"confirm": "C"}),
    ("molecule_wipe", "admin", "POST", "/api/molecules/{molecule_id}/wipe", {"molecule_id": "fail_molecule"},
     None, {"confirm": "CCC(C)=O"}),
    ("wait", "file_removal"),
    ("project_wipe", "admin", "POST", "/api/projects/{name}/wipe", {"name": "eve:fail"}, None,
     {"confirm": "eve/fail"}),
    ("wait", "file_removal"),
    ("archive_mismatch", "nho", "POST", "/api/projects/{name}/archive", {}, None, {"confirm": "p"}),
    ("archive", "nho", "POST", "/api/projects/{name}/archive", {}, None, {"confirm": "nho/p"}),
    ("wait", "project_jobs", "nho:p"),
    ("project_p_archived", "nho", "GET", "/api/projects/{name}", {}, None, None),
    ("projects_after_writes", "admin", "GET", "/api/projects", {}, None, None),
    ("reset_mismatch", "admin", "POST", "/api/admin/reset-database", {}, None, {"confirm": "reset"}),
    ("reset_database", "admin", "POST", "/api/admin/reset-database", {}, None,
     {"confirm": "RESET THE DATABASE"}),
    ("wait", "file_removal"),
    ("overview_after_reset", "admin", "GET", "/api/overview", {}, None, None),
]


def test_writes(seeded):
    """Every write endpoint in order, each compared; all differences are reported together."""
    from autodft.db import get_session
    from autodft.models import ComputationHeader, Molecule, TsReaction

    problems = []
    for step in WRITES:
        if step[0] == "wait":
            {"project_jobs": lambda: _wait_for_project_jobs(seeded, step[2]),
             "disk_usage": _wait_for_disk_usage, "file_removal": _wait_for_file_removal}[step[1]]()
            continue
        name, who, method, route, fields, query, body = step
        if name == "header_update":
            with get_session() as session:
                seeded.ids["new_header"] = max(h.id for h in session.exec(select(ComputationHeader)).all())
        if name == "ts_delete":
            with get_session() as session:
                reaction = session.get(TsReaction, seeded.ids["failed_reaction"])
                body = {"confirm": session.get(Molecule, reaction.host_molecule_id).smiles}
        problems += _check(name, _call(seeded, name, who, method, route, fields, query, body))
    if problems:
        pytest.fail("\n\n".join(problems) + "\n\n(REGEN_GOLDENS=1 rewrites the goldens once a change is reviewed)",
                    pytrace=False)


def test_every_api_route_has_a_golden():
    """A new endpoint needs a golden here; HTML pages (/, /login, /logout) are not REST."""
    from autodft.api.routes import router

    routes = {(method, route.path) for route in router.routes if route.path.startswith("/api/")
              for method in route.methods}
    covered = {(spec[2], spec[3]) for spec in READS + [w for w in WRITES if w[0] != "wait"]}
    covered |= {("POST", "/api/submit-batch"), ("POST", "/api/projects/{name}/ts"), ("POST", "/api/submit")}
    assert sorted(routes - covered) == []
    assert sorted(covered - routes) == []
