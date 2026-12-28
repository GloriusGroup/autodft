"""Route behaviour fixed in the audit: grouped counts, CSRF, cookies, and the admin and download guards."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from autodft import accounts
from autodft.api.app import create_app
from autodft.config import Settings
from autodft.db import get_session, reset_engine
from autodft.models import ComputationHeader, ComputationTask, Molecule, MoleculeState, TaskStatus, TaskType
from tests.conftest import init_test_db


@pytest.fixture()
def env(tmp_path):
    settings = Settings()
    settings.storage.data_path = str(tmp_path)
    reset_engine()
    init_test_db(settings)
    with get_session(settings) as session:
        admin = accounts.get_user_by_username(session, "admin")
        admin_key = accounts.rotate_api_key(session, admin)
        owner, owner_key = accounts.create_user(session, "owner")
        accounts.get_or_create_project(session, owner, "p")
        accounts.get_or_create_project(session, owner, "q")
        header = ComputationHeader(header_text="! B3LYP def2-SVP")
        session.add(header)
        session.flush()
        statuses = {"owner/p": [TaskStatus.failed, TaskStatus.successful, TaskStatus.successful],
                    "owner/q": [TaskStatus.created]}
        for project, task_statuses in statuses.items():
            mol = Molecule(smiles="CCO", project_name=project, archived=project == "owner/q")
            session.add(mol)
            session.flush()
            for description in ("S0", "T1"):
                state = MoleculeState(molecule_id=mol.id, description=description, multiplicity=1, charge=0)
                session.add(state)
                session.flush()
            for status in task_statuses:
                session.add(ComputationTask(state_id=state.id, header_id=header.id,
                                            task_type=TaskType.optimization, status=status))
        session.commit()
    app = create_app(settings)
    with TestClient(app) as client:
        yield {"client": client, "settings": settings, "tmp_path": tmp_path,
               "admin": {"X-AutoDFT-API-Key": admin_key}, "owner": {"X-AutoDFT-API-Key": owner_key},
               "admin_key": admin_key, "owner_key": owner_key}
    reset_engine()


def test_projects_lists_grouped_counts(env):
    reply = env["client"].get("/api/projects", headers=env["owner"]).json()
    assert reply == [
        {"name": "owner/p", "molecules": 1, "tasks_total": 3, "tasks_failed": 1, "tasks_successful": 2,
         "archived": False, "protected": False},
        {"name": "owner/q", "molecules": 1, "tasks_total": 1, "tasks_failed": 0, "tasks_successful": 0,
         "archived": True, "protected": False},
    ]


def test_molecules_reports_state_counts(env):
    reply = env["client"].get("/api/molecules", headers=env["owner"]).json()
    assert [m["state_count"] for m in reply] == [2, 2]


def test_advanced_defaults_reports_the_submit_default_tolerance(env):
    reply = env["client"].get("/api/advanced-defaults", headers=env["owner"]).json()
    assert reply["imag_freq_tolerance"] == 0.0


def test_the_dashboard_versions_its_static_files(env):
    import re

    html = env["client"].get("/", headers=env["owner"]).text
    versions = set(re.findall(r'/static/[\w.]+\?v=(\w*)"', html))
    assert len(versions) == 1 and versions.pop().isdigit()


def test_a_user_is_deactivated_by_a_json_body(env):
    client = env["client"]
    reply = client.post("/api/admin/users/owner", headers=env["admin"], json={"active": False})
    assert reply.status_code == 200 and reply.json()["active"] is False
    assert client.post("/api/admin/users/owner", headers=env["admin"], json={"activ": True}).status_code == 422


def _login(client, username: str, key: str) -> None:
    reply = client.post("/login", data={"username": username, "password": key}, follow_redirects=False)
    assert reply.status_code == 303


def test_a_cookie_post_needs_the_csrf_header(env):
    client = env["client"]
    _login(client, "admin", env["admin_key"])
    assert client.post("/api/admin/submission-hold/release").status_code == 403
    assert client.post("/api/admin/submission-hold/release",
                       headers={"X-Requested-With": "autodft"}).status_code == 200
    assert client.get("/api/whoami").status_code == 200


def test_an_api_key_post_needs_no_csrf_header(env):
    assert env["client"].post("/api/admin/submission-hold/release", headers=env["admin"]).status_code == 200


def test_the_session_cookie_is_secure_only_over_https(env):
    from autodft.api.auth import COOKIE_NAME

    for base, secure in (("http://lan", False), ("https://lan", True)):
        client = TestClient(env["client"].app, base_url=base)
        reply = client.post("/login", data={"username": "owner", "password": env["owner_key"]},
                            follow_redirects=False)
        cookie = reply.headers["set-cookie"]
        assert cookie.startswith(COOKIE_NAME) and ("secure" in cookie.lower()) is secure


@pytest.mark.parametrize("path", ["/login-as", "/logout-all", "/loginx"])
def test_only_the_exact_sign_in_paths_are_public(env, path):
    reply = TestClient(env["client"].app).get(path, follow_redirects=False)
    assert reply.status_code == 303 and reply.headers["location"].startswith("/login?next=")


def test_the_breaker_listing_checks_admin_in_the_handler():
    from fastapi import HTTPException

    from autodft.api.identity import Identity
    from autodft.api.routes.admin import api_circuit_breaker_status

    with pytest.raises(HTTPException) as caught:
        api_circuit_breaker_status(Identity(username="owner", is_admin=False, user_id=2))
    assert caught.value.status_code == 403


def test_a_download_outside_the_export_root_is_refused(env, tmp_path):
    import json

    from autodft.models import ProjectJob, ProjectJobKind, ProjectJobStatus

    secret = tmp_path / "secret.txt"
    secret.write_text("not an export")
    with get_session() as session:
        job = ProjectJob(qualified_name="owner/p", kind=ProjectJobKind.export_csv,
                         status=ProjectJobStatus.successful,
                         result_json=json.dumps({"path": str(secret), "downloadable": True}))
        session.add(job)
        session.commit()
        job_id = job.id
    reply = env["client"].get(f"/api/jobs/{job_id}/download", headers=env["owner"])
    assert reply.status_code == 404
    assert "not an export" not in reply.text


def test_deleted_headers_are_listed_for_admin_only(env):
    with get_session() as session:
        session.add(ComputationHeader(header_text="! PBE def2-SVP", deleted=True))
        session.commit()
    client = env["client"]

    def deleted(who):
        reply = client.get("/api/headers", params={"include_deleted": "true"}, headers=env[who]).json()
        return [h for h in reply["custom"] if h["deleted"]]

    assert deleted("owner") == []
    assert len(deleted("admin")) == 1


@pytest.mark.parametrize("path, body", [("/api/submit", {"smiles": "CCO"}),
                                        ("/api/submit-batch", {"smiles_list": ["CCO"]})])
def test_an_unknown_header_id_is_refused_not_defaulted(env, path, body):
    from sqlmodel import select

    from autodft.models import CalculationEntrypoint

    reply = env["client"].post(path, headers=env["owner"],
                               json={**body, "project": "p", "header_optimization_id": 9999})
    assert reply.status_code == 400
    assert "header #9999 does not exist" in reply.json()["detail"]
    with get_session() as session:
        assert session.exec(select(CalculationEntrypoint)).all() == []


@pytest.mark.parametrize("path, body", [("/api/submit", {"smiles": "CCN"}),
                                        ("/api/submit-batch", {"smiles_list": ["CCN"]}),
                                        ("/api/projects/owner:p/extend", {"smiles_list": ["CCO"],
                                                                          "request_spec_ir": True})])
def test_a_submission_during_a_wipe_of_its_project_is_refused(env, path, body):
    from sqlmodel import select

    from autodft.api import project_jobs
    from autodft.models import CalculationEntrypoint

    with project_jobs.wiping("owner/p"):
        reply = env["client"].post(path, headers=env["owner"], json={**body, "project": "p"})
    assert reply.status_code == 409, reply.text
    assert "being wiped" in reply.json()["detail"]
    with get_session() as session:
        assert session.exec(select(CalculationEntrypoint)).all() == []


def test_a_refused_batch_creates_no_project(env):
    reply = env["client"].post("/api/submit-batch", headers=env["owner"],
                               json={"smiles_list": ["not-a-smiles"], "project": "fresh"})
    assert reply.json()["counts"] == {"queued": 0, "rejected": 1}
    with get_session() as session:
        assert accounts.get_project(session, "owner/fresh") is None
