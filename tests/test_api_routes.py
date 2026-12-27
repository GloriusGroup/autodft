"""Route behaviour fixed in the audit: grouped counts, CSRF, cookies, and the admin and download guards."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from autodft import accounts
from autodft.api.app import create_app
from autodft.config import Settings
from autodft.db import get_session, init_db, reset_engine
from autodft.models import ComputationHeader, ComputationTask, Molecule, MoleculeState, TaskStatus, TaskType


@pytest.fixture()
def env(tmp_path):
    settings = Settings()
    settings.storage.data_path = str(tmp_path)
    reset_engine()
    init_db(settings)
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
