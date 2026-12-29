"""Shared pytest fixtures for AutoDFT tests."""

from __future__ import annotations

import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional

import pytest
from sqlmodel import Session, SQLModel, create_engine

from autodft.models import (
    ComputationHeader,
    ComputationJob,
    ComputationTask,
    Molecule,
    MoleculeGeometry,
    MoleculeState,
    TaskStatus,
    TaskType,
)


_DB_TEMPLATE: Optional[Path] = None


@pytest.fixture(scope="session", autouse=True)
def _db_template(tmp_path_factory):
    """One database through a first-boot init_db, for init_test_db to copy."""
    global _DB_TEMPLATE
    from autodft.config import Settings
    from autodft.db import init_db, reset_engine

    settings = Settings()
    settings.storage.data_path = str(tmp_path_factory.mktemp("db_template"))
    reset_engine()
    init_db(settings)
    reset_engine()
    _DB_TEMPLATE = settings.data_path / "autodft.db"


def init_test_db(settings) -> None:
    """init_db on a copy of the template (the same rows as a first boot without its schema DDL), registered."""
    from autodft.config import set_active_settings
    from autodft.db import init_db

    set_active_settings(settings)

    target = settings.data_path / "autodft.db"
    if settings.database_url == f"sqlite:///{target}" and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_DB_TEMPLATE, target)
    init_db(settings)


@pytest.fixture()
def db(tmp_path):
    """A fresh file database in *tmp_path*, which it yields."""
    from autodft.config import Settings
    from autodft.db import reset_engine

    settings = Settings()
    settings.storage.data_path = str(tmp_path)
    reset_engine()
    init_test_db(settings)
    yield tmp_path
    reset_engine()


@contextmanager
def api_client(
    tmp_path, user: Optional[str] = None, project: Optional[str] = None,
    seed: Optional[Callable] = None, raise_server_exceptions: bool = True, nbo_exe: Optional[str] = None,
):
    """(client, auth headers, settings) of an app on a fresh database in *tmp_path*.

    The key is *user*'s (created, owning *project*), else admin's; *seed(session)* fills the database first.
    """
    from fastapi.testclient import TestClient

    from autodft import accounts
    from autodft.api.app import create_app
    from autodft.config import Settings
    from autodft.db import get_session, reset_engine

    settings = Settings()
    settings.storage.data_path = str(tmp_path)
    if nbo_exe is not None:
        settings.orca.nbo_exe = nbo_exe
    reset_engine()
    init_test_db(settings)
    try:
        with get_session(settings) as session:
            if user is None:
                key = accounts.rotate_api_key(session, accounts.get_user_by_username(session, "admin"))
            else:
                owner, key = accounts.create_user(session, user)
                if project is not None:
                    accounts.get_or_create_project(session, owner, project)
            if seed is not None:
                seed(session)
            session.commit()
        with TestClient(create_app(settings), raise_server_exceptions=raise_server_exceptions) as client:
            yield client, {"X-AutoDFT-API-Key": key}, settings
    finally:
        reset_engine()


@pytest.fixture(scope="session")
def empty_config(tmp_path_factory):
    path = tmp_path_factory.mktemp("config") / "empty.toml"
    path.write_text("")
    return path


@pytest.fixture(autouse=True)
def _no_repo_config(empty_config, monkeypatch):
    """A CLI call without --config must not read the checkout's real config (and its database)."""
    import autodft.config

    monkeypatch.setattr(autodft.config, "REPO_CONFIG", empty_config)
    monkeypatch.setattr(autodft.config, "_active_settings", autodft.config._active_settings)


@pytest.fixture()
def site_config(tmp_path, monkeypatch):
    """A config with data_path *tmp_path*, also the CLI's default --config."""
    import autodft.config

    path = tmp_path / "autodft-test.toml"
    path.write_text(f'[storage]\ndata_path = "{tmp_path}"\n')
    monkeypatch.setattr(autodft.config, "REPO_CONFIG", path)
    return path


@pytest.fixture()
def admin_identity():
    """The caller for tests that invoke route handlers directly.

    Handlers take their identity through a FastAPI dependency, which only
    resolves when the request goes through the app. Calling one as a plain
    function has to supply it.
    """
    from autodft.api.identity import Identity

    return Identity(username="admin", is_admin=True, user_id=None)


@pytest.fixture()
def engine():
    """Create an in-memory SQLite engine with all tables."""
    eng = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        echo=False,
    )
    SQLModel.metadata.create_all(eng)
    yield eng
    eng.dispose()


@pytest.fixture()
def session(engine):
    """Yield a transactional session connected to the in-memory database."""
    with Session(engine) as sess:
        yield sess


@pytest.fixture()
def sample_header(session: Session) -> ComputationHeader:
    """Insert and return a sample computation header."""
    header = ComputationHeader(
        header_text="! B3LYP def2-SVP Opt",
        description="Test optimisation header",
        validated=True,
    )
    session.add(header)
    session.commit()
    session.refresh(header)
    return header


@pytest.fixture()
def sample_molecule(session: Session) -> Molecule:
    """Insert and return a sample molecule."""
    mol = Molecule(
        smiles="c1ccccc1",
        project_name="test_project",
    )
    session.add(mol)
    session.commit()
    session.refresh(mol)
    return mol


@pytest.fixture()
def sample_state(
    session: Session, sample_molecule: Molecule, sample_header: ComputationHeader
) -> MoleculeState:
    """Insert and return a sample molecule state linked to sample_molecule."""
    state = MoleculeState(
        molecule_id=sample_molecule.id,
        description="S0",
        multiplicity=1,
        charge=0,
        confsearch_header_id=sample_header.id,
        optimization_header_id=sample_header.id,
        singlepoint_header_id=sample_header.id,
    )
    session.add(state)
    session.commit()
    session.refresh(state)
    return state


@pytest.fixture()
def sample_geometry(session: Session, sample_state: MoleculeState) -> MoleculeGeometry:
    """Insert and return a sample geometry for the sample state."""
    geom = MoleculeGeometry(
        state_id=sample_state.id,
        xyz_data="C  0.0  0.0  0.0\nH  1.0  0.0  0.0",
        energy=-230.5,
        label="initial",
    )
    session.add(geom)
    session.commit()
    session.refresh(geom)
    return geom


@pytest.fixture()
def sample_task(
    session: Session,
    sample_state: MoleculeState,
    sample_header: ComputationHeader,
    sample_geometry: MoleculeGeometry,
) -> ComputationTask:
    """Insert and return a sample task linked to the sample state."""
    task = ComputationTask(
        task_type=TaskType.optimization,
        status=TaskStatus.created,
        state_id=sample_state.id,
        header_id=sample_header.id,
        input_geometry_id=sample_geometry.id,
    )
    session.add(task)
    session.commit()
    session.refresh(task)
    return task


@pytest.fixture()
def sample_job(session: Session, sample_task: ComputationTask) -> ComputationJob:
    """Insert and return a sample job linked to the sample task."""
    job = ComputationJob(
        task_id=sample_task.id,
        attempt=1,
        slurm_jobid=12345,
        slurm_status="RUNNING",
    )
    session.add(job)
    session.commit()
    session.refresh(job)
    return job

