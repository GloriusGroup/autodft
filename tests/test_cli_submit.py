"""The CLI submit command falls back to the package's default headers."""

from __future__ import annotations

import json

import pytest
from sqlmodel import select
from typer.testing import CliRunner

from autodft.cli.main import app
from autodft.cli.submit import _read_smiles
from autodft.config import Settings
from autodft.db import get_session, reset_engine
from autodft.models.entrypoint import CalculationEntrypoint
from autodft.qm.orca.defaults import DEFAULT_HEADER_OPTIMIZATION, DEFAULT_HEADER_SINGLEPOINT
from tests.conftest import init_test_db

runner = CliRunner()


@pytest.fixture()
def db(tmp_path, monkeypatch, site_config):
    settings = Settings()
    settings.storage.data_path = str(tmp_path)
    reset_engine()
    init_test_db(settings)
    yield
    reset_engine()


def test_submit_uses_the_package_default_headers(db, site_config):
    result = runner.invoke(app, ["submit", "--config", str(site_config), "--smiles", "CCO", "--project", "p"])
    assert result.exit_code == 0, result.output
    with get_session() as session:
        entry = session.exec(select(CalculationEntrypoint)).one()
        assert entry.header_optimization == DEFAULT_HEADER_OPTIMIZATION
        assert entry.header_singlepoint == DEFAULT_HEADER_SINGLEPOINT


def test_densities_flags_reach_the_entrypoint(db, site_config):
    result = runner.invoke(app, [
        "submit", "--config", str(site_config), "--smiles", "CCO", "--project", "p",
        "--densities", "--no-spindens", "--density-grid", "50", "--eldens-file", "e.cube",
    ])
    assert result.exit_code == 0, result.output
    with get_session() as session:
        meta = json.loads(session.exec(select(CalculationEntrypoint)).one().request_metadata)
    assert meta["request_densities"] is True
    assert meta["density_spindens"] is False
    assert meta["density_grid"] == 50
    assert meta["density_eldens_file"] == "e.cube"


def test_nbo_flag_needs_a_configured_executable(db, site_config):
    result = runner.invoke(app, ["submit", "--config", str(site_config), "--smiles", "CCO", "--project", "p", "--nbo"])
    assert result.exit_code == 1
    assert "nbo_exe" in result.output


def test_nbo_is_refused_before_the_smiles_as_in_a_batch(db, site_config):
    result = runner.invoke(app, ["submit", "--config", str(site_config), "--smiles", "C1CC", "--project", "p", "--nbo"])
    assert result.exit_code == 1
    assert "nbo_exe" in result.output


def test_nbo_flag_reaches_the_entrypoint_when_configured(db, tmp_path, site_config):
    config = tmp_path / "config.toml"
    config.write_text(site_config.read_text() + '[orca]\nnbo_exe = "/path/to/nbo7.i8.exe"\n')
    result = runner.invoke(app, [
        "submit", "--smiles", "CCO", "--project", "p",
        "--nbo", "--nbo-keywords", "BNDIDX", "--config", str(config),
    ])
    assert result.exit_code == 0, result.output
    with get_session() as session:
        meta = json.loads(session.exec(select(CalculationEntrypoint)).one().request_metadata)
    assert meta["request_singlepoint_nbo"] is True
    assert meta["nbo_keywords"] == "BNDIDX"


def test_config_selects_the_database_too(tmp_path):
    """M4: --config must not leave get_session() resolving the default DB."""
    reset_engine()
    other_data = tmp_path / "otherdb"
    config = tmp_path / "config.toml"
    config.write_text(f'[storage]\ndata_path = "{other_data}"\n')
    result = runner.invoke(app, [
        "submit", "--smiles", "CCO", "--project", "p", "--config", str(config),
    ])
    assert result.exit_code == 0, result.output
    assert (other_data / "autodft.db").exists()
    with get_session() as session:
        entry = session.exec(select(CalculationEntrypoint)).one()
    assert entry.smiles == "CCO"
    reset_engine()


def test_submit_batch_densities_and_nbo_flags(db, tmp_path, site_config):
    config = tmp_path / "config.toml"
    config.write_text(site_config.read_text() + '[orca]\nnbo_exe = "/path/to/nbo7.i8.exe"\n')
    csv_file = tmp_path / "mols.csv"
    csv_file.write_text("CCO\nCCN\n")
    result = runner.invoke(app, [
        "submit", "--file", str(csv_file), "--project", "p",
        "--densities", "--nbo", "--config", str(config),
    ])
    assert result.exit_code == 0, result.output
    with get_session() as session:
        entries = session.exec(select(CalculationEntrypoint)).all()
    assert len(entries) == 2
    for entry in entries:
        meta = json.loads(entry.request_metadata)
        assert meta["request_densities"] is True
        assert meta["request_singlepoint_nbo"] is True


@pytest.mark.parametrize("fmt", ["csv", "json"])
def test_export_of_an_empty_project_says_nothing_to_export(db, tmp_path, fmt, site_config):
    out = tmp_path / f"old.{fmt}"
    out.write_text("old\n", encoding="utf-8")
    result = runner.invoke(app, ["export", "--config", str(site_config), "--project", "nho/none", "--format", fmt, "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert "Nothing to export" in result.output and "Exported to" not in result.output
    assert not out.exists()


@pytest.mark.parametrize("fmt", ["csv", "json"])
def test_export_of_an_archived_project_keeps_its_file(db, tmp_path, fmt, site_config):
    from autodft.models.molecule import Molecule

    with get_session() as session:
        session.add(Molecule(smiles="CCO", project_name="nho/arch", archived=True))
        session.commit()
    out = tmp_path / f"kept.{fmt}"
    out.write_text("kept\n", encoding="utf-8")
    result = runner.invoke(app, ["export", "--config", str(site_config), "--project", "nho/arch", "--format", fmt, "-o", str(out)])
    assert result.exit_code == 1
    assert "archived" in result.output
    assert out.read_text(encoding="utf-8") == "kept\n"


@pytest.mark.parametrize("kind", ["archive", "export_files"])
def test_exports_wait_for_a_running_project_job(db, tmp_path, kind, site_config):
    from autodft.models import Molecule, ProjectJob, ProjectJobKind, ProjectJobStatus

    with get_session() as session:
        session.add(Molecule(smiles="CCO", project_name="nho/busy"))
        job = ProjectJob(qualified_name="nho/busy", kind=ProjectJobKind(kind), status=ProjectJobStatus.running)
        session.add(job)
        session.commit()
        job_id = job.id
    out = tmp_path / "kept.csv"
    out.write_text("kept\n", encoding="utf-8")
    config = ["--config", str(site_config)]
    commands = [["export", *config, "--project", "nho/busy", "-o", str(out)],
                ["export", *config, "--project", "nho/busy", "--format", "files", "-o", str(tmp_path / "tree")]]
    for args in commands:
        result = runner.invoke(app, args)
        assert result.exit_code == 1, result.output
        assert ("Export and Delete is running" if kind == "archive" else "export_files job") in result.output
    assert out.read_text(encoding="utf-8") == "kept\n" and not (tmp_path / "tree").exists()

    with get_session() as session:
        session.get(ProjectJob, job_id).status = ProjectJobStatus.failed
        session.commit()
    for args in commands:
        assert runner.invoke(app, args).exit_code == 0


def _entries():
    with get_session() as session:
        return session.exec(select(CalculationEntrypoint)).all()


def _project(name):
    from autodft import accounts

    with get_session() as session:
        return accounts.get_project(session, name)


@pytest.mark.parametrize("smiles", ["not-a-smiles", "C" * 600])
def test_submit_refuses_a_smiles_the_api_refuses(db, site_config, smiles):
    result = runner.invoke(app, ["submit", "--config", str(site_config), "--smiles", smiles, "--project", "p"])
    assert result.exit_code == 1, result.output
    assert _entries() == [] and _project("admin/p") is None


@pytest.mark.parametrize("text, expected", [
    ("smiles\nFc1ccccc1\nCCO\n", ["Fc1ccccc1", "CCO"]),
    ("SMILES\r\nCCO\r\n", ["CCO"]),
    ("name,Smiles\nethanol,CCO\n", ["CCO"]),
    ("CCO\nCCN\n", ["CCO", "CCN"]),
])
def test_a_smiles_header_is_read_as_one(tmp_path, text, expected):
    csv_file = tmp_path / "m.csv"
    csv_file.write_bytes(text.encode())
    assert _read_smiles(csv_file) == expected


def test_submit_batch_queues_nothing_when_one_line_is_refused(db, site_config, tmp_path):
    csv_file = tmp_path / "m.csv"
    csv_file.write_text("CCO\nnot-a-smiles\nCCN\n")
    result = runner.invoke(app, ["submit", "--config", str(site_config), "--file", str(csv_file),
                                 "--project", "p"])
    assert result.exit_code == 1
    assert "not-a-smiles" in result.output
    assert _entries() == [] and _project("admin/p") is None


@pytest.mark.parametrize("args", [["--priority", "0"], ["--priority", "1001"], ["--max-conformers-s0", "-1"]])
def test_submit_bounds_priority_and_conformers(db, site_config, args):
    result = runner.invoke(app, ["submit", "--config", str(site_config), "--smiles", "CCO", "--project", "p", *args])
    assert result.exit_code == 1, result.output
    assert _entries() == []


def test_submit_waits_for_a_running_project_job(db, site_config):
    from autodft.models import ProjectJob, ProjectJobKind, ProjectJobStatus

    with get_session() as session:
        session.add(ProjectJob(qualified_name="admin/p", kind=ProjectJobKind.archive, status=ProjectJobStatus.running))
        session.commit()
    result = runner.invoke(app, ["submit", "--config", str(site_config), "--smiles", "CCO", "--project", "p"])
    assert result.exit_code == 1
    assert "Export and Delete is running" in result.output
    assert _entries() == []


def test_a_refused_header_file_creates_no_project(db, site_config, tmp_path):
    result = runner.invoke(app, ["submit", "--config", str(site_config), "--smiles", "CCO", "--project", "p",
                                 "--header-opt", str(tmp_path / "missing.inp")])
    assert result.exit_code == 1
    assert _project("admin/p") is None


def test_submit_refuses_a_conflict_with_an_existing_molecule(db, site_config):
    from autodft.models import Molecule

    with get_session() as session:
        session.add(Molecule(smiles="c1ccccc1", project_name="admin/p"))
        session.commit()
    result = runner.invoke(app, ["submit", "--config", str(site_config), "--smiles", "c1ccccc1", "--project", "p",
                                 "--uvvis"])
    assert result.exit_code == 1, result.output
    assert _entries() == []


def test_it_lands_in_the_named_users_namespace(db, site_config):
    from autodft import accounts

    with get_session() as session:
        accounts.create_user(session, "mhoffmann")
    result = runner.invoke(app, ["submit", "--config", str(site_config), "--smiles", "CCO",
                                 "--project", "screening", "--user", "mhoffmann"])
    assert result.exit_code == 0, result.output
    meta = json.loads(_entries()[0].request_metadata)
    assert (meta["project_name"], meta["project_author"]) == ("mhoffmann/screening", "mhoffmann")
    assert _project("mhoffmann/screening") is not None


def test_an_unknown_user_is_refused(db, site_config):
    result = runner.invoke(app, ["submit", "--config", str(site_config), "--smiles", "CCO",
                                 "--project", "screening", "--user", "nobody"])
    assert result.exit_code == 1
    assert "No user named" in result.output and _entries() == []


@pytest.mark.parametrize("args", [["--extend", "--request-t1"], ["--reactants", "1", "--products", "2"]])
def test_user_cannot_reach_another_users_project(db, site_config, args):
    from autodft import accounts
    from autodft.models import Molecule

    with get_session() as session:
        accounts.create_user(session, "alice")
        bob, _ = accounts.create_user(session, "bob")
        accounts.get_or_create_project(session, bob, "x")
        session.add(Molecule(smiles="CCO", project_name="bob/x"))
        session.commit()
    result = runner.invoke(app, ["submit", "--config", str(site_config), "--project", "bob/x", "--user", "alice",
                                 "--json", *args])
    assert result.exit_code == 1, result.output
    assert json.loads(result.output)["code"] == "not_found"
    assert _entries() == []



def test_sp_and_vert_ex_reach_the_request_only_when_given(db, site_config, monkeypatch):
    from autodft.cli import submit

    seen, real = [], submit.submit_request
    stages = {"request_singlepoint", "request_singlepoint_vertical_excitations"}
    monkeypatch.setattr(submit, "submit_request",
                        lambda *a, **k: seen.append(real(*a, **k).model_fields_set & stages) or real(*a, **k))
    for args in ([], ["--sp"], ["--no-vert-ex"]):
        result = runner.invoke(app, ["submit", "--config", str(site_config), "--smiles", "CCO", "--project", "p",
                                     "--dry-run", *args])
        assert result.exit_code == 0, result.output
    assert seen == [set(), {"request_singlepoint"}, {"request_singlepoint_vertical_excitations"}]
