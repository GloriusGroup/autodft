"""TS reactions through autodft submit and search."""

from __future__ import annotations

import pytest
from sqlmodel import select
from typer.testing import CliRunner

from autodft import accounts
from autodft.cli.main import app
from autodft.config import Settings
from autodft.db import get_session, reset_engine
from autodft.models import Molecule
from autodft.models.ts_reaction import TsReaction
from tests.conftest import init_test_db
from tests.test_ts_api import PROJECT, _conformers, _species  # noqa: F401

runner = CliRunner()


@pytest.fixture()
def ids(tmp_path, monkeypatch, site_config):
    monkeypatch.setenv("COLUMNS", "200")  # rich wraps the table otherwise
    settings = Settings()
    settings.storage.data_path = str(tmp_path)
    reset_engine()
    init_test_db(settings)
    with get_session() as session:
        user, _ = accounts.create_user(session, "nho")
        accounts.get_or_create_project(session, user, "p")
        out = {name: _species(session, name, smiles) for name, smiles in (
            ("hcn", "C#N"), ("hnc", "[C-]#[NH+]"), ("butadiene", "C=CC=C"), ("ethylene", "C=C"),
            ("cyclohexene", "C1=CCCCC1"))}
        session.commit()
    yield out
    reset_engine()


def _reactions() -> list:
    with get_session() as session:
        return session.exec(select(TsReaction).order_by(TsReaction.id)).all()


def test_create_one_reaction_and_list_it(ids, site_config):
    result = runner.invoke(app, ["submit", "--config", str(site_config), "--project", "p", "--user", "nho",
                                 "--reactants", f"{ids['butadiene']},{ids['ethylene']}",
                                 "--products", str(ids["cyclohexene"]), "--mult", "1"])
    assert result.exit_code == 0, result.output
    [reaction] = _reactions()
    assert (reaction.project_name, reaction.multiplicity, reaction.stage) == (PROJECT, 1, "mapping")
    result = runner.invoke(app, ["search", "reactions", "--config", str(site_config), "--project", PROJECT])
    assert result.exit_code == 0, result.output
    assert "C=CC=C.C=C>>C1=CCCCC1" in result.output and "mapping" in result.output


def test_create_refuses_and_creates_nothing(ids, site_config):
    result = runner.invoke(app, ["submit", "--config", str(site_config), "--project", PROJECT,
                                 "--reactants", str(ids["hcn"]), "--products", str(ids["hnc"]), "--mult", "3"])
    assert result.exit_code == 1
    assert "multiplicity 3 is not one of the allowed [1]" in result.output and "Nothing created" in result.output
    assert _reactions() == []


def test_create_from_a_csv_all_or_nothing(ids, site_config, tmp_path):
    rows = [f'"{ids["butadiene"]},{ids["ethylene"]}",{ids["cyclohexene"]},,',
            f"{ids['hcn']},{ids['hnc']},1,"]
    path = tmp_path / "reactions.csv"
    path.write_text("reactants,products,multiplicity,mapped_smiles\n" + "\n".join(rows) + "\n")
    bad = tmp_path / "bad.csv"
    bad.write_text("reactants,products\n" + rows[0].rsplit(",", 2)[0] + f"\n{ids['hcn']},{ids['ethylene']}\n")
    result = runner.invoke(app, ["submit", "--config", str(site_config), "--project", PROJECT, "--reactions", str(bad)])
    assert result.exit_code == 1 and "reaction 2: " in result.output and _reactions() == []
    result = runner.invoke(app, ["submit", "--config", str(site_config), "--project", PROJECT,
                                 "--reactions", str(path)])
    assert result.exit_code == 0, result.output
    assert [r.multiplicity for r in _reactions()] == [1, 1]
    with get_session() as session:
        assert len(session.exec(select(Molecule).where(Molecule.kind == "ts")).all()) == 2


def test_create_needs_reactants_and_products_or_a_csv(ids, site_config, tmp_path):
    result = runner.invoke(app, ["submit", "--config", str(site_config), "--project", PROJECT,
                                 "--reactants", "1"])
    assert result.exit_code != 0 and _reactions() == []
    result = runner.invoke(app, ["submit", "--config", str(site_config), "--project", PROJECT,
                                 "--reactants", "1", "--products", "2", "--reactions", str(tmp_path / "x.csv")])
    assert result.exit_code != 0


def test_list_without_reactions(ids, site_config):
    result = runner.invoke(app, ["search", "reactions", "--config", str(site_config), "--project", PROJECT])
    assert result.exit_code == 0 and "No reactions found" in result.output


def test_progress_counts_reactions_only_when_there_are_any(ids, site_config):
    args = ["status", "--config", str(site_config), "--project", PROJECT]
    assert "Transition-state" not in runner.invoke(app, args).output
    runner.invoke(app, ["submit", "--config", str(site_config), "--project", PROJECT,
                        "--reactants", str(ids["hcn"]), "--products", str(ids["hnc"])])
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "Transition-state reactions" in result.output and "1 running, 0 successful, 0 failed of 1" in result.output


def test_requeue_and_rerun_leave_a_stopped_reaction_to_its_retry(ids, site_config):
    from autodft.api import admin_ops
    from autodft.engine import transition_states as ts
    from autodft.models import ComputationTask, TaskStatus

    with get_session() as session:
        reaction = ts.create_reaction(session, Settings(), PROJECT, [ids["hcn"]], [ids["hnc"]])
        session.commit()
        ts.advance_transition_states(session, Settings())
        session.commit()
        [neb] = session.exec(select(ComputationTask).where(ComputationTask.task_type == "ts_neb")).all()
        neb.status = TaskStatus.failed
        session.add(neb)
        session.commit()
        assert admin_ops.rerun_blocker(session, neb) is None  # live: the engine waits for it
        reaction.status = "failed"
        session.add(reaction)
        session.commit()
        assert "use the reaction's retry" in admin_ops.rerun_blocker(session, neb).detail
    result = runner.invoke(app, ["rerun", "--all", "--config", str(site_config)])
    assert result.exit_code == 0, result.output
    assert "Requeued 0 failed task(s)" in result.output and "Skipped 1 transition-state task(s)" in result.output
    with get_session() as session:
        assert session.get(ComputationTask, neb.id).status == TaskStatus.failed
    result = runner.invoke(app, ["rerun", "--reaction", str(reaction.id), "--dry-run", "--config", str(site_config)])
    assert result.exit_code == 0 and f"Reaction #{reaction.id} would be restarted" in result.output, result.output
    with get_session() as session:
        assert session.get(TsReaction, reaction.id).status == "failed"


def test_status_of_a_reaction_takes_a_bare_project(ids, site_config):
    runner.invoke(app, ["submit", "--config", str(site_config), "--project", PROJECT,
                        "--reactants", str(ids["hcn"]), "--products", str(ids["hnc"])])
    [reaction] = _reactions()
    owner, name = PROJECT.split("/")
    with get_session() as session:  # a bare name resolves through the Project rows
        user = accounts.get_user_by_username(session, owner) or accounts.create_user(session, owner)[0]
        accounts.get_or_create_project(session, user, name)
        session.commit()
    result = runner.invoke(app, ["status", "--reaction", str(reaction.id), "--project", name,
                                 "--config", str(site_config)])
    assert result.exit_code == 0, result.output
