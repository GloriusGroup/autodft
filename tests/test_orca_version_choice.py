"""The ORCA version of a state: config and rendering."""

from __future__ import annotations

import json

import pytest
from sqlmodel import select

from autodft.config import REPO_CONFIG, load_settings
from autodft.db import get_session
from autodft.engine.state_machine import render_job_input
from autodft.models import ComputationTask, Molecule, MoleculeState
from tests.test_advanced_submission import _legacy_project, api  # noqa: F401

ORCA6, ORCA7 = "/sw/orca-6.1.1-gxtb/orca", "/sw/orca-7.0.0-gxtb/orca"


@pytest.fixture()
def env(api):  # noqa: F811
    client, key, settings = api
    settings.orca.versions = {"6.1": ORCA6, "7.0": ORCA7}
    return client, key, settings


def _states(smiles):
    with get_session() as session:
        return session.exec(select(MoleculeState).join(Molecule, Molecule.id == MoleculeState.molecule_id)
                            .where(Molecule.smiles == smiles)).all()


def _submit_script(settings, state):
    with get_session() as session:
        task = session.exec(select(ComputationTask).where(ComputationTask.state_id == state.id)).first()
        return render_job_input(session, settings, task, session.get(MoleculeState, state.id))[1]


# -- config ------------------------------------------------------------------

def _config(tmp_path, text):
    path = tmp_path / "c.toml"
    path.write_text(text)
    return load_settings(path)


def test_orca_path_is_refused_with_where_it_moved(tmp_path):
    with pytest.raises(ValueError, match=r"orca.path was replaced by \[orca.versions\]"):
        _config(tmp_path, '[orca]\npath = "/x/orca"\n')


def test_default_version_must_be_configured(tmp_path):
    with pytest.raises(ValueError, match="orca.default_version: '8.0' is not in"):
        _config(tmp_path, '[orca]\ndefault_version = "8.0"\n')


def test_versions_must_be_a_table_of_paths(tmp_path):
    with pytest.raises(ValueError, match="orca.versions must be a table of str"):
        _config(tmp_path, '[orca]\nversions = ["/x/orca"]\n')
    with pytest.raises(ValueError, match="no major.minor version"):
        _config(tmp_path, '[orca.versions]\n"seven" = "/x/orca"\n')


def test_production_config_runs_7_0_by_default_and_keeps_6_1():
    settings = load_settings(REPO_CONFIG)
    assert settings.orca.default_version == "7.0"
    assert settings.orca.versions == {"6.1": "/mnt/share/public/software/orca-6.1.1-gxtb/orca",
                                      "7.0": "/mnt/share/public/software/orca-7.0.0-gxtb/orca"}


# -- rendering ------------------------------------------------------------------

def test_legacy_states_run_on_6_1(env):
    _, _, settings = env
    _legacy_project(settings)
    state = _states("CCO")[0]
    assert "orca_version" not in json.loads(state.metadata_json)
    assert f"\n{ORCA6} input.inp" in _submit_script(settings, state)
