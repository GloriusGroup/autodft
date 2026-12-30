"""The ORCA version of a submission: config, storage on states, conflicts, Extend, rendering and job records."""

from __future__ import annotations

import json

import pytest
from sqlmodel import select

from autodft.config import REPO_CONFIG, load_settings
from autodft.db import get_session
from autodft.engine import nmr_references
from autodft.engine.state_machine import TaskCannotRun, _process_finished_job, render_job_input
from autodft.models import (
    CalculationEntrypoint, ComputationJob, ComputationTask, Molecule, MoleculeState, TaskType,
)
from autodft.qm.orca.parser import OrcaParser
from tests.test_advanced_submission import _legacy_project, _meta, _process, api  # noqa: F401

ORCA6, ORCA7 = "/sw/orca-6.1.1-gxtb/orca", "/sw/orca-7.0.0-gxtb/orca"


@pytest.fixture()
def env(api):  # noqa: F811
    client, key, settings = api
    settings.orca.versions = {"6.1": ORCA6, "7.0": ORCA7}
    return client, key, settings


def _submit(client, key, smiles="c1ccccc1", **body):
    return client.post("/api/submit", headers=key, json={"smiles": smiles, "project": "p", **body})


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


# -- submission ----------------------------------------------------------------

def test_a_submission_stores_the_default_version_on_every_state(env):
    client, key, settings = env
    r = _submit(client, key, request_t1=True)
    assert r.status_code == 200, r.text
    assert _meta(r.json()["queue_id"])["orca_version"] == "7.0"
    _process(settings)
    states = _states("c1ccccc1")
    assert {s.description for s in states} == {"S0", "T1"}
    assert all(json.loads(s.metadata_json)["orca_version"] == "7.0" for s in states)
    assert f"\n{ORCA7} input.inp" in _submit_script(settings, states[0])


def test_a_submission_may_ask_for_6_1(env):
    client, key, settings = env
    assert _submit(client, key, orca_version="6.1").status_code == 200
    _process(settings)
    assert f"\n{ORCA6} input.inp" in _submit_script(settings, _states("c1ccccc1")[0])


def test_an_unconfigured_version_is_refused(env):
    client, key, _ = env
    r = _submit(client, key, orca_version="5.0")
    assert r.status_code == 400 and "orca_version: '5.0' is not one of 6.1, 7.0" in r.json()["detail"]
    r = client.post("/api/submit-batch", headers=key, json={"smiles_list": ["CCO"], "project": "p",
                                                             "orca_version": "5.0"})
    assert r.status_code == 400


def test_the_expansion_refuses_an_unconfigured_version(env):
    _, _, settings = env
    with get_session() as session:
        entry = CalculationEntrypoint(smiles="CCO", request_metadata=json.dumps(
            {"project_name": "nho/p", "orca_version": "5.0", "advanced": {}}),
            header_optimization="!B3LYP def2-SVP\n", header_singlepoint="!B3LYP def2-TZVP\n")
        session.add(entry)
        session.commit()
        entry_id = entry.id
    _process(settings)
    with get_session() as session:
        assert "orca_version: '5.0'" in session.get(CalculationEntrypoint, entry_id).processing_error


def test_a_molecule_runs_one_version(env):
    client, key, settings = env
    assert _submit(client, key).status_code == 200
    _process(settings)
    r = _submit(client, key, orca_version="6.1")
    assert r.status_code == 400 and "on ORCA 7.0, 6.1 requested" in r.json()["detail"]
    # Also at other headers: they would give the molecule states of another version.
    r = _submit(client, key, orca_version="6.1", header_singlepoint="!wB97X-D3 def2-SVP\n")
    assert r.status_code == 400 and "one ORCA version" in r.json()["detail"]


def test_legacy_states_run_on_6_1(env):
    _, _, settings = env
    _legacy_project(settings)
    state = _states("CCO")[0]
    assert "orca_version" not in json.loads(state.metadata_json)
    assert f"\n{ORCA6} input.inp" in _submit_script(settings, state)


def test_a_version_missing_from_the_config_cannot_run(env):
    client, key, settings = env
    assert _submit(client, key, orca_version="6.1").status_code == 200
    _process(settings)
    settings.orca.versions = {"7.0": ORCA7}
    with pytest.raises(TaskCannotRun, match=r"ORCA 6.1 is not configured: add it to \[orca.versions\]"):
        _submit_script(settings, _states("c1ccccc1")[0])


# -- Extend --------------------------------------------------------------------

def test_extend_of_a_legacy_molecule_stays_on_6_1(env):
    client, key, settings = env
    _legacy_project(settings)
    assert client.get("/api/projects/p/extend-info", headers=key).json()["orca_versions"] == ["6.1"]
    r = client.post("/api/projects/p/extend", headers=key, json={"request_t1": True})
    assert r.status_code == 200 and len(r.json()["queued"]) == 1, r.text
    _process(settings)
    states = _states("CCO")
    assert {s.description for s in states} == {"S0", "T1"}
    assert all("orca_version" not in json.loads(s.metadata_json) for s in states)


def test_extend_keeps_the_molecule_version_and_refuses_another(env):
    client, key, settings = env
    assert _submit(client, key, orca_version="6.1").status_code == 200
    _process(settings)
    r = client.post("/api/projects/p/extend", headers=key, json={"request_t1": True, "orca_version": "7.0"})
    assert r.status_code == 400 and "own ORCA version" in r.json()["detail"]
    r = client.post("/api/projects/p/extend", headers=key, json={"request_t1": True})
    assert r.status_code == 200 and len(r.json()["queued"]) == 1, r.text
    _process(settings)
    assert {json.loads(s.metadata_json)["orca_version"] for s in _states("c1ccccc1")} == {"6.1"}


# -- NMR references ------------------------------------------------------------

def test_nmr_references_are_computed_per_version(env):
    client, key, settings = env
    for smiles, version in (("CCO", "7.0"), ("CCN", "6.1"), ("CCC", "7.0")):
        r = _submit(client, key, smiles=smiles, request_spec_nmr=True, nmr_nuclei=["H"], orca_version=version)
        assert r.status_code == 200, r.text
        _process(settings)
    with get_session() as session:
        refs = [e for e in session.exec(select(CalculationEntrypoint)).all()
                if json.loads(e.request_metadata)["project_name"] == nmr_references.REFERENCE_QUALIFIED]
    assert sorted(json.loads(e.request_metadata)["orca_version"] for e in refs) == ["6.1", "7.0"]


# -- job records -----------------------------------------------------------------

def test_a_judged_job_records_the_release_that_ran_it(env, tmp_path):
    client, key, settings = env
    assert _submit(client, key).status_code == 200
    _process(settings)
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "output.out").write_text("                         Program Version 7.0.0  -  RELEASE   -\n")
    with get_session() as session:
        task = session.exec(select(ComputationTask).where(ComputationTask.task_type == TaskType.confsearch)).first()
        job = ComputationJob(task_id=task.id, job_path=str(job_dir), slurm_status="COMPLETED")
        session.add(job)
        session.commit()
        _process_finished_job(session, job.id, OrcaParser(), 3)
        session.commit()
        job = session.get(ComputationJob, job.id)
        assert job.success is False and job.orca_version == "7.0.0"
