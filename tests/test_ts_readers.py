"""Every reader of a project's species skips transition-state host molecules (Molecule.kind == 'ts')."""

from __future__ import annotations

import json

import pytest
from sqlmodel import select
from typer.testing import CliRunner

from autodft import accounts, categories, service
from autodft.analysis import methods, reactivity, spectroscopy, state_analysis
from autodft.api import project_jobs
from autodft.api.identity import Identity
from autodft.api.routes import submit
from autodft.cli.main import app as cli_app
from autodft.config import Settings, set_active_settings
from autodft.db import get_session, reset_engine
from autodft.engine import entrypoint_processor, photophysics, s0_seed, state_machine
from autodft.extraction import results
from autodft.extraction.extractor import PipelineExtractor
from autodft.models import (
    CalculationEntrypoint, ComputationHeader, ComputationJob, ComputationTask, Molecule, MoleculeGeometry,
    MoleculeState, TaskStatus, TaskType,
)
from autodft.models.result import JobResult
from tests.conftest import init_test_db
from tests.test_export_tree import PROJECT, _standard

URL = PROJECT.replace("/", ":")
XYZ = "2\n\nH 0 0 0\nH 0 0 0.74\n"


@pytest.fixture()
def env(tmp_path):
    settings = Settings()
    settings.storage.data_path = str(tmp_path / "data")
    reset_engine()
    init_test_db(settings)
    set_active_settings(settings)
    with get_session() as session:
        nho = accounts.create_user(session, "nho")[0]
        accounts.get_or_create_project(session, nho, "p")
        key = accounts.rotate_api_key(session, accounts.get_user_by_username(session, "admin"))
    config = tmp_path / "site.toml"
    config.write_text(f'[storage]\ndata_path = "{settings.storage.data_path}"\n')
    yield {"settings": settings, "key": key, "config": str(config)}
    project_jobs.join_all(timeout=10)
    set_active_settings(None)
    reset_engine()


def _host(settings, flags: bool = True) -> int:
    """A TS host in PROJECT: a "TS" state with a successful ts_opt and singlepoint; returns its molecule id.

    *flags* sets every category flag on it and adds a flagged "S0" state, which a real host never
    has, so a reader keyed on flags or on S0 would pick it up if it did not skip hosts.
    """
    metadata = {"orca_version": "7.0", "ts_reaction_id": 1}
    if flags:
        metadata |= {key: True for key in categories.CATEGORIES}
    with get_session() as session:
        host = Molecule(smiles="c1ccccc1>>c1ccccc1", project_name=PROJECT, kind="ts")
        session.add(host)
        session.commit()
        state = MoleculeState(molecule_id=host.id, description="TS", multiplicity=1, charge=0,
                              metadata_json=json.dumps(metadata))
        session.add(state)
        if flags:
            session.add(MoleculeState(molecule_id=host.id, description="S0", multiplicity=1, charge=0,
                                      metadata_json=json.dumps(metadata)))
        session.commit()
        parent = None
        for task_type in (TaskType.ts_opt, TaskType.singlepoint):
            task = ComputationTask(task_type=task_type, status=TaskStatus.successful, state_id=state.id,
                                   header_id=1, depends_on_task_id=parent, has_followups=False)
            session.add(task)
            session.commit()
            path = settings.comp_data_path / f"mol_{host.id}" / task_type.value / "job_1"
            path.mkdir(parents=True)
            for name in ("input.inp", "output.out", "input.xyz"):
                (path / name).write_text(f"{task_type.value} {name}")
            job = ComputationJob(task_id=task.id, attempt=1, job_path=str(path), success=True,
                                 slurm_status="COMPLETED", orca_version="7.0.0")
            session.add(job)
            session.commit()
            if task_type == TaskType.ts_opt:
                geometry = MoleculeGeometry(state_id=state.id, xyz_data=XYZ, origin_task_id=task.id)
                session.add(geometry)
                session.commit()
                task.output_geometry_id = geometry.id
                session.add(task)
            else:
                session.add(JobResult(job_id=job.id, task_id=task.id, job_path=job.job_path,
                                      parser_version=results.PARSER_VERSION,
                                      data_json=json.dumps({"energy": -3.0, "free_energy_correction": None})))
            session.commit()
            parent = task.id
        return host.id


def _dump(value) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _api(env, path: str):
    from fastapi.testclient import TestClient

    from autodft.api.app import create_app

    state_analysis._ANALYSIS_CACHE.clear()
    spectroscopy._CACHE.clear()
    with TestClient(create_app(env["settings"])) as client:
        response = client.get(path, headers={"X-AutoDFT-API-Key": env["key"]})
    assert response.status_code == 200, response.text
    return response.json()


def _export_files(env) -> dict:
    settings = env["settings"]
    PipelineExtractor(PROJECT).export_tree(settings.export_data_path, False, False)
    root = settings.export_data_path / "nho" / "p"
    return {p.relative_to(root).as_posix(): _content(p) for p in sorted(root.rglob("*")) if p.is_file()}


def _content(path):
    """File bytes; an xlsx as its cell values, since its zip carries a creation timestamp."""
    if path.suffix != ".xlsx":
        return path.read_bytes()
    from openpyxl import load_workbook

    book = load_workbook(path)
    return {ws.title: [list(row) for row in ws.iter_rows(values_only=True)] for ws in book.worksheets}


def _in_session(read) -> str:
    with get_session() as session:
        return _dump(read(session))


def _cli(env, *args: str) -> str:
    result = CliRunner().invoke(cli_app, [*args, "--config", env["config"]], terminal_width=200)
    assert result.exit_code == 0, result.output
    return result.output


ADMIN = Identity(username="admin", is_admin=True)

READERS = {
    "state analysis": lambda env: _dump(state_analysis.analyze_project(PROJECT, use_cache=False)),
    "state analysis cache": lambda env: _dump(state_analysis.cache_signature(PROJECT)),
    "methods": lambda env: _in_session(lambda session: methods.project_methods(session, env["settings"], PROJECT)),
    "photophysics": lambda env: _dump(spectroscopy.analyze_spectra(PROJECT, use_cache=False)),
    "nmr references": lambda env: _dump(spectroscopy.pending_nmr_references(PROJECT, env["settings"])),
    "photophysics freeze": lambda env: _dump(spectroscopy.freeze(PROJECT, env["settings"])),
    "reactivity": lambda env: _dump([reactivity.has_reactivity(PROJECT), reactivity.reactivity_rows(PROJECT)]),
    "conformers": lambda env: _dump(PipelineExtractor(PROJECT).extract_results(all_conformers=True)),
    "conformer results": lambda env: _dump(service.results(ADMIN, PROJECT, "conformers")),
    "summary rows": lambda env: _dump(PipelineExtractor(PROJECT)._summary_rows(True)),
    "export tree": lambda env: _export_files(env),
    "releases": lambda env: _in_session(lambda session: results.project_releases(session, PROJECT)),
    "api project": lambda env: _api(env, f"/api/projects/{URL}"),
    "api molecules detail": lambda env: _api(env, f"/api/projects/{URL}/molecules-detail"),
    "api sp energies": lambda env: _api(env, f"/api/projects/{URL}/sp-energies"),
    "api sp densities": lambda env: _api(env, f"/api/projects/{URL}/sp-densities"),
    "api state analysis": lambda env: _api(env, f"/api/projects/{URL}/state-analysis"),
    "api methods": lambda env: _api(env, f"/api/projects/{URL}/methods"),
    "api photophysics": lambda env: _api(env, f"/api/projects/{URL}/photophysics"),
    "api extend info": lambda env: _api(env, f"/api/projects/{URL}/extend-info"),
    "api molecules": lambda env: _api(env, "/api/molecules"),
    "api project molecules": lambda env: _api(env, f"/api/molecules?project={PROJECT}"),
    "api users": lambda env: _api(env, "/api/admin/users"),
    "cli molecules": lambda env: _cli(env, "status", "molecules", "--project", PROJECT),
    "cli all molecules": lambda env: _cli(env, "status", "molecules"),
    "cli overview": lambda env: _cli(env, "status", "overview"),
    "cli progress": lambda env: _cli(env, "admin", "progress", "--project", PROJECT),
}


@pytest.mark.parametrize("reader", sorted(READERS))
def test_a_host_changes_no_species_reader(env, reader):
    _standard(env["settings"], ox=True)
    before = READERS[reader](env)
    _host(env["settings"])
    assert READERS[reader](env) == before


def test_project_lists_count_species_but_every_task(env):
    _standard(env["settings"], ox=True)
    before = {p["name"]: p for p in _api(env, "/api/projects")}[PROJECT]
    overview = _api(env, "/api/overview")
    _host(env["settings"])
    after = {p["name"]: p for p in _api(env, "/api/projects")}[PROJECT]
    assert after == {**before, "tasks_total": before["tasks_total"] + 2,
                     "tasks_successful": before["tasks_successful"] + 2}
    now = _api(env, "/api/overview")
    assert now["molecules"] == overview["molecules"]
    assert now["tasks"]["successful"] == overview["tasks"]["successful"] + 2


def test_the_task_and_job_lists_show_the_hosts_work(env):
    _standard(env["settings"])
    host = _host(env["settings"])
    with get_session() as session:
        host_tasks = set(session.exec(
            select(ComputationTask.id).join(MoleculeState).where(MoleculeState.molecule_id == host)).all())
    listed = {t["id"] for t in _api(env, "/api/tasks?limit=200")}
    assert host_tasks <= listed
    jobs = _api(env, "/api/jobs?limit=200")
    assert {j["task_id"] for j in jobs} >= host_tasks


def _host_with_smiles(smiles: str, metadata: dict, headers=(None, None, None)) -> Molecule:
    with get_session() as session:
        host = Molecule(smiles=smiles, project_name=PROJECT, kind="ts")
        session.add(host)
        session.commit()
        session.add(MoleculeState(molecule_id=host.id, description="S0", multiplicity=1, charge=0,
                                  confsearch_header_id=headers[0], optimization_header_id=headers[1],
                                  singlepoint_header_id=headers[2], metadata_json=json.dumps(metadata)))
        session.commit()
        session.refresh(host)
        return host


def test_a_host_never_answers_a_lookup_by_smiles(env):
    host = _host_with_smiles("C", {categories.UVVIS: True, "max_conformers_S0": 3})
    with get_session() as session:
        assert categories.present(session, PROJECT, "C") == set()
        assert categories.existing_conflict(session, PROJECT, "C", {categories.NMR}) is None
        assert submit._state_descriptions(session, PROJECT, "C") == set()
        molecule = entrypoint_processor._get_or_create_molecule(session, "C", {"project_name": PROJECT}, "{}")
        assert molecule.id != host.id and molecule.kind is None


def test_extend_refuses_a_molecule_that_is_only_a_host(env):
    _host_with_smiles("C", {})
    entry = CalculationEntrypoint(smiles="C", request_metadata="{}")
    metadata = {"project_name": PROJECT, "extend": True, "request_optimization": False}
    with get_session() as session, pytest.raises(ValueError, match="only its molecules can be extended"):
        entrypoint_processor._checked_request(session, env["settings"], entry, metadata, 1, (None, None, None))


def test_a_hosts_legacy_state_does_not_make_the_project_legacy(env):
    text = "! wB97X-D3 def2-SVP Opt Freq\n"
    with get_session() as session:
        header = ComputationHeader(header_text=text, kind="optimization")
        session.add(header)
        session.commit()
        header_id = header.id
    _host_with_smiles("C", {}, (None, header_id, None))
    with get_session() as session:
        assert entrypoint_processor.legacy_submission(session, PROJECT, (None, text, None)) is False


def test_engine_steps_keyed_on_flags_leave_a_real_host_alone(env):
    settings = env["settings"]
    host = _host(settings, flags=False)

    def rows():
        with get_session() as session:
            return [_dump([m.model_dump() for m in session.exec(select(model)).all()])
                    for model in (MoleculeState, ComputationTask, ComputationJob, MoleculeGeometry)]

    before = rows()
    with get_session() as session:
        photophysics.advance_photophysics(session, settings)
        s0_seed.advance_s0_seeds(session)
        state_machine.start_followup_tasks(session, settings)
        session.commit()
    assert rows() == before
    with get_session() as session:
        assert session.get(Molecule, host).kind == "ts"
