"""ts_* job plumbing: rendering, staging, judging, storing; existing inputs render unchanged."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from sqlmodel import col, select

from autodft import categories
from autodft.config import REPO_CONFIG, Settings, load_settings
from autodft.engine import circuit_breaker, photophysics, transition_states
from autodft.engine.state_machine import (
    TaskCannotRun, _build_job, _check_type, _create_job_for_task, _get_stage_config, _imag_freq_tolerance,
    _process_finished_job, _render_job, create_retry_jobs, render_job_input,
)
from autodft.extraction import results
from autodft.models import (
    ComputationHeader, ComputationJob, ComputationTask, Molecule, MoleculeGeometry, MoleculeState,
    TaskStatus, TaskType,
)
from autodft.models.result import JobResult
from autodft.models.ts_reaction import TsReaction
from autodft.qm.orca import advanced, ts_inputs
from autodft.qm.orca.defaults import DEFAULT_HEADER_CONFSEARCH
from autodft.qm.orca.input_generator import render_orca_input, render_submit_script
from autodft.qm.orca.parser import OrcaParser
from tests.test_esd_joins import RATE_TYPES, _rates, esd  # noqa: F401

FIXTURES = Path(__file__).parent / "fixtures"
SNAPSHOT = FIXTURES / "ts" / "render_snapshot.json"

# -- existing inputs render byte-identically ---------------------------------

_LEGACY = {
    "confsearch": DEFAULT_HEADER_CONFSEARCH,
    "optimization": "! B3LYP D3BJ def2-SVP Opt Freq TightSCF\n%pal nprocs 8 end\n%maxcore 2000\n",
    "singlepoint": "! B3LYP D3BJ def2-TZVP TightSCF\n%maxcore 3000\n",
}
_METHOD_ONLY = {
    "confsearch": DEFAULT_HEADER_CONFSEARCH,
    "optimization": "! B3LYP D3BJ def2-SVP\n",
    "singlepoint": "! B3LYP D3BJ def2-TZVP\n",
}
_VERTICALS = ("singlepoint_vert_ox", "singlepoint_vert_red", "singlepoint_vert_spin_change")
_CASES = {
    "plain": ({}, ("confsearch", "optimization", "singlepoint", *_VERTICALS, "singlepoint_nbo")),
    "uvvis": ({categories.UVVIS: True, "uvvis_nroots": 12}, ("singlepoint_uvvis",)),
    "nmr": ({categories.NMR: True}, ("singlepoint_nmr",)),
    "nmr_dh": ({categories.NMR: True, "nmr_method": "dh"}, ("singlepoint_nmr",)),
    "soc": ({}, ("singlepoint_soc",)),
    "densities": ({categories.DENSITIES: True}, ("singlepoint",)),
    "nbo": ({categories.NBO: True}, ("singlepoint",)),
    "reactivity": ({categories.REACTIVITY: True}, ("singlepoint", *_VERTICALS)),
    "esd_s0": ({categories.ESD: True}, ("optimization",)),
    "esd_s1": ({"esd_role": "S1"}, ("optimization",)),
}


def _settings() -> Settings:
    settings = Settings()
    settings.orca.versions = {"6.1": "/sw/orca-6.1.1/orca", "7.0": "/sw/orca-7.0.0/orca"}
    settings.orca.nbo_exe = "/sw/nbo7/nbo7.exe"
    return settings


def _header(session, text: str) -> int:
    header = ComputationHeader(header_text=text)
    session.add(header)
    session.flush()
    return header.id


def _render(session, settings, task, state) -> list[str]:
    try:
        return list(render_job_input(session, settings, task, state))
    except TaskCannotRun as exc:
        return [f"TaskCannotRun: {exc}"]


def render_matrix(session, esd_fixture) -> dict[str, list[str]]:  # noqa: F811
    """Every case's (input.inp, submit.cmd), keyed by a readable name."""
    settings = _settings()
    out: dict[str, list[str]] = {}
    for style, headers in (("legacy", _LEGACY), ("advanced", _METHOD_ONLY)):
        ids = {stage: _header(session, text) for stage, text in headers.items()}
        for version in (None, "6.1", "7.0"):
            for mult in (1, 2):
                for case, (extra, types) in _CASES.items():
                    if mult == 2 and case not in ("plain", "reactivity", "densities"):
                        continue
                    metadata = dict(extra)
                    if version is not None:
                        metadata["orca_version"] = version
                    if style == "advanced":
                        metadata["advanced"] = advanced.defaults(settings)
                    mol = Molecule(smiles="CC=O", project_name="snap")
                    session.add(mol)
                    session.flush()
                    state = MoleculeState(
                        molecule_id=mol.id, description="S0", charge=0, multiplicity=mult,
                        metadata_json=json.dumps(metadata), confsearch_header_id=ids["confsearch"],
                        optimization_header_id=ids["optimization"], singlepoint_header_id=ids["singlepoint"],
                    )
                    session.add(state)
                    session.flush()
                    for task_type in types:
                        stage = task_type if task_type in ids else "singlepoint"
                        task = ComputationTask(task_type=TaskType(task_type), status=TaskStatus.created,
                                               state_id=state.id, header_id=ids[stage],
                                               task_path="/snap/task")
                        session.add(task)
                        session.flush()
                        key = f"{style}/{version}/m{mult}/{case}/{task_type}"
                        out[key] = _render(session, settings, task, state)
    # ESD rate jobs, with Hessians staged from the optimisations.
    photophysics.advance_photophysics(session, settings)
    tmp = str(esd_fixture["tmp_path"])
    for task_type, task in sorted(_rates(session, esd_fixture).items(), key=lambda kv: kv[0].value):
        task.task_path = "/snap/task"
        state = session.get(MoleculeState, task.state_id)
        out[f"esd/{task_type.value}"] = [t.replace(tmp, "<tmp>") for t in _render(session, settings, task, state)]
    session.commit()
    return out


def test_existing_inputs_render_unchanged(session, esd):  # noqa: F811
    assert render_matrix(session, esd) == json.loads(SNAPSHOT.read_text(encoding="utf-8"))


# -- ts_* jobs on a host state -----------------------------------------------

ORCA6 = FIXTURES / "orca6"
# The fixtures' OptTS/IRC header before the builders (test_ts_inputs.LEGACY_OPT).
LEGACY_OPT = "!B3LYP D3BJ def2-SVP def2/J RIJCOSX DEFGRID3 Opt TightSCF Freq\n%maxcore 1000\n%pal nprocs 4 end\n"
LEGACY_SP = "!B3LYP D3BJ def2-TZVP TightSCF\n"
# HCN -> HNC (fixture ts_opt): H 2 moves from C 0 to N 1.
BONDS = {"formed": [[1, 2]], "broken": [[0, 2]], "union": [[0, 1], [0, 2], [1, 2]], "mode": [0, 2]}
TS_XYZ = (ORCA6 / "ts_opt" / "input.xyz").read_text()
CONSTRAINTS = [["B", 0, 2, 3.2]]


def _host(session, *, version="7.0", style="legacy", neb_level="gxtb"):
    """A TS host state with its reaction, as Task 11's creation builds it."""
    settings = _settings()
    texts = _METHOD_ONLY if style == "advanced" else {**_LEGACY, "optimization": LEGACY_OPT,
                                                      "singlepoint": LEGACY_SP}
    ids = {stage: _header(session, text) for stage, text in texts.items()}
    mol = Molecule(smiles="C#N>>[C-]#[NH+]", project_name="p", kind="ts")
    session.add(mol)
    session.flush()
    reaction = TsReaction(project_name="p", host_molecule_id=mol.id, reactant_state_ids="[1]",
                          product_state_ids="[2]", orca_version=version, neb_level=neb_level,
                          active_bonds_json=json.dumps(BONDS))
    session.add(reaction)
    session.flush()
    metadata = {"orca_version": version, "ts_reaction_id": reaction.id}
    if style == "advanced":
        metadata["advanced"] = advanced.defaults(settings)
    state = MoleculeState(molecule_id=mol.id, description="TS", charge=0, multiplicity=1,
                          metadata_json=json.dumps(metadata), confsearch_header_id=ids["confsearch"],
                          optimization_header_id=ids["optimization"], singlepoint_header_id=ids["singlepoint"])
    session.add(state)
    session.flush()
    geom = MoleculeGeometry(state_id=state.id, xyz_data=TS_XYZ, label="ts_guess")
    session.add(geom)
    session.commit()
    return state, ids, geom


_STAGE = {"ts_endpoints": "optimization", "ts_neb": "optimization", "ts_opt": "optimization",
          "ts_irc": "optimization", "ts_confsearch": "confsearch", "ts_singlepoint": "singlepoint"}


def _ts_task(session, state, ids, task_type, tmp_path, inputs=None, geometry_id=None):
    task = ComputationTask(task_type=TaskType(task_type), status=TaskStatus.created, state_id=state.id,
                           header_id=ids[_STAGE[task_type]], input_geometry_id=geometry_id,
                           inputs_json=json.dumps(inputs) if inputs is not None else None,
                           task_path=str(tmp_path / task_type), has_followups=False)
    session.add(task)
    session.commit()
    return task


def _product(session, state):
    geom = MoleculeGeometry(state_id=state.id, xyz_data=TS_XYZ.replace("Coordinates", "Product", 1), label="ts_product")
    session.add(geom)
    session.commit()
    return geom.id


def _successful_opt(session, state, ids, tmp_path):
    """A finished ts_opt task whose job kept input.hess, and its TS geometry."""
    task = _ts_task(session, state, ids, "ts_opt", tmp_path)
    path = tmp_path / "opt_job"
    path.mkdir()
    (path / "input.hess").write_text("$orca_hessian_file\n# ts_opt\n")
    session.add(ComputationJob(task_id=task.id, attempt=1, job_path=str(path), success=True,
                               slurm_status="COMPLETED"))
    geom = MoleculeGeometry(state_id=state.id, xyz_data=TS_XYZ, origin_task_id=task.id, label="ts_opt")
    session.add(geom)
    session.commit()
    return task, geom


def _gate(state, floor) -> dict:
    return ts_inputs.ts_json([*BONDS["formed"], *BONDS["broken"]], BONDS["union"], BONDS["mode"], floor,
                             results.imaginary_cutoff(state))


@pytest.mark.parametrize("level", ["gxtb", "gfn2"])
def test_endpoint_job_is_the_xtb_optimisation_with_ts_xtb_resources(session, tmp_path, level):
    state, ids, _ = _host(session, neb_level=level)
    task = _ts_task(session, state, ids, "ts_endpoints", tmp_path,
                    {"role": "rc", "constraints": CONSTRAINTS}, geometry_id=None)
    rendered = _render_job(session, _settings(), task, state, None)
    assert rendered.input_text == render_orca_input(ts_inputs.xtb_header(level, CONSTRAINTS, 8, 1000), 0, 1)
    assert "--ntasks-per-node=8\n" in rendered.submit_text
    assert "--time=1-00:00:00\n" in rendered.submit_text
    assert json.loads(rendered.extra_files["ts.json"]) == _gate(state, -50.0)
    assert "cp *.hess " not in rendered.submit_text and "*.interp" not in rendered.submit_text
    assert 'cp "$WORK_DIR"/input.inp "$TMP_DIR"/\nif' in rendered.submit_text


def test_endpoint_level_from_inputs_overrides_the_reaction(session, tmp_path):
    state, ids, _ = _host(session)
    task = _ts_task(session, state, ids, "ts_endpoints", tmp_path,
                    {"role": "pc", "constraints": CONSTRAINTS, "level": "gfn2"})
    assert render_job_input(session, _settings(), task, state)[0].startswith("! XTB2 Opt\n")


def test_xtb_stages_skip_advanced_rendering(session, tmp_path):
    state, ids, _ = _host(session, style="advanced")
    task = _ts_task(session, state, ids, "ts_endpoints", tmp_path, {"role": "rc", "constraints": CONSTRAINTS})
    text = render_job_input(session, _settings(), task, state)[0]
    assert text == render_orca_input(ts_inputs.xtb_header("gxtb", CONSTRAINTS, 8, 1000), 0, 1)


def test_neb_job_stages_the_product_and_keeps_its_path_files(session, tmp_path):
    state, ids, geom = _host(session)
    product = _product(session, state)
    task = _ts_task(session, state, ids, "ts_neb", tmp_path, {"product_geometry_id": product}, geom.id)
    job = _create_job_for_task(session, task, 1, _settings(), write_files=True)
    path = Path(job.job_path)
    assert (path / "input.inp").read_text() == render_orca_input(ts_inputs.neb_header("gxtb"), 0, 1)
    assert (path / "product.xyz").read_text() == session.get(MoleculeGeometry, product).xyz_data
    assert (path / "input.xyz").read_text() == TS_XYZ
    assert json.loads((path / "ts.json").read_text()) == _gate(state, -50.0)
    submit = (path / "submit.cmd").read_text()
    assert 'cp "$WORK_DIR"/input.inp "$TMP_DIR"/\ncp "$WORK_DIR"/product.xyz "$TMP_DIR"/\nif' in submit
    assert 'cp *.interp *.allxyz "$WORK_DIR"/ 2>/dev/null || true\n' in submit
    assert "cp *.hess " in submit
    assert "/sw/orca-7.0.0/orca input.inp" in submit
    assert _render_job(session, _settings(), task, state, None).submit_text.count("ts.json") == 0


def test_neb_without_its_product_cannot_run(session, tmp_path):
    state, ids, geom = _host(session)
    task = _ts_task(session, state, ids, "ts_neb", tmp_path, {}, geom.id)
    with pytest.raises(TaskCannotRun, match="TS inputs: product end geometry None not found"):
        render_job_input(session, _settings(), task, state)


def test_a_task_off_a_state_without_reaction_cannot_run(session, tmp_path):
    state, ids, geom = _host(session)
    state.metadata_json = json.dumps({"orca_version": "7.0"})
    session.add(state)
    task = _ts_task(session, state, ids, "ts_opt", tmp_path, None, geom.id)
    with pytest.raises(TaskCannotRun, match="hosts no transition-state reaction"):
        render_job_input(session, _settings(), task, state)


@pytest.mark.parametrize("version, binary", [("6.1", "/sw/orca-6.1.1/orca"), ("7.0", "/sw/orca-7.0.0/orca")])
def test_optts_job_is_the_fixture_input_on_the_host_version(session, tmp_path, version, binary):
    state, ids, geom = _host(session, version=version)
    task = _ts_task(session, state, ids, "ts_opt", tmp_path, None, geom.id)
    job = _create_job_for_task(session, task, 1, _settings(), write_files=True)
    path = Path(job.job_path)
    assert (path / "input.inp").read_text().rstrip() == (ORCA6 / "ts_opt" / "input.inp").read_text().rstrip()
    assert json.loads((path / "ts.json").read_text()) == _gate(state, -100.0)
    submit = (path / "submit.cmd").read_text()
    assert f"{binary} input.inp" in submit and "cp *.hess " in submit and "*.interp" not in submit
    assert "--ntasks-per-node=4\n" in submit
    assert 'cp "$WORK_DIR"/input.inp "$TMP_DIR"/\nif' in submit


def _fail_soft(session, task):
    """The task's latest job failed TS Mode Too Soft, its input.xyz overwritten by the OptTS."""
    job = session.exec(select(ComputationJob).where(ComputationJob.task_id == task.id)
                       .order_by(col(ComputationJob.attempt).desc())).first()
    (Path(job.job_path) / "input.xyz").write_text(TS_XYZ.replace("Coordinates", "Last cycle", 1))
    job.success, job.fail_reason = False, "['TS Mode Too Soft']"
    session.add(job)
    session.commit()


def _soft_retries(session, tmp_path, opt_header=None):
    state, ids, geom = _host(session)
    if opt_header is not None:
        session.get(ComputationHeader, ids["optimization"]).header_text = opt_header
    task = _ts_task(session, state, ids, "ts_opt", tmp_path, None, geom.id)
    task.status = TaskStatus.pending
    settings = _settings()
    settings.pipeline.max_attempts = 5
    assert _build_job(session, task, 1, settings, True)
    session.commit()
    for _ in range(4):
        _fail_soft(session, task)
        create_retry_jobs(session, settings, True)
        if task.status == TaskStatus.failed:
            break
    return task, session.exec(select(ComputationJob).where(ComputationJob.task_id == task.id)
                              .order_by(col(ComputationJob.attempt))).all()


def test_a_soft_mode_rerun_of_an_unchanged_input_fails_the_task(session, tmp_path):
    task, jobs = _soft_retries(session, tmp_path)
    # Pilot reaction 5: attempt 3 reran attempt 2's Tight input unchanged.
    assert "Convergence Tight" in (Path(jobs[1].job_path) / "input.inp").read_text()
    assert task.status == TaskStatus.failed and len(jobs) == 3 and jobs[-1].job_path is None
    assert jobs[-1].fail_reason == "['TS Mode Too Soft'] and the retry would rerun it unchanged"


def test_a_soft_mode_on_a_verytightopt_input_fails_without_a_rerun(session, tmp_path):
    task, jobs = _soft_retries(session, tmp_path, LEGACY_OPT.replace(" Opt ", " Opt VeryTightOpt "))
    assert "VeryTightOpt" in (Path(jobs[0].job_path) / "input.inp").read_text()
    assert task.status == TaskStatus.failed and len(jobs) == 2 and jobs[-1].job_path is None


def test_optts_takes_the_advanced_optimisation_settings(session, tmp_path):
    state, ids, geom = _host(session, style="advanced")
    task = _ts_task(session, state, ids, "ts_opt", tmp_path, None, geom.id)
    text = render_job_input(session, _settings(), task, state)[0]
    assert "OptTS Freq" in text and "TS_Active_Atoms { 0 1 2 } end" in text
    assert "  Convergence Normal\n" in text and "%pal nprocs 12 end" in text


def test_irc_job_stages_the_optts_hessian(session, tmp_path):
    state, ids, _ = _host(session)
    opt, geom = _successful_opt(session, state, ids, tmp_path)
    task = _ts_task(session, state, ids, "ts_irc", tmp_path, None, geom.id)
    rendered = _render_job(session, _settings(), task, state, None)
    assert rendered.hessians == {"ts.hess": tmp_path / "opt_job" / "input.hess"}
    job = _create_job_for_task(session, task, 1, _settings(), write_files=True)
    path = Path(job.job_path)
    assert (path / "input.inp").read_text().rstrip() == (ORCA6 / "ts_irc" / "input.inp").read_text().rstrip()
    assert (path / "ts.hess").read_text() == "$orca_hessian_file\n# ts_opt\n"
    assert json.loads((path / "ts.json").read_text()) == _gate(state, -100.0)
    submit = (path / "submit.cmd").read_text()
    assert 'cp "$WORK_DIR"/input.inp "$TMP_DIR"/\ncp "$WORK_DIR"/ts.hess "$TMP_DIR"/\nif' in submit
    assert "cp *.hess " not in submit
    assert session.get(ComputationTask, task.id).inputs_json is None


def test_irc_without_the_optts_hessian_cannot_run(session, tmp_path):
    state, ids, _ = _host(session)
    opt, geom = _successful_opt(session, state, ids, tmp_path)
    (tmp_path / "opt_job" / "input.hess").unlink()
    task = _ts_task(session, state, ids, "ts_irc", tmp_path, {"from_task": opt.id}, geom.id)
    with pytest.raises(TaskCannotRun, match=f"the OptTS Hessian of task {opt.id} is missing"):
        render_job_input(session, _settings(), task, state)


def test_ts_conformer_search_holds_the_active_bonds_at_their_ts_lengths(session, tmp_path):
    state, ids, geom = _host(session)
    task = _ts_task(session, state, ids, "ts_confsearch", tmp_path, None, geom.id)
    rendered = _render_job(session, _settings(), task, state, None)
    assert "{B 1 2 1.3971 C}" in rendered.input_text and "{B 0 2 1.1979 C}" in rendered.input_text
    assert "MAXEN 3.0" in rendered.input_text
    assert json.loads(rendered.extra_files["ts.json"])["floor"] == -50.0


def test_ts_singlepoint_runs_the_singlepoint_header(session, tmp_path):
    state, ids, geom = _host(session)
    task = _ts_task(session, state, ids, "ts_singlepoint", tmp_path, None, geom.id)
    rendered = _render_job(session, _settings(), task, state, None)
    assert rendered.input_text == render_orca_input(LEGACY_SP, 0, 1)
    assert json.loads(rendered.extra_files["ts.json"])["floor"] == -100.0
    assert "--time=1-00:00:00\n" in rendered.submit_text and "--ntasks-per-node=16\n" in rendered.submit_text


def test_neb_files_add_exactly_one_copy_line():
    args = dict(job_path=Path("/j"), job_name="n", nprocs=8, mem_per_core=1000, time_limit="1-00:00:00",
                partition="CPU")
    plain, neb = render_submit_script(**args), render_submit_script(**args, keep_neb_files=True)
    line = 'cp *.interp *.allxyz "$WORK_DIR"/ 2>/dev/null || true\n'
    assert line not in plain and neb.replace(line, "", 1) == plain


def test_stage_configs():
    settings = Settings()
    expected = {
        TaskType.ts_endpoints: settings.pipeline.ts_xtb, TaskType.ts_neb: settings.pipeline.ts_xtb,
        TaskType.ts_opt: settings.pipeline.optimization, TaskType.ts_irc: settings.pipeline.optimization,
        TaskType.ts_confsearch: settings.pipeline.confsearch, TaskType.ts_singlepoint: settings.pipeline.singlepoint,
    }
    for task_type, config in expected.items():
        assert _get_stage_config(settings, task_type) is config


def test_ts_xtb_config_defaults():
    ts_xtb = Settings().pipeline.ts_xtb
    assert (ts_xtb.time_limit, ts_xtb.default_nprocs, ts_xtb.default_mem_per_core) == ("1-00:00:00", 8, 1000)
    production = load_settings(REPO_CONFIG.parent / "default.toml").pipeline.ts_xtb
    assert (production.time_limit, production.default_nprocs, production.default_mem_per_core) == (
        "1-00:00:00", 8, 1000)


def test_check_types_and_tolerance(session, tmp_path):
    state, ids, geom = _host(session)
    state.metadata_json = json.dumps({**json.loads(state.metadata_json), "imag_freq_tolerance": -30.0})
    session.add(state)
    session.commit()
    expected = {"ts_endpoints": "ts_endpoints", "ts_neb": "ts_neb", "ts_opt": "ts_opt", "ts_irc": "ts_irc",
                "ts_confsearch": "confsearch", "ts_singlepoint": "singlepoint"}
    for task_type, check in expected.items():
        task = _ts_task(session, state, ids, task_type, tmp_path, None, geom.id)
        assert _check_type(session, task) == check
        assert _imag_freq_tolerance(session, task) == (-30.0 if task_type == "ts_opt" else None)


def test_ts_tasks_never_count_toward_the_circuit_breaker():
    assert {t.value for t in TaskType if t.value.startswith("ts_")} <= set(circuit_breaker._CATEGORY_TASK_TYPES)


# -- judging and storing -----------------------------------------------------

def _judged(session, task, fixture, tmp_path, edit=None):
    path = tmp_path / f"job_{fixture}"
    shutil.copytree(ORCA6 / fixture, path)
    if edit is not None:
        edit(path)
    job = ComputationJob(task_id=task.id, attempt=1, job_path=str(path), slurm_status="COMPLETED")
    session.add(job)
    session.commit()
    _process_finished_job(session, job.id, OrcaParser(), 3)
    session.commit()
    return session.get(ComputationJob, job.id)


def _geoms(session, task):
    return session.exec(select(MoleculeGeometry).where(MoleculeGeometry.origin_task_id == task.id)
                        .order_by(col(MoleculeGeometry.id))).all()


def _record(session, job):
    row = session.exec(select(JobResult).where(JobResult.job_id == job.id)).first()
    return json.loads(row.data_json) if row is not None else None


def test_a_successful_optts_stores_the_ts_and_its_record(session, tmp_path):
    state, ids, geom = _host(session)
    task = _ts_task(session, state, ids, "ts_opt", tmp_path, None, geom.id)
    job = _judged(session, task, "ts_opt", tmp_path)
    assert job.success is True, job.fail_reason
    [stored] = _geoms(session, task)
    assert stored.label == "ts_opt" and stored.xyz_data == (ORCA6 / "ts_opt" / "input.xyz").read_text()
    assert stored.energy == pytest.approx(OrcaParser.extract_electronic_energy(
        (ORCA6 / "ts_opt" / "output.out").read_text()))
    assert session.get(ComputationTask, task.id).output_geometry_id == stored.id
    record = _record(session, job)
    assert len(record["imaginary"]) == 1 and record["imaginary"][0] < -100
    assert len(record["imaginary_modes"]) == 1 and len(record["imaginary_modes"][0]) == 3
    assert record["ts_character"] == pytest.approx(0.999, abs=1e-3)
    assert "connectivity" not in record


def test_a_failed_optts_stores_nothing(session, tmp_path):
    state, ids, geom = _host(session)
    task = _ts_task(session, state, ids, "ts_opt", tmp_path, None, geom.id)
    job = _judged(session, task, "ts_opt", tmp_path, edit=lambda p: (p / "ts.json").unlink())
    assert job.success is False and "TS Mode" in job.fail_reason
    assert _geoms(session, task) == [] and session.get(ComputationTask, task.id).output_geometry_id is None
    assert _record(session, job) is None


def test_an_optts_without_its_geometry_fails_as_a_geometry_extraction(session, tmp_path, monkeypatch):
    state, ids, geom = _host(session)
    task = _ts_task(session, state, ids, "ts_opt", tmp_path, None, geom.id)
    monkeypatch.setitem(transition_states.OUTPUT_FILES, TaskType.ts_opt, "missing.xyz")
    job = _judged(session, task, "ts_opt", tmp_path)
    assert job.success is False and job.fail_reason.startswith("Geometry extraction failed: TsInputError")
    assert _geoms(session, task) == []


def test_a_successful_neb_stores_the_ts_guess(session, tmp_path):
    state, ids, geom = _host(session)
    task = _ts_task(session, state, ids, "ts_neb", tmp_path, {"product_geometry_id": geom.id}, geom.id)
    job = _judged(session, task, "ts_neb", tmp_path)
    assert job.success is True, job.fail_reason
    [stored] = _geoms(session, task)
    assert stored.label == "ts_guess"
    assert stored.xyz_data == (ORCA6 / "ts_neb" / "input_NEB-TS_converged.xyz").read_text()
    assert session.get(ComputationTask, task.id).output_geometry_id == stored.id
    assert _record(session, job) is None


@pytest.mark.parametrize("role, label", [("rc", "ts_reactant"), ("pc", "ts_product")])
def test_a_successful_endpoint_optimisation_stores_its_side(session, tmp_path, role, label):
    state, ids, geom = _host(session)
    task = _ts_task(session, state, ids, "ts_endpoints", tmp_path, {"role": role, "constraints": CONSTRAINTS})
    job = _judged(session, task, "ts_endpoints", tmp_path)
    assert job.success is True, job.fail_reason
    [stored] = _geoms(session, task)
    assert stored.label == label and stored.xyz_data == (ORCA6 / "ts_endpoints" / "input.xyz").read_text()
    assert session.get(ComputationTask, task.id).output_geometry_id == stored.id


def test_a_ts_conformer_search_stores_its_conformers(session, tmp_path):
    state, ids, geom = _host(session)
    task = _ts_task(session, state, ids, "ts_confsearch", tmp_path, None, geom.id)
    job = _judged(session, task, "ts_goat", tmp_path)
    assert job.success is True, job.fail_reason
    stored = _geoms(session, task)
    assert [g.label for g in stored] == ["ts_conf_0"] and stored[0].relative_energy == 0.0
    expected = OrcaParser().check_output(ORCA6 / "ts_goat", "confsearch").conformer_degeneracies
    assert stored[0].degeneracy == (expected[0] if expected else None)
    assert session.get(ComputationTask, task.id).output_geometry_id is None


def test_a_successful_irc_stores_its_end_geometries(session, tmp_path):
    state, ids, geom = _host(session)
    task = _ts_task(session, state, ids, "ts_irc", tmp_path, None, geom.id)
    job = _judged(session, task, "ts_irc", tmp_path)
    assert job.success is True, job.fail_reason
    assert _geoms(session, task) == []
    assert _record(session, job)["irc_end_xyz"] == [
        (ORCA6 / "ts_irc" / name).read_text() for name in ("input_IRC_F.xyz", "input_IRC_B.xyz")]


# -- stored records ----------------------------------------------------------

def test_stored_types_hold_the_dft_ts_stages():
    assert {"ts_opt", "ts_irc", "ts_singlepoint"} <= results.STORED_TYPES
    assert not {"ts_endpoints", "ts_neb", "ts_confsearch"} & results.STORED_TYPES


def test_extract_ts_opt_without_its_folder_has_no_character():
    record = results.extract("ts_opt", (ORCA6 / "ts_opt" / "output.out").read_text())
    assert record["ts_character"] is None and len(record["imaginary_modes"]) == 1


def test_extract_ts_irc_reads_the_end_files():
    output = (ORCA6 / "ts_irc" / "output.out").read_text()
    assert results.extract("ts_irc", output, job_path=ORCA6 / "ts_irc")["irc_end_xyz"][0].startswith("3\n")
    assert results.extract("ts_irc", output)["irc_end_xyz"] == [None, None]


def test_parse_runs_no_connectivity_check_for_ts_jobs(session, tmp_path, monkeypatch):
    state, ids, geom = _host(session)
    task = _ts_task(session, state, ids, "ts_opt", tmp_path, None, geom.id)

    def _fail(*args):
        raise AssertionError("connectivity checked")

    monkeypatch.setattr(results, "_connectivity", _fail)
    assert "ts_character" in results.parse(session, task, ORCA6 / "ts_opt")


def test_a_ts_record_reparsed_without_its_row_keeps_the_file_data(session, tmp_path):
    state, ids, geom = _host(session)
    task = _ts_task(session, state, ids, "ts_irc", tmp_path, None, geom.id)
    job = _judged(session, task, "ts_irc", tmp_path)
    session.delete(session.exec(select(JobResult).where(JobResult.job_id == job.id)).one())
    session.commit()
    ends = results.for_job(session, job, "ts_irc")["irc_end_xyz"]
    assert ends == [(ORCA6 / "ts_irc" / name).read_text() for name in ("input_IRC_F.xyz", "input_IRC_B.xyz")]


@pytest.mark.parametrize("inputs, message", [
    ({"constraints": CONSTRAINTS}, "endpoint role None, not rc or pc"),
    ({"role": "reactant", "constraints": CONSTRAINTS}, "endpoint role 'reactant', not rc or pc"),
    ([1, 2], "inputs_json is not an object"),
])
def test_endpoint_inputs_are_validated(session, tmp_path, inputs, message):
    state, ids, _ = _host(session)
    task = _ts_task(session, state, ids, "ts_endpoints", tmp_path, inputs)
    with pytest.raises(TaskCannotRun, match=message):
        render_job_input(session, _settings(), task, state)


def test_an_endpoint_job_without_a_valid_role_stores_nothing(session, tmp_path):
    state, ids, _ = _host(session)
    task = _ts_task(session, state, ids, "ts_endpoints", tmp_path, {"role": "rx", "constraints": CONSTRAINTS})
    job = _judged(session, task, "ts_endpoints", tmp_path)
    assert job.success is False and "endpoint role 'rx' is not rc or pc" in job.fail_reason
    assert _geoms(session, task) == []


def test_an_active_bond_past_the_atom_count_cannot_run(session, tmp_path):
    state, ids, geom = _host(session)
    reaction = session.get(TsReaction, json.loads(state.metadata_json)["ts_reaction_id"])
    reaction.active_bonds_json = json.dumps({**BONDS, "formed": [[1, 9]]})
    session.add(reaction)
    session.commit()
    task = _ts_task(session, state, ids, "ts_confsearch", tmp_path, None, geom.id)
    with pytest.raises(TaskCannotRun, match="TS inputs: index 9 is out of bounds"):
        render_job_input(session, _settings(), task, state)
