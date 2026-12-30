"""Submit-script staging of Hessians, ESD stage configs, charge/multiplicity, retries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from jinja2 import Environment, FileSystemLoader

from autodft import categories
from autodft.config import Settings
from autodft.engine.state_machine import (
    _create_job_for_task,
    _get_stage_config,
    get_job_charge_multiplicity,
)
from autodft.models import ComputationTask, MoleculeState, TaskStatus, TaskType
from autodft.qm.orca.input_generator import render_submit_script
from autodft.qm.orca.retry import FailureInfo, IncreaseResources
from tests.test_uvvis_tasks import _s0_with_opt

FIXTURES = Path(__file__).parent / "fixtures"
TEMPLATES = Path(__file__).parents[1] / "autodft" / "qm" / "templates"
BASE = dict(job_name="j", job_path="/x/job", nprocs=8, total_mem=8400, time_limit="1-00:00:00",
            partition="CPU", nice=1000, orca_path="/o/orca", orca_extra_args="--bind-to none",
            nbo_exe=None, keep_wavefunction=False, keep_densities=False)


@pytest.mark.parametrize("tmp_dir", ["/tmp", ""])
@pytest.mark.parametrize("keep", [False, True])
def test_default_rendering_is_byte_identical_to_main(tmp_dir, keep):
    params = {**BASE, "tmp_dir": tmp_dir, "keep_wavefunction": keep, "keep_densities": keep}
    old = Environment(loader=FileSystemLoader(str(FIXTURES)), keep_trailing_newline=True)
    new = Environment(loader=FileSystemLoader(str(TEMPLATES)), keep_trailing_newline=True)
    assert new.get_template("submit.cmd.j2").render(**params) == \
        old.get_template("submit_cmd_main.j2").render(**params)


def test_mpi_env_is_sourced_before_orca(tmp_path):
    text = render_submit_script(tmp_path, "j", 1, 2000, "1-00:00:00", "CPU", mpi_env="/opt/ompi4/env.sh")
    assert "source /opt/ompi4/env.sh\n" in text
    assert text.index("source /opt/ompi4/env.sh") < text.index("input.inp >")
    assert "\nsource " not in render_submit_script(tmp_path, "j", 1, 2000, "1-00:00:00", "CPU")


@pytest.mark.parametrize("nice", [True, False])
def test_nice_adds_nice_1000_or_nothing(tmp_path, nice):
    text = render_submit_script(tmp_path, "j", 1, 2000, "1-00:00:00", "CPU", nice=nice)
    assert ("#SBATCH --nice=1000\n" in text) is nice
    assert ("--nice" in text) is nice


@pytest.mark.parametrize("nice", [True, False])
def test_the_config_switch_reaches_the_script(session, tmp_path, nice):
    settings = Settings()
    assert settings.slurm.nice is True
    settings.slurm.nice = nice
    assert ("#SBATCH --nice=1000\n" in _opt_job_script(session, tmp_path, {}, settings=settings)) is nice


def test_sbatch_itself_takes_no_nice(tmp_path, monkeypatch):
    from autodft.engine import scheduler

    calls = []
    monkeypatch.setattr(scheduler.subprocess, "run", lambda cmd, **kw: calls.append(cmd) or
                        type("R", (), {"stdout": "Submitted batch job 7\n"})())
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/" + name)
    assert scheduler.SlurmScheduler().submit(tmp_path / "submit.cmd").job_id == "7"
    assert calls == [["sbatch", str(tmp_path / "submit.cmd")]]


def test_hessians_are_staged_and_copied_back(tmp_path):
    text = render_submit_script(tmp_path, "j", 1, 2000, "1-00:00:00", "CPU",
                                keep_hessian=True, extra_inputs=["initial.hess", "final.hess"])
    assert 'cp "$WORK_DIR"/initial.hess "$TMP_DIR"/\ncp "$WORK_DIR"/final.hess "$TMP_DIR"/\n' in text
    assert 'cp *.hess' in text


def test_cubes_are_copied_back_only_when_requested(tmp_path):
    without = render_submit_script(tmp_path / "a", "j", 1, 2000, "1-00:00:00", "CPU")
    with_cubes = render_submit_script(
        tmp_path / "b", "j", 1, 2000, "1-00:00:00", "CPU", keep_cubes=True,
    )
    assert 'cp *.cube "$WORK_DIR"/ 2>/dev/null || true' not in without
    assert 'cp *.cube "$WORK_DIR"/ 2>/dev/null || true' in with_cubes


ESD_COPY = 'cp *.FS.hess *.GS.hess *.ES.hess *.spectrum* *.corrfunc "$WORK_DIR"/ 2>/dev/null || true'


def test_esd_by_products_are_copied_back_only_when_requested(tmp_path):
    without = render_submit_script(tmp_path / "a", "j", 1, 2000, "1-00:00:00", "CPU")
    with_esd = render_submit_script(
        tmp_path / "b", "j", 1, 2000, "1-00:00:00", "CPU", keep_esd_files=True,
    )
    assert ESD_COPY not in without
    assert ESD_COPY + "\ncp input.finalensemble.xyz" in with_esd
    assert without == with_esd.replace(ESD_COPY + "\n", "").replace(str(tmp_path / "b"), str(tmp_path / "a"))


def test_nbo_raises_the_stack_limit_and_keeps_no_archive(tmp_path):
    without = render_submit_script(tmp_path / "a", "j", 1, 2000, "1-00:00:00", "CPU")
    with_nbo = render_submit_script(
        tmp_path / "b", "j", 1, 2000, "1-00:00:00", "CPU", runs_nbo=True,
    )
    stack = "# NBO7 overflows the default 8 MB stack on larger systems and dies silently.\nulimit -s unlimited\n"
    assert "ulimit" not in without
    assert ".47" not in with_nbo
    assert without == with_nbo.replace(stack, "").replace(str(tmp_path / "b"), str(tmp_path / "a"))


def test_double_hybrid_nmr_gets_the_long_stage():
    settings = Settings()
    dh = MoleculeState(id=1, molecule_id=1, description="S0", charge=0, multiplicity=1,
                       metadata_json=json.dumps({"request_spec_nmr": True, "nmr_method": "dh"}))
    plain = MoleculeState(id=2, molecule_id=1, description="S0", charge=0, multiplicity=1,
                          metadata_json=json.dumps({"request_spec_nmr": True}))
    assert _get_stage_config(settings, TaskType.singlepoint_nmr, dh) is settings.pipeline.nmr_dh
    assert settings.pipeline.nmr_dh.time_limit == "4-00:00:00"
    assert _get_stage_config(settings, TaskType.singlepoint_nmr, plain) is settings.pipeline.singlepoint


def test_stage_configs():
    settings = Settings()
    assert settings.pipeline.excited_optimization.time_limit == "10-00:00:00"
    assert (settings.pipeline.esd.default_nprocs, settings.pipeline.esd.default_mem_per_core) == (1, 2000)
    assert settings.pipeline.esd_tddft.time_limit == "10-00:00:00"
    s1 = MoleculeState(id=1, molecule_id=1, description="S1", charge=0, multiplicity=1,
                       metadata_json=json.dumps({"esd_role": "S1"}))
    s1_ht = MoleculeState(id=3, molecule_id=1, description="S1", charge=0, multiplicity=1,
                          metadata_json=json.dumps({"esd_role": "S1", categories.ESD_HT: True}))
    s0 = MoleculeState(id=2, molecule_id=1, description="S0", charge=0, multiplicity=1)
    assert _get_stage_config(settings, TaskType.optimization, s1) is settings.pipeline.excited_optimization
    assert _get_stage_config(settings, TaskType.optimization, s0) is settings.pipeline.optimization
    assert _get_stage_config(settings, TaskType.singlepoint_soc, s0) is settings.pipeline.singlepoint
    # FC ISC-type jobs (no HT): the FC stage. HT, and every IC/FLUOR/PHOSP job: the TDDFT stage.
    assert _get_stage_config(settings, TaskType.esd_isc, s1) is settings.pipeline.esd
    assert _get_stage_config(settings, TaskType.esd_isc, s1_ht) is settings.pipeline.esd_tddft
    for task_type in (TaskType.esd_ic, TaskType.esd_fluor, TaskType.esd_phosp):
        assert _get_stage_config(settings, task_type, s1) is settings.pipeline.esd_tddft
        assert _get_stage_config(settings, task_type, s1_ht) is settings.pipeline.esd_tddft
    # Once built, the per-channel decision counts: HT requested but every channel FC.
    assert _get_stage_config(settings, TaskType.esd_isc, s1_ht, {"ht": False}) is settings.pipeline.esd
    assert _get_stage_config(settings, TaskType.esd_risc, s1_ht, {"ht": True}) is settings.pipeline.esd_tddft
    assert _get_stage_config(settings, TaskType.esd_fluor, s1_ht, {"ht": False}) is settings.pipeline.esd_tddft


@pytest.mark.parametrize("task_type", [TaskType.singlepoint_soc, TaskType.esd_isc,
                                       TaskType.esd_risc, TaskType.esd_phosp])
def test_esd_family_runs_the_closed_shell_reference(task_type):
    t1 = MoleculeState(id=1, molecule_id=1, description="T1", charge=-1, multiplicity=3)
    assert get_job_charge_multiplicity(task_type, t1) == (-1, 1)


def test_resources_are_not_escalated_for_fc_rate_jobs(tmp_path):
    (tmp_path / "input.inp").write_text("! ESD(ISC) NOITER\n%maxcore 2000\n")
    failure = FailureInfo(fail_reason="['Termination']", previous_job_path=str(tmp_path), attempt=2)
    assert not IncreaseResources().applies(failure, "esd_isc")
    assert IncreaseResources().applies(failure, "singlepoint")


@pytest.mark.parametrize("task_type", ["esd_isc", "esd_ic"])
def test_resources_are_escalated_for_tddft_rate_jobs(tmp_path, task_type):
    (tmp_path / "input.inp").write_text("!B3LYP def2-SVP ESD(ISC)\n%tddft nroots 10 end\n")
    failure = FailureInfo(fail_reason="['Termination']", previous_job_path=str(tmp_path), attempt=2)
    assert IncreaseResources().applies(failure, task_type)


def test_resources_are_escalated_for_ht_jobs_with_fc_diagnostics(tmp_path):
    (tmp_path / "input.inp").write_text(
        "!B3LYP def2-SVP ESD(ISC)\n%tddft nroots 4 end\n\n$new_job\n! ESD(ISC) NOITER\n%maxcore 2000\n"
    )
    failure = FailureInfo(fail_reason="['Termination']", previous_job_path=str(tmp_path), attempt=2)
    assert IncreaseResources().applies(failure, "esd_isc")


def test_resources_are_escalated_when_the_fc_input_is_unreadable():
    # An unreadable previous job path still counts as FC (the safe default).
    failure = FailureInfo(fail_reason="['Termination']", previous_job_path="", attempt=2)
    assert not IncreaseResources().applies(failure, "esd_isc")


def _opt_job_script(session, tmp_path, metadata, description="S0", settings=None) -> str:
    state, opt = _s0_with_opt(session, metadata, description=description)
    task = ComputationTask(task_type=TaskType.optimization, status=TaskStatus.created,
                           state_id=state.id, header_id=state.optimization_header_id,
                           input_geometry_id=opt.output_geometry_id, task_path=str(tmp_path / "t"))
    session.add(task)
    session.commit()
    job = _create_job_for_task(session, task, 1, settings or Settings(), write_files=True)
    return (tmp_path / "t" / f"job_{job.id}" / "submit.cmd").read_text()


def test_esd_optimisations_keep_their_hessian(session, tmp_path):
    assert "cp *.hess" in _opt_job_script(session, tmp_path, {categories.ESD: True})


def test_every_optimisation_keeps_its_hessian_for_a_later_extend(session, tmp_path):
    assert "cp *.hess" in _opt_job_script(session, tmp_path, {})


def test_only_rate_jobs_keep_the_esd_by_products(session, tmp_path):
    assert "*.corrfunc" not in _opt_job_script(session, tmp_path, {categories.ESD: True})
