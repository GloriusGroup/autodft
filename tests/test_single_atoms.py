"""Single atoms and monatomic ions: no conformer search, and the optimisation runs as Freq alone.

ORCA 6.1.1 and 7.0.0 both abort ``Opt`` on one atom right after reading the input
(fixtures/orca*/atom_opt); ``Freq`` alone gives its free energy (fixtures/orca*/atom_freq).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from sqlmodel import Session, select

from autodft import categories
from autodft.config import Settings
from autodft.engine import entrypoint_processor as ep
from autodft.engine.state_machine import (
    SINGLE_ATOM, _check_type, process_finished_jobs, render_job_input, start_followup_tasks, update_task_statuses,
)
from autodft.extraction import connectivity
from autodft.models import (
    CalculationEntrypoint, ComputationJob, ComputationTask, MoleculeGeometry, MoleculeState, TaskStatus, TaskType,
)
from autodft.qm.orca import advanced
from autodft.qm.orca.blocks import frequency_of
from autodft.qm.orca.defaults import DEFAULT_HEADER_OPTIMIZATION, DEFAULT_HEADER_SINGLEPOINT
from autodft.qm.orca.parser import ATOM_FREQUENCY, OrcaParser

FIXTURES = Path(__file__).parent / "fixtures"


# -- the SMILES check ------------------------------------------------------------------

@pytest.mark.parametrize("smiles,charge,multiplicity", [
    ("[F-]", -1, 1), ("[Cl-]", -1, 1), ("[Br-]", -1, 1), ("[Na+]", 1, 1), ("[H]", 0, 2), ("[H-]", -1, 1),
    ("[Ar]", 0, 1), ("[Cl]", 0, 2), ("[Na]", 0, 2), ("[Zn+2]", 2, 1), ("[Ag+]", 1, 1),
])
def test_atoms_are_valid(smiles, charge, multiplicity):
    result = ep.validate_smiles(smiles)
    assert result["valid"] and result["single_atom"] and result["atoms"] == 1
    assert (result["charge"], result["multiplicity"]) == (charge, multiplicity)
    assert "Single atom" in result["warning"]


@pytest.mark.parametrize("smiles,error", [
    ("[H+]", "no electrons"),
    ("[Fe+2]", "d- or f-block"),
    ("[Ni]", "d- or f-block"),
])
def test_atoms_that_cannot_run_are_refused(smiles, error):
    result = ep.validate_smiles(smiles)
    assert not result["valid"] and error in result["error"]


def test_a_radical_drawn_on_a_polyvalent_atom_keeps_its_hydrogens():
    # ChemDraw convention: [O] is one radical centre, the free valence an H.
    result = ep.validate_smiles("[O]")
    assert result["valid"] and not result["single_atom"] and result["atoms"] == 2


def test_a_molecule_is_no_single_atom():
    result = ep.validate_smiles("CCl")
    assert result["valid"] and not result["single_atom"] and result["warning"] is None


def test_the_atom_sits_at_the_origin():
    assert ep._generate_initial_xyz("[Cl-]") == "1\nSingle atom\nCl 0.000000 0.000000 0.000000"
    assert connectivity.check("[Cl-]", ep._generate_initial_xyz("[Cl-]"))["ok"]


# -- categories ------------------------------------------------------------------------

ATOM = {"multiplicity": 1, "max_atomic_number": 9, "single_atom": True}


@pytest.mark.parametrize("key,label", [(categories.IR, "IR"), (categories.ESD, "ESD")])
def test_categories_needing_vibrations_are_refused(key, label):
    reason = categories.rejection(ATOM, {key: True}, DEFAULT_HEADER_OPTIMIZATION, DEFAULT_HEADER_SINGLEPOINT, {})
    assert reason == f"{label} needs molecular vibrations, which a single atom does not have."
    # A molecule takes them.
    assert categories.rejection({**ATOM, "single_atom": False}, {key: True}, DEFAULT_HEADER_OPTIMIZATION,
                                DEFAULT_HEADER_SINGLEPOINT, {}) is None


@pytest.mark.parametrize("key", [categories.UVVIS, categories.NMR, categories.DENSITIES, categories.NBO,
                                 categories.REACTIVITY])
def test_singlepoint_categories_run_on_an_atom(key):
    # Probed on ORCA 6.1.1 and 7.0.0 with [F-], [Cl-], [Cl], [Na+] and [H].
    assert categories.rejection(ATOM, {key: True}, DEFAULT_HEADER_OPTIMIZATION, DEFAULT_HEADER_SINGLEPOINT,
                                {}) is None


def test_an_atom_needs_its_optimisation_stage():
    reason = categories.rejection(ATOM, {"request_optimization": False}, None, None)
    assert "cannot be turned off" in reason


# -- expansion, input, judging, follow-ups ------------------------------------------------

def _queue(session: Session, smiles: str, **metadata) -> CalculationEntrypoint:
    entry = CalculationEntrypoint(
        smiles=smiles,
        request_metadata=json.dumps({"project_name": "t", "request_confsearch": True,
                                     "advanced": advanced.defaults(Settings()), **metadata}),
        header_confsearch="!GOAT XTB\n",
        header_optimization=DEFAULT_HEADER_OPTIMIZATION,
        header_singlepoint=DEFAULT_HEADER_SINGLEPOINT,
    )
    session.add(entry)
    session.commit()
    return entry


def _settings(tmp_path) -> Settings:
    settings = Settings()
    settings.storage.data_path = str(tmp_path)
    settings.ensure_directories()
    return settings


def test_states_skip_the_conformer_search(engine, tmp_path):
    settings = _settings(tmp_path)
    with Session(engine) as session:
        _queue(session, "[F-]", request_T1=True, request_ox=True, request_red=True)
        assert ep.process_next_entrypoint(session, settings)
        session.commit()
        states = session.exec(select(MoleculeState)).all()
        assert {s.description: (s.charge, s.multiplicity) for s in states} == {
            "S0": (-1, 1), "T1": (-1, 3), "ox": (0, 2), "red": (-2, 2)}
        for state in states:
            assert json.loads(state.metadata_json)[SINGLE_ATOM] is True
            [task] = session.exec(select(ComputationTask).where(ComputationTask.state_id == state.id)).all()
            assert task.task_type == TaskType.optimization
            geometry = session.get(MoleculeGeometry, task.input_geometry_id)
            assert geometry.xyz_data == "1\nSingle atom\nF 0.000000 0.000000 0.000000"


def test_ir_is_refused_at_expansion(engine, tmp_path):
    with Session(engine) as session:
        entry = _queue(session, "[F-]", request_spec_ir=True)
        ep.process_next_entrypoint(session, _settings(tmp_path))
        session.commit()
        assert "single atom does not have" in session.get(CalculationEntrypoint, entry.id).processing_error
        assert session.exec(select(MoleculeState)).all() == []


def test_an_open_shell_metal_is_refused_at_expansion(engine, tmp_path):
    with Session(engine) as session:
        entry = _queue(session, "[Fe+2]")
        ep.process_next_entrypoint(session, _settings(tmp_path))
        session.commit()
        assert "d- or f-block" in session.get(CalculationEntrypoint, entry.id).processing_error


def _s0(session) -> tuple[MoleculeState, ComputationTask]:
    state = session.exec(select(MoleculeState).where(MoleculeState.description == "S0")).one()
    task = session.exec(select(ComputationTask).where(ComputationTask.state_id == state.id)).one()
    return state, task


def test_the_optimisation_runs_as_a_frequency_job(engine, tmp_path):
    settings = _settings(tmp_path)
    with Session(engine) as session:
        _queue(session, "[Cl]")
        ep.process_next_entrypoint(session, settings)
        session.commit()
        state, task = _s0(session)
        inp, _ = render_job_input(session, settings, task, state)
    opt = advanced.render_settings(DEFAULT_HEADER_OPTIMIZATION, advanced.defaults(settings)["optimization"],
                                   "optimization")
    assert " Opt Freq" in opt and "%geom" in opt
    # As the probes ran it (atom_probe/orca*/freq_*), and as fixtures/orca*/atom_freq.
    assert inp.startswith("!wB97X-D3 def2-SVP\n! RIJCOSX def2/J DEFGRID3 CPCM(MeCN) Freq\n")
    assert "%geom" not in inp and "Opt" not in inp and "*xyzfile 0 2 input.xyz" in inp
    expected = (FIXTURES / "orca7" / "atom_freq" / "input.inp").read_text()
    assert inp.replace("%pal nprocs 12 end", "%pal nprocs 2 end") == expected


def test_a_legacy_header_loses_its_opt_and_geom_block():
    header = "!B3LYP def2-SVP TightOpt Freq # opt\n%geom\n  MaxIter 50\nend\n%pal nprocs 4 end\n"
    assert frequency_of(header) == "!B3LYP def2-SVP Freq # opt\n%pal nprocs 4 end\n"
    assert frequency_of("!B3LYP COpt Opt\n") == "!B3LYP COpt\n"


def test_a_molecules_optimisation_is_untouched(engine, tmp_path):
    settings = _settings(tmp_path)
    with Session(engine) as session:
        _queue(session, "CCl", request_confsearch=False)
        ep.process_next_entrypoint(session, settings)
        session.commit()
        state, task = _s0(session)
        assert SINGLE_ATOM not in json.loads(state.metadata_json)
        inp, _ = render_job_input(session, settings, task, state)
        assert " Opt Freq" in inp and "%geom" in inp
        assert _check_type(session, task) == "optimization"


def test_the_frequency_job_is_judged_and_followed_up(engine, tmp_path):
    settings = _settings(tmp_path)
    with Session(engine) as session:
        _queue(session, "[Cl]", request_ox=True, request_red=True)
        ep.process_next_entrypoint(session, settings)
        session.commit()
        state, task = _s0(session)
        assert _check_type(session, task) == ATOM_FREQUENCY
        path = tmp_path / "job_1"
        shutil.copytree(FIXTURES / "orca7" / "atom_freq", path)
        (path / "input.xyz").write_text(session.get(MoleculeGeometry, task.input_geometry_id).xyz_data)
        task.status = TaskStatus.pending
        job = ComputationJob(task_id=task.id, attempt=1, job_path=str(path), slurm_status="COMPLETED")
        session.add_all([task, job])
        session.commit()

        process_finished_jobs(session, OrcaParser())
        update_task_statuses(session)
        start_followup_tasks(session, settings)
        session.commit()

        assert job.success and task.status == TaskStatus.successful
        assert session.get(MoleculeGeometry, task.output_geometry_id).xyz_data.startswith("1\nSingle atom\nCl ")
        followups = session.exec(select(ComputationTask).where(ComputationTask.depends_on_task_id == task.id)).all()
        # A doublet S0 has no vertical spin flip.
        assert sorted(t.task_type.value for t in followups) == [
            "singlepoint", "singlepoint_vert_ox", "singlepoint_vert_red"]


def _finish(session, task, path: Path, fixture: str) -> ComputationJob:
    """*task* judged on the real output *fixture*, run on its input geometry."""
    shutil.copytree(FIXTURES / "orca7" / fixture, path)
    (path / "input.xyz").write_text(session.get(MoleculeGeometry, task.input_geometry_id).xyz_data)
    task.status = TaskStatus.pending
    job = ComputationJob(task_id=task.id, attempt=1, job_path=str(path), slurm_status="COMPLETED")
    session.add_all([task, job])
    session.commit()
    process_finished_jobs(session, OrcaParser())
    update_task_statuses(session)
    start_followup_tasks(session, Settings())
    session.commit()
    return job


def test_a_finished_atom_is_a_ts_species(engine, tmp_path):
    from autodft.ts import species

    settings = _settings(tmp_path)
    with Session(engine) as session:
        _queue(session, "[Cl]", request_singlepoint_vertical_excitations=False)
        ep.process_next_entrypoint(session, settings)
        session.commit()
        state, opt = _s0(session)
        _finish(session, opt, tmp_path / "opt", "atom_freq")
        [sp] = session.exec(select(ComputationTask).where(ComputationTask.depends_on_task_id == opt.id)).all()
        # Its energy line is all a plain singlepoint is judged on.
        assert _finish(session, sp, tmp_path / "sp", "atom_freq").success

        [entry] = species.species_of_project(session, "t")
        assert (entry["state_id"], entry["charge"], entry["multiplicity"]) == (state.id, 0, 2)
        assert entry["formula"] == {"Cl": 1} and entry["g"] == pytest.approx(-459.991146 - 0.0156966, abs=1e-5)


def test_the_api_refuses_ir_for_an_atom():
    from autodft.api.submission import SubmitRequest, reject_reason

    headers = ("!GOAT XTB\n", DEFAULT_HEADER_OPTIMIZATION, DEFAULT_HEADER_SINGLEPOINT)
    reason, check = reject_reason(SubmitRequest(smiles="[Br-]", request_spec_ir=True), "[Br-]", headers, {})
    assert check["single_atom"] and reason == "IR needs molecular vibrations, which a single atom does not have."
    assert reject_reason(SubmitRequest(smiles="[Br-]", request_ox=True), "[Br-]", headers, {})[0] is None
