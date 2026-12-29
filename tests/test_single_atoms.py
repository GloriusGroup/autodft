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
    SINGLE_ATOM, _check_type, create_verticals, get_job_charge_multiplicity, process_finished_jobs, render_job_input,
    start_followup_tasks, update_task_statuses,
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
    ("[Ar]", 0, 1), ("[Cl]", 0, 2), ("[Na]", 0, 2), ("[Zn+2]", 2, 1), ("[Ag+]", 1, 1), ("[O-]", -1, 2),
    ("[Ga+3]", 3, 1), ("[Tl+]", 1, 1),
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
    # 6p2, 6p3, 6p4: triplet, quartet, triplet by Hund's rule; SMILES gives 1, 2, 1.
    ("[Tl-]", "Hund's rule this atom is multiplicity 3"),
    ("[Tl-2]", "Hund's rule this atom is multiplicity 4"),
    ("[Tl-3]", "Hund's rule this atom is multiplicity 3"),
])
def test_atoms_that_cannot_run_are_refused(smiles, error):
    result = ep.validate_smiles(smiles)
    assert not result["valid"] and error in result["error"]


def test_a_radical_drawn_on_a_polyvalent_atom_keeps_its_hydrogens():
    # ChemDraw convention: C[O] is one radical centre, the free valence an H.
    result = ep.validate_smiles("C[O]")
    assert result["valid"] and result["multiplicity"] == 2 and result["atoms"] == 5


@pytest.mark.parametrize("smiles,multiplicity", [
    ("[O]", 3), ("[OH0]", 3), ("[O+0]", 3), ("[S]", 3), ("[N]", 4), ("[C]", 3), ("[Si]", 3), ("[B]", 2),
])
def test_a_bare_atom_stays_an_atom_in_its_hunds_rule_spin(smiles, multiplicity):
    # RDKit reads [C] with four unpaired electrons and [B] with three; Hund's rule gives the ground state.
    result = ep.validate_smiles(smiles)
    assert result["valid"] and result["single_atom"] and result["atoms"] == 1, result
    assert result["multiplicity"] == multiplicity
    assert ep.get_charge_and_multiplicity(smiles) == (0, multiplicity)
    assert ep._generate_initial_xyz(smiles).startswith("1\n")


def test_a_hydroxyl_radical_is_written_with_its_hydrogen():
    result = ep.validate_smiles("[OH]")
    assert result["valid"] and not result["single_atom"] and result["multiplicity"] == 2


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


@pytest.mark.parametrize("z,electrons,multiplicity", [
    (17, 16, 3), (17, 17, 2), (17, 18, 1), (8, 8, 3), (8, 9, 2), (7, 7, 4), (1, 1, 2), (1, 2, 1), (2, 1, 2),
    (11, 10, 1), (11, 11, 2), (31, 28, 1), (81, 80, 1), (81, 82, 3), (9, 11, None), (26, 24, None),
])
def test_hunds_rule(z, electrons, multiplicity):
    assert ep.atom_multiplicity(z, electrons) == multiplicity


def test_an_atoms_ox_and_red_follow_hunds_rule():
    assert ep.altered_multiplicity(2, 0, 1, 17) == 3  # Cl+ 3P
    assert ep.altered_multiplicity(2, -1, 0, 8) == 3  # O 3P
    assert ep.altered_multiplicity(1, -1, 0, 9) == 2  # F
    assert ep.altered_multiplicity(1, 2, 3, 30) == 2  # Zn3+ d9: the molecule rule
    assert ep.altered_multiplicity(2, 0, 1) == 1  # a molecule keeps its rule


def test_a_one_electron_atom_cannot_be_oxidised():
    check = {"multiplicity": 2, "max_atomic_number": 1, "charge": 0, "single_atom": True}
    assert "no electrons" in categories.rejection(check, {"request_ox": True}, None, None)
    assert categories.rejection(check, {"request_red": True}, None, None) is None


@pytest.mark.parametrize("smiles,full", [
    ("[F-]", True), ("[Cl-]", True), ("[O-2]", True), ("[Ar]", True), ("[He]", True), ("[H-]", True),
    ("[Na+]", False), ("[Mg+2]", False), ("[Cl]", False), ("[H]", False), ("[Zn+2]", False), ("[Zn]", False),
])
def test_reduction_of_a_full_valence_shell_is_refused(smiles, full):
    check = ep.validate_smiles(smiles)
    reason = categories.rejection(check, {"request_red": True}, None, None)
    assert ep.full_shell(check["max_atomic_number"], check["charge"]) is full
    assert (reason is not None and "full valence shell" in reason) is full


@pytest.mark.parametrize("smiles,verticals", [
    ("[F-]", ["singlepoint_vert_ox", "singlepoint_vert_spin_change"]),
    ("[Ar]", ["singlepoint_vert_ox", "singlepoint_vert_spin_change"]),
    ("[Na+]", ["singlepoint_vert_ox", "singlepoint_vert_red", "singlepoint_vert_spin_change"]),
])
def test_a_full_valence_shell_gets_no_vertical_reduction(engine, tmp_path, smiles, verticals):
    with Session(engine) as session:
        _queue(session, smiles)
        ep.process_next_entrypoint(session, _settings(tmp_path))
        session.commit()
        state, opt = _s0(session)
        create_verticals(session, state, state.singlepoint_header_id, opt.input_geometry_id, opt.id)
        session.commit()
        made = session.exec(select(ComputationTask).where(ComputationTask.depends_on_task_id == opt.id)).all()
        assert sorted(t.task_type.value for t in made) == verticals


@pytest.mark.parametrize("token", ["COpt", "L-Opt", "OptTS", "ScanTS", "OptH"])
def test_an_opt_job_type_freq_cannot_strip_is_refused(token):
    reason = categories.rejection(ATOM, {}, f"!B3LYP {token} Freq\n", DEFAULT_HEADER_SINGLEPOINT)
    assert reason.startswith("The optimisation header has ") and "single atom" in reason
    assert categories.rejection(ATOM, {}, "!B3LYP TightOpt Freq # COpt in a comment\n", None) is None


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
        _queue(session, "[F-]", request_T1=True, request_ox=True)
        assert ep.process_next_entrypoint(session, settings)
        session.commit()
        states = session.exec(select(MoleculeState)).all()
        assert {s.description: (s.charge, s.multiplicity) for s in states} == {
            "S0": (-1, 1), "T1": (-1, 3), "ox": (0, 2)}
        for state in states:
            assert json.loads(state.metadata_json)[SINGLE_ATOM] == 9
            [task] = session.exec(select(ComputationTask).where(ComputationTask.state_id == state.id)).all()
            assert task.task_type == TaskType.optimization
            geometry = session.get(MoleculeGeometry, task.input_geometry_id)
            assert geometry.xyz_data == "1\nSingle atom\nF 0.000000 0.000000 0.000000"


def test_red_of_a_full_shell_is_refused_at_expansion(engine, tmp_path):
    with Session(engine) as session:
        entry = _queue(session, "[F-]", request_red=True)
        ep.process_next_entrypoint(session, _settings(tmp_path))
        session.commit()
        assert "full valence shell" in session.get(CalculationEntrypoint, entry.id).processing_error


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


def test_ox_and_red_states_of_an_atom_follow_hunds_rule(engine, tmp_path):
    with Session(engine) as session:
        _queue(session, "[Cl]", request_ox=True, request_red=True)
        _queue(session, "[O-]", request_ox=True)
        ep.process_next_entrypoint(session, _settings(tmp_path))
        ep.process_next_entrypoint(session, _settings(tmp_path))
        session.commit()
        found = {(s.molecule_id, s.description): (s.charge, s.multiplicity)
                 for s in session.exec(select(MoleculeState)).all()}
        assert sorted(found.values()) == sorted([(0, 2), (1, 3), (-1, 1), (-1, 2), (0, 3)])
        cl = session.exec(select(MoleculeState).where(MoleculeState.description == "S0",
                                                      MoleculeState.charge == 0)).one()
        assert get_job_charge_multiplicity(TaskType.singlepoint_vert_ox, cl) == (1, 3)
        assert get_job_charge_multiplicity(TaskType.singlepoint_vert_red, cl) == (-1, 1)


def test_a_one_electron_atom_gets_no_vertical_oxidation(engine, tmp_path):
    with Session(engine) as session:
        entry = _queue(session, "[H]", request_ox=True)
        ep.process_next_entrypoint(session, _settings(tmp_path))
        session.commit()
        assert "no electrons" in session.get(CalculationEntrypoint, entry.id).processing_error
        _queue(session, "[H]")
        ep.process_next_entrypoint(session, _settings(tmp_path))
        session.commit()
        state, opt = _s0(session)
        create_verticals(session, state, state.singlepoint_header_id, opt.input_geometry_id, opt.id)
        session.commit()
        made = session.exec(select(ComputationTask).where(ComputationTask.depends_on_task_id == opt.id)).all()
        assert [t.task_type for t in made] == [TaskType.singlepoint_vert_red]


def test_h2_from_the_cli_expands_as_before(engine, tmp_path, monkeypatch):
    # validate_smiles refuses it ("no atoms"); only an atom's own error stops expansion.
    monkeypatch.setattr(ep, "_generate_initial_xyz", lambda s: "2\n\nH 0 0 0\nH 0.74 0 0\n")
    with Session(engine) as session:
        entry = _queue(session, "[H][H]")
        ep.process_next_entrypoint(session, _settings(tmp_path))
        session.commit()
        assert session.get(CalculationEntrypoint, entry.id).processing_error is None
        state = session.exec(select(MoleculeState)).one()
        assert SINGLE_ATOM not in json.loads(state.metadata_json)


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
    # A key line ending in end closes %geom; the next block stays.
    header = "!B3LYP Opt Freq\n%geom\n  MaxIter 100 end\n%scf\n  maxiter 200\nend\n%pal nprocs 4 end\n"
    assert frequency_of(header) == "!B3LYP Freq\n%scf\n  maxiter 200\nend\n%pal nprocs 4 end\n"
    # A braced list's own end does not.
    header = "!B3LYP Opt\n%geom\n  TS_Mode {B 0 1} end\n  MaxIter 5\nend\n%pal nprocs 4 end\n"
    assert frequency_of(header) == "!B3LYP\n%pal nprocs 4 end\n"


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


def test_the_api_refuses_red_for_a_full_shell():
    from autodft.api.submission import SubmitRequest, reject_reason

    headers = ("!GOAT XTB\n", DEFAULT_HEADER_OPTIMIZATION, DEFAULT_HEADER_SINGLEPOINT)
    assert "full valence shell" in reject_reason(SubmitRequest(smiles="[F-]", request_red=True), "[F-]", headers, {})[0]
    assert reject_reason(SubmitRequest(smiles="[Na+]", request_red=True), "[Na+]", headers, {})[0] is None


# -- block parsing of user headers (frequency_of, with_stability, retries) -------------------

def test_stability_goes_inside_an_scf_block_ending_on_a_key_line():
    from autodft.qm.orca.blocks import with_stability

    header = "!B3LYP\n%scf\n  MaxIter 150 end\n%pal nprocs 8 end\n"
    assert with_stability(header) == "!B3LYP\n%scf\n  MaxIter 150 STABPerform true end\n%pal nprocs 8 end\n"


@pytest.mark.parametrize("line", ["Constraints {B 0 1 C} end end", "TS_Mode {B 0 1} end end"])
def test_a_second_trailing_end_closes_the_block(line):
    header = f"!B3LYP Opt\n%geom\n  MaxIter 50\n  {line}\n%scf maxiter 300 end\n%pal nprocs 8 end\n"
    assert frequency_of(header) == "!B3LYP\n%scf maxiter 300 end\n%pal nprocs 8 end\n"


def test_a_percent_line_starts_the_next_block():
    from autodft.qm.orca.blocks import block_values, without_block

    header = "!B3LYP Opt\n%geom\n  Calc_Hess true\n%scf\n  MaxIter 200\nend\n"
    assert without_block(header, "geom") == "!B3LYP Opt\n%scf\n  MaxIter 200\nend\n"
    assert block_values(header, "scf", "MaxIter") == ["200"] and block_values(header, "geom", "MaxIter") == []


def test_per_element_basis_lines_keep_their_block_open():
    from autodft.qm.orca.blocks import _block_lines, block_values

    header = '!B3LYP\n%basis\n  NewGTO Cl "def2-QZVPP" end\n  NewECP Pd "def2-ECP" end\nend\n%method\n' \
             "  NewNCore Fe 10 end\n  SpecialGridAtoms 26\nend\n"
    assert [[i for i, _ in b] for b in _block_lines(header, "basis")] == [[1, 2, 3, 4]]
    assert block_values(header, "method", "SpecialGridAtoms") == ["26"]
