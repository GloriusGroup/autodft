"""Transition-state output checks (qm/orca/ts_parser.py and the ts_* check types of OrcaParser).

Real ORCA 6.1.1 (fixtures/orca6) and 7.0.0 (fixtures/orca7) outputs of the Task 6 runs.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from autodft.engine.state_machine import DETERMINISTIC_CHECKS
from autodft.qm.orca import ts_parser
from autodft.qm.orca.parser import (
    GXTB_FALLBACK, IRC_ENDPOINTS, NEB_CONVERGENCE, NEB_FLAT, NEB_INTERMEDIATE, TS_MODE, TS_MODE_SOFT, OrcaParser,
)

FIXTURES = Path(__file__).parent / "fixtures"
GATE = {"active_bonds": [[0, 1]], "union_bonds": [[0, 1], [1, 2]], "mode_bond": [0, 1],
        "floor": -100.0, "tolerance": -50.0}
# A bent triatomic: 0-1 along x, 1-2 along y.
XYZ = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
STRETCH = np.array([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])


@pytest.fixture(params=("orca6", "orca7"))
def version(request) -> str:
    return request.param


def copied(version: str, name: str, tmp_path: Path) -> Path:
    work = tmp_path / name
    shutil.copytree(FIXTURES / version / name, work)
    return work


def output(version: str, name: str) -> str:
    return (FIXTURES / version / name / "output.out").read_text(encoding="utf-8")


def failed(result) -> set:
    return {k for k, v in result.checks.items() if not v}


def set_gate(work: Path, **changes) -> None:
    gate = json.loads((work / "ts.json").read_text())
    (work / "ts.json").write_text(json.dumps({**gate, **changes}))


def edit_output(work: Path, old: str, new: str) -> None:
    text = (work / "output.out").read_text()
    assert old in text
    (work / "output.out").write_text(text.replace(old, new))


# -- NEB summary, profile, trajectory ----------------------------------------------------

def test_neb_summary(version):
    summary = ts_parser.neb_summary(output(version, "ts_neb"))
    assert summary.neb_converged and summary.ts_converged and not summary.intermediate_found
    gfn2 = ts_parser.neb_summary(output(version, "ts_neb_gfn2"))
    assert gfn2.neb_converged and gfn2.ts_converged


def test_neb_summary_without_a_neb():
    assert ts_parser.neb_summary("") == (False, False, False)


def test_intermediate_marker_pure_function():
    # Pure-function test: no fixture found an intermediate; the line is from the ORCA 6.1.1/7.0.0 binaries.
    line = "Possible intermediate minimum found at image(s):  5\n  => have a look at the .interp file.\n"
    assert ts_parser.intermediate_found(line) and ts_parser.neb_summary(line).intermediate_found
    assert not ts_parser.intermediate_found("Number of intermediate images           ....  12\n")


def test_read_interp(version):
    profile = ts_parser.read_interp(FIXTURES / version / "ts_neb" / "input.final.interp")
    assert len(profile.images) == 14 and len(profile.interp) == 118
    assert profile.images[0] == (0.0, 0.0, 0.0)
    assert profile.images[-1] == pytest.approx((1.0, 7.52268144, -0.01668979))
    assert max(e for _, _, e in profile.images) == pytest.approx(0.11505024)


def test_read_interp_keeps_the_last_iteration(tmp_path):
    path = tmp_path / "input.interp"
    path.write_text("Iteration: 0\nImages: Distance  (Bohr), Energy (Eh)\n0.0 0.0 0.0\n1.0 5.0 0.2\n\n"
                    "Iteration: 1\nImages: Distance  (Bohr), Energy (Eh)\n0.0 0.0 0.0\n0.5 2.0 0.1\n1.0 4.0 -0.1\n\n"
                    "Interp.: Distance  (Bohr), Energy (Eh)\n0.0 0.0 0.0\n")
    profile = ts_parser.read_interp(path)
    assert profile.images == [(0.0, 0.0, 0.0), (0.5, 2.0, 0.1), (1.0, 4.0, -0.1)]
    assert profile.interp == [(0.0, 0.0, 0.0)]
    assert ts_parser.read_interp(tmp_path / "missing.interp") is None


# -- active-bond character and the TS mode gate -------------------------------------------

def test_character_pure_stretch_and_rotation():
    assert ts_parser.active_bond_character(XYZ, STRETCH, [[0, 1]], [[0, 1], [1, 2]]) == pytest.approx(1.0)
    # Atom 2 swinging about atom 1 perpendicular to the plane: no bond stretches.
    rotation = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert ts_parser.active_bond_character(XYZ, rotation, [[1, 2]], [[0, 1], [1, 2]]) == 0.0
    # Only the spectator bond 1-2 stretches.
    spectator = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert ts_parser.active_bond_character(XYZ, spectator, [[0, 1]], [[0, 1], [1, 2]]) == 0.0


@pytest.mark.parametrize("case,good", [("ts_opt", True), ("ts_opt_verytight", True), ("ts_opt_rotor", False)])
def test_character_of_the_fixtures(version, case, good):
    # The eclipsed-ethane rotor: 0.09 on 6.1.1, 0.23 on 7.0.0.
    content, path = output(version, case), FIXTURES / version / case
    gate = ts_parser.read_ts_json(path)
    (mode,) = OrcaParser.extract_imaginary_modes(content)
    character = ts_parser.active_bond_character(ts_parser.read_xyz(path / "input.xyz"), mode,
                                                gate["active_bonds"], gate["union_bonds"])
    assert (character >= ts_parser.MIN_CHARACTER) == good


def test_verdict_one_hard_mode_passes():
    assert ts_parser.ts_mode_verdict([-500.0, 20.0, 300.0], [STRETCH], XYZ, GATE) == {TS_MODE: True, TS_MODE_SOFT: True}


def test_verdict_soft_mode_fails_too_soft_only():
    assert ts_parser.ts_mode_verdict([-60.0, 20.0], [STRETCH], XYZ, GATE) == {TS_MODE: True, TS_MODE_SOFT: False}


def test_verdict_two_modes_below_the_floor_fail_ts_mode():
    verdict = ts_parser.ts_mode_verdict([-500.0, -150.0, 20.0], [STRETCH, STRETCH], XYZ, GATE)
    assert verdict == {TS_MODE: False, TS_MODE_SOFT: True}


def test_verdict_second_mode_against_the_tolerance():
    assert not ts_parser.ts_mode_verdict([-500.0, -60.0], [STRETCH, STRETCH], XYZ, GATE)[TS_MODE]
    assert ts_parser.ts_mode_verdict([-500.0, -40.0], [STRETCH, STRETCH], XYZ, GATE)[TS_MODE]
    assert ts_parser.ts_mode_verdict([-500.0, -60.0], [STRETCH, STRETCH], XYZ, {**GATE, "tolerance": -80.0})[TS_MODE]


def test_verdict_without_an_imaginary_mode_or_with_the_wrong_character():
    assert ts_parser.ts_mode_verdict([20.0, 300.0], [], XYZ, GATE) == {TS_MODE: False, TS_MODE_SOFT: True}
    spectator = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert ts_parser.ts_mode_verdict([-500.0], [spectator], XYZ, GATE) == {TS_MODE: False, TS_MODE_SOFT: True}


# -- check_output on the TS check types -----------------------------------------------------

def test_neb_job(version, tmp_path):
    result = OrcaParser().check_output(copied(version, "ts_neb", tmp_path), "ts_neb")
    assert result.success, failed(result)
    assert {NEB_CONVERGENCE, NEB_INTERMEDIATE, NEB_FLAT, TS_MODE, TS_MODE_SOFT} <= set(result.checks)
    assert "Imaginary Frequencies" not in result.checks


def test_neb_mode_above_a_lower_floor_is_too_soft(version, tmp_path):
    # Its mode is -1574.9 cm-1.
    work = copied(version, "ts_neb", tmp_path)
    set_gate(work, floor=-2000.0)
    assert failed(OrcaParser().check_output(work, "ts_neb")) == {TS_MODE_SOFT}


def test_neb_mode_on_spectator_bonds_fails_ts_mode(version, tmp_path):
    work = copied(version, "ts_neb", tmp_path)
    set_gate(work, active_bonds=[[0, 3], [0, 4]])
    assert failed(OrcaParser().check_output(work, "ts_neb")) == {TS_MODE}


def test_neb_judged_on_its_own_convergence_lines(version, tmp_path):
    work = copied(version, "ts_neb", tmp_path)
    edit_output(work, "THE TS OPTIMIZATION HAS CONVERGED", "")
    result = OrcaParser().check_output(work, "ts_neb")
    # The endpoint pre-opts still printed OPTIMIZATION RUN DONE (C7).
    assert failed(result) == {NEB_CONVERGENCE} and result.checks["Optimization Convergence"]


def test_neb_intermediate_fails_deterministically(version, tmp_path):
    # Synthetic: the real marker line added to a converged output.
    work = copied(version, "ts_neb", tmp_path)
    edit_output(work, "THE NEB OPTIMIZATION HAS CONVERGED",
                "Possible intermediate minimum found at image(s):  5\nTHE NEB OPTIMIZATION HAS CONVERGED")
    assert failed(OrcaParser().check_output(work, "ts_neb")) == {NEB_INTERMEDIATE}
    assert NEB_INTERMEDIATE in DETERMINISTIC_CHECKS


def test_neb_barrier_over_the_higher_path_end(version):
    # ts_neb: CI 72.19 kcal/mol, ends 0.00 and -10.47.
    assert ts_parser.neb_barrier(output(version, "ts_neb")) == pytest.approx(72.19)
    assert ts_parser.neb_barrier(output(version, "ts_neb_gfn2")) == pytest.approx(68.02)
    assert ts_parser.neb_barrier("") is None


def test_neb_barrier_counts_from_a_higher_product_end(version):
    text = output(version, "ts_neb").replace(" 13    -153.83050   -10.47", " 13    -153.58050    71.50")
    assert ts_parser.neb_barrier(text) == pytest.approx(0.69)


def test_the_pilot_flat_gfn2_neb_fails_deterministically(tmp_path):
    # Pilot reaction 5 (CH3. + C2H4, GFN2): CI 0.02 kcal/mol above the reactant end, mode -67 cm-1.
    work = copied("orca7", "ts_neb_flat", tmp_path)
    assert ts_parser.neb_barrier((work / "output.out").read_text()) == pytest.approx(0.02)
    assert failed(OrcaParser().check_output(work, "ts_neb")) == {NEB_FLAT}
    assert NEB_FLAT in DETERMINISTIC_CHECKS


def test_a_neb_without_its_ts_summary_is_not_flat(version, tmp_path):
    work = copied(version, "ts_neb", tmp_path)
    edit_output(work, "PATH SUMMARY FOR NEB-TS", "")
    assert OrcaParser().check_output(work, "ts_neb").checks[NEB_FLAT]


def test_ts_opt_jobs(version, tmp_path):
    good = OrcaParser().check_output(copied(version, "ts_opt", tmp_path), "ts_opt", imag_freq_tolerance=-50)
    assert good.success, failed(good)
    assert "Imaginary Frequencies" not in good.checks and good.checks[TS_MODE]
    rotor = OrcaParser().check_output(copied(version, "ts_opt_rotor", tmp_path), "ts_opt", imag_freq_tolerance=-50)
    assert failed(rotor) == {TS_MODE}


def test_ts_opt_without_ts_json_fails_ts_mode(version, tmp_path):
    work = copied(version, "ts_opt", tmp_path)
    (work / "ts.json").unlink()
    assert failed(OrcaParser().check_output(work, "ts_opt")) == {TS_MODE}


@pytest.mark.parametrize("case,task_type", [("ts_opt", "ts_opt"), ("ts_endpoints", "ts_endpoints")])
def test_optimisation_convergence_is_checked(version, case, task_type, tmp_path):
    work = copied(version, case, tmp_path)
    edit_output(work, "OPTIMIZATION RUN DONE", "")
    assert "Optimization Convergence" in failed(OrcaParser().check_output(work, task_type))


def test_irc_job(version, tmp_path):
    work = copied(version, "ts_irc", tmp_path)
    result = OrcaParser().check_output(work, "ts_irc")
    assert result.success and result.checks[IRC_ENDPOINTS]
    forward, backward = ts_parser.irc_ends(work)
    assert forward.startswith("3\n") and backward.startswith("3\n") and forward != backward
    (work / "input_IRC_F.xyz").unlink()
    (work / "input_IRC_B.xyz").write_text("")
    assert ts_parser.irc_ends(work) == (None, None)
    assert failed(OrcaParser().check_output(work, "ts_irc")) == {IRC_ENDPOINTS}


@pytest.mark.parametrize("task_type", ["ts_endpoints", "ts_neb"])
def test_gxtb_fallback_of_endpoint_and_neb_jobs(task_type, tmp_path):
    result = OrcaParser().check_output(copied("orca7", "ts_neb_fallback", tmp_path), task_type)
    assert result.checks == {GXTB_FALLBACK: False}


def test_ts_goat_ensemble(version, tmp_path):
    result = OrcaParser().check_output(copied(version, "ts_goat", tmp_path), "confsearch")
    assert result.success and result.conformers
    assert all(block.splitlines()[0].strip() == "7" for block in result.conformers)


def test_ts_opt_reads_its_own_geometry_whatever_else_is_in_the_folder(version, tmp_path):
    work = copied(version, "ts_opt", tmp_path)
    shutil.copy(FIXTURES / version / "ts_neb" / ts_parser.NEB_TS_XYZ, work)
    assert OrcaParser().check_output(work, "ts_opt").success
    (work / "input.xyz").write_text((FIXTURES / version / "ts_neb" / ts_parser.NEB_TS_XYZ).read_text())
    assert failed(OrcaParser().check_output(work, "ts_opt")) == {TS_MODE}


def test_verdict_geometry_of_another_size_fails_ts_mode():
    assert not ts_parser.ts_mode_verdict([-500.0], [STRETCH], np.zeros((7, 3)), GATE)[TS_MODE]


@pytest.mark.parametrize("gate", ["[1, 2]", '{"floor": -100.0}', json.dumps({**GATE, "active_bonds": [[0, 9]]}),
                                  json.dumps({**GATE, "union_bonds": None}), "{broken"])
def test_malformed_ts_json_fails_ts_mode(version, gate, tmp_path):
    work = copied(version, "ts_opt", tmp_path)
    (work / "ts.json").write_text(gate)
    assert failed(OrcaParser().check_output(work, "ts_opt")) == {TS_MODE}


def test_ts_types_log_no_imaginary_frequency_warning(version, tmp_path, caplog):
    OrcaParser().check_output(copied(version, "ts_opt", tmp_path), "ts_opt")
    assert "imaginary frequencies" not in caplog.text.lower()


def test_state_tolerance_replaces_the_ts_json_one(version, tmp_path):
    # Synthetic: the first real mode of the OptTS output turned into a second imaginary one at -60 cm-1.
    work = copied(version, "ts_opt", tmp_path)
    text = (work / "output.out").read_text()
    start = text.rindex("     7:  ")
    end = text.index("\n", start)
    (work / "output.out").write_text(text[:start] + "     7:     -60.00 cm**-1" + text[end:])
    assert failed(OrcaParser().check_output(work, "ts_opt")) == {TS_MODE}
    assert OrcaParser().check_output(work, "ts_opt", imag_freq_tolerance=-80).success
