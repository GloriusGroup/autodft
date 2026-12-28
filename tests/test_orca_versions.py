"""Every ORCA output parser on the same inputs run by ORCA 6.1.1 (fixtures/orca6) and 7.0.0 (fixtures/orca7).

Each test runs once per version folder with the same expectations. The outputs are real, trimmed by
fixtures/trim_orca.py without changing any parser's result.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from autodft.extraction import results
from autodft.qm.orca import esd_parser
from autodft.qm.orca import spectra_parser as sp
from autodft.qm.orca.parser import (
    DENSITY_CUBES, GXTB_FALLBACK, MP2_RESPONSE_MEMORY, OrcaParser, mp2_response_memory_short,
)
from autodft.qm.orca.retry import FailureInfo, IncreaseResources, RecoverSinglepointSCF

FIXTURES = Path(__file__).parent / "fixtures"
RELEASES = {"orca6": "6.1.1", "orca7": "7.0.0"}
# Fixture -> the check type its job is judged as.
CHECK_TYPES = {
    "opt_freq": "optimization",
    "sp_reactivity": "singlepoint_reactivity",
    "vert_ox_stability": "singlepoint_reactivity",
    "uvvis": "singlepoint_uvvis",
    "uvvis_open_shell": "singlepoint_uvvis",
    "nmr": "singlepoint_nmr",
    "nmr_efg": "singlepoint_nmr",
    "nmr_dh": "singlepoint_nmr",
    "nmr_dh_memory": "singlepoint_nmr",
    "soc": "singlepoint_soc",
    "s1_opt": "optimization_excited",
    "libxc_needed": "optimization_excited",
    "stability_h2": "singlepoint",
    "densities": "singlepoint_densities",
    "scf_not_converged": "singlepoint",
    "out_of_memory": "singlepoint",
    "goat_gxtb": "confsearch",
    "esd_fluor_fc": "esd_fluor",
    "esd_fluor_ht": "esd_fluor",
    "esd_phosp_fc": "esd_phosp",
    "esd_isc_fc": "esd_isc",
    "esd_isc_ht": "esd_isc",
    "esd_ic": "esd_ic",
    "ts_endpoints": "ts_endpoints",
    "ts_neb": "ts_neb",
    "ts_neb_gfn2": "ts_neb",
    "ts_opt": "ts_opt",
    "ts_opt_rotor": "ts_opt",
    "ts_opt_verytight": "ts_opt",
    "ts_irc": "ts_irc",
    "ts_goat": "confsearch",
    "atom_freq": "frequency_atom",
    "atom_opt": "optimization",
    "closed_shell_spindens": "singlepoint_densities",
}
# Outputs only ORCA 7.0.0's own xtb (no g-xTB) produces, and the pilot's flat GFN2 NEB (7.0.0 only).
ORCA7_ONLY = ("goat_gfn2_fallback", "ts_neb_fallback", "ts_neb_flat")
SUCCEEDS = ("opt_freq", "sp_reactivity", "vert_ox_stability", "uvvis", "uvvis_open_shell", "nmr", "nmr_efg",
            "nmr_dh", "soc", "s1_opt", "stability_h2", "densities", "goat_gxtb", "esd_fluor_fc", "esd_fluor_ht",
            "esd_phosp_fc", "esd_isc_fc", "esd_isc_ht", "esd_ic", "ts_endpoints", "ts_neb", "ts_neb_gfn2", "ts_opt",
            "ts_opt_verytight", "ts_irc", "ts_goat", "atom_freq", "closed_shell_spindens")


@pytest.fixture(params=sorted(RELEASES))
def version(request) -> str:
    return request.param


def job(version: str, name: str) -> Path:
    return FIXTURES / version / name


def output(version: str, name: str) -> str:
    return (job(version, name) / "output.out").read_text(encoding="utf-8")


def judged(version: str, name: str, tmp_path: Path, cubes: bool = True):
    """check_output of a copy of the fixture; the cubes its %plots asks for exist unless not *cubes*."""
    work = tmp_path / name
    shutil.copytree(job(version, name), work)
    if cubes:
        for cube in OrcaParser.missing_cubes(work):
            (work / cube).write_text("cube\n")
    return OrcaParser().check_output(work, CHECK_TYPES[name])


def test_each_fixture_has_both_versions():
    assert sorted(p.name for p in (FIXTURES / "orca6").iterdir()) == sorted(CHECK_TYPES)
    assert sorted(p.name for p in (FIXTURES / "orca7").iterdir()) == sorted([*CHECK_TYPES, *ORCA7_ONLY])


@pytest.mark.parametrize("name", sorted(CHECK_TYPES))
def test_the_release_is_read_from_the_banner(version, name, tmp_path):
    assert OrcaParser.extract_orca_version(output(version, name)) == RELEASES[version]
    assert OrcaParser.read_release(job(version, name)) == RELEASES[version]
    assert judged(version, name, tmp_path).orca_version == RELEASES[version]


@pytest.mark.parametrize("name", SUCCEEDS)
def test_successful_jobs_pass_every_check(version, name, tmp_path):
    result = judged(version, name, tmp_path)
    assert result.success, {k: v for k, v in result.checks.items() if not v}


# -- energies, frequencies, termination ------------------------------------------

def test_optimisation_with_frequencies(version, tmp_path):
    content = output(version, "opt_freq")
    result = judged(version, "opt_freq", tmp_path)
    assert result.energy == pytest.approx(-232.245827, abs=1e-6)
    assert result.free_energy_correction == pytest.approx(0.08396, abs=1e-5)
    assert result.electron_count == pytest.approx(40.0, abs=1e-5)
    frequencies = OrcaParser._extract_frequencies(content)
    assert len(frequencies) == 39
    # A soft methyl rotor: -32.6 cm-1 on 6.1.1, -31.6 on 7.0.0.
    (imaginary,) = OrcaParser.extract_imaginary_frequencies(content)
    assert -33.0 < imaginary < -31.0
    (mode,) = OrcaParser.extract_imaginary_modes(content)
    assert mode.shape == (13, 3) and np.abs(mode).max() > 0.05
    ir = sp.parse_ir(content)
    assert len(ir) == 32 and ir[0].mode == 7 and all(m.intensity_km_mol >= 0 for m in ir)


def test_scf_not_converged(version, tmp_path):
    result = judged(version, "scf_not_converged", tmp_path)
    assert {k for k, v in result.checks.items() if not v} == {"SCF Convergence", "Termination", "No Error Banner"}
    failure = FailureInfo("['Termination']", str(job(version, "scf_not_converged")), 2)
    assert RecoverSinglepointSCF().applies(failure, "singlepoint")


def test_orca_out_of_memory(version, tmp_path):
    result = judged(version, "out_of_memory", tmp_path)
    assert not result.success and not result.checks["Termination"]
    failure = FailureInfo("['Termination', 'No Error Banner']", str(job(version, "out_of_memory")), 2)
    assert IncreaseResources.is_memory_failure(failure)


# -- singlepoint properties ---------------------------------------------------------

def test_reactivity_singlepoint(version):
    content = output(version, "sp_reactivity")
    assert len(sp.parse_natural_charges(content)) == 13
    hirshfeld = sp.parse_hirshfeld(content)
    assert len(hirshfeld) == 13 and sum(a.charge for a in hirshfeld) == pytest.approx(0.0, abs=1e-3)
    polar = sp.parse_polarizability(content)
    assert polar["isotropic"] == pytest.approx(56.8674, abs=1e-3)
    tensor = np.array(polar["tensor"])
    assert tensor.shape == (3, 3) and np.allclose(tensor, tensor.T, atol=1e-6)
    assert np.trace(tensor) / 3 == pytest.approx(polar["isotropic"], abs=1e-3)
    quadrupole = sp.parse_quadrupole(content)
    assert quadrupole["isotropic"] == pytest.approx(-23.39506, abs=1e-5)
    assert quadrupole["origin"] is not None
    assert len(sp.parse_wiberg(content)) == 14
    assert sp.parse_stability(content) is None and sp.parse_s2(content) is None
    record = results.extract("singlepoint", content)["reactivity"]
    assert record["polarizability"]["tensor"] is not None


def test_open_shell_vertical_with_stability_analysis(version):
    content = output(version, "vert_ox_stability")
    # 6.1.1 prints the eigenvalue table (0.08672305), 7.0.0 the verdict line (8.672e-02).
    assert sp.parse_stability(content) == {"stable": True, "lowest_eigenvalue": pytest.approx(0.08672, abs=1e-5)}
    assert sp.parse_s2(content) == pytest.approx(0.757546)
    assert sp.parse_polarizability(content)["isotropic"] == pytest.approx(56.164, abs=1e-3)
    assert {c.spin is not None for c in sp.parse_natural_charges(content)} == {True}
    assert len(sp.parse_hirshfeld(content)) == 13 and len(sp.parse_wiberg(content)) == 14


def test_stability_unstable_then_stable(version):
    content = output(version, "stability_h2")
    assert sp.parse_stability(content) == {"stable": True, "lowest_eigenvalue": pytest.approx(0.3598, abs=1e-4)}
    # The first analysis, before the instability was followed.
    first = content[:content.index("WAVEFUNCTION STABILITY ANALYSIS", content.index("WAVEFUNCTION STABILITY") + 1)]
    assert sp.parse_stability(first) == {"stable": False, "lowest_eigenvalue": pytest.approx(-0.306178, abs=1e-6)}
    assert sp.parse_s2(content) == pytest.approx(0.977701)


@pytest.mark.parametrize("name,rows,first_ev", [("uvvis", 20, 4.574158), ("uvvis_open_shell", 9, 3.920095)])
def test_absorption(version, name, rows, first_ev):
    transitions = sp.parse_absorption(output(version, name))
    assert len(transitions) == rows and transitions[0].root == 1
    assert transitions[0].energy_ev == pytest.approx(first_ev, abs=1e-6)
    assert all(t.fosc >= 0 for t in transitions)


def test_nmr_shieldings(version):
    shieldings = sp.parse_shieldings(output(version, "nmr"))
    assert len(shieldings) == 13
    assert (shieldings[0].element, shieldings[0].isotropic) == ("C", pytest.approx(166.496, abs=1e-3))


def test_nmr_efg_of_as_and_n(version):
    content = output(version, "nmr_efg")
    assert len(sp.parse_shieldings(content)) == 18
    arsenic, nitrogen = sp.parse_efg(content)
    assert (arsenic.index, arsenic.element, nitrogen.index, nitrogen.element) == (1, "As", 3, "N")
    assert arsenic.cq_mhz == pytest.approx(-433.369888) and arsenic.eta == pytest.approx(0.208857)
    assert nitrogen.vzz_au == pytest.approx(-1.2942863) and nitrogen.cq_mhz == pytest.approx(-6.216049)


def test_double_hybrid_nmr(version):
    shieldings = sp.parse_shieldings(output(version, "nmr_dh"))
    # The relaxed MP2 summary, the last of three; 7.0.0 is 0.02 ppm off 6.1.1 (its SCF is 3 mEh higher).
    assert [s.element for s in shieldings] == ["C", "F", "H", "H", "H"]
    assert shieldings[0].isotropic == pytest.approx(115.96, abs=0.03)


def test_double_hybrid_nmr_short_of_mp2_response_memory(version, tmp_path):
    # ORCA pads the shortfall ("need  10.0 MB more"); 6.1.1 lacked 10.0 MB, 7.0.0 9.6 MB.
    assert mp2_response_memory_short(job(version, "nmr_dh_memory")) == pytest.approx(10.0, abs=0.5)
    assert judged(version, "nmr_dh_memory", tmp_path).checks == {MP2_RESPONSE_MEMORY: False}


def test_densities_check_the_cubes(version, tmp_path):
    assert judged(version, "densities", tmp_path).success
    missing = judged(version, "densities", tmp_path / "bare", cubes=False)
    assert {k for k, v in missing.checks.items() if not v} == {DENSITY_CUBES}


def test_closed_shell_spin_density_is_no_missing_cube(version, tmp_path):
    # A hand-written SpinDens of a closed shell: orca_plot fails ("error termination in PLOT") and leaves it empty.
    work = tmp_path / "j"
    shutil.copytree(job(version, "closed_shell_spindens"), work)
    (work / "input.eldens.cube").write_text("cube\n")
    (work / "input.spindens.cube").write_text("")
    assert "error termination in PLOT" in output(version, "closed_shell_spindens")
    result = OrcaParser().check_output(work, "singlepoint_densities")
    assert result.success and OrcaParser.missing_cubes(work) == []
    for check_type in ("singlepoint", "singlepoint_reactivity"):
        assert OrcaParser().check_output(work, check_type).checks["No Error Banner"]
    # A broken-symmetry UKS singlet, or an open shell: the same empty cube is missing.
    inp = work / "input.inp"
    closed = inp.read_text()
    inp.write_text(closed.replace("KeepDens", "KeepDens UKS"))
    assert OrcaParser.missing_cubes(work) == ["input.spindens.cube"]
    inp.write_text(closed.replace("*xyzfile 0 1", "*xyzfile 0 3"))
    assert OrcaParser.missing_cubes(work) == ["input.spindens.cube"]


# -- single atoms ---------------------------------------------------------------------

def test_an_atom_cannot_be_optimised(version, tmp_path):
    # ORCA stops right after reading the input; exit 0, no termination banner, no energy.
    assert "WARNING: Geometry optimization for a single atom requested!" in output(version, "atom_opt")
    result = judged(version, "atom_opt", tmp_path)
    assert not result.checks["Termination"] and result.energy is None


def test_an_atoms_frequency_job_gives_its_free_energy(version, tmp_path):
    # A Cl doublet: translational entropy and R ln 2 of electronic entropy, no vibrations or rotations.
    content = output(version, "atom_freq")
    result = judged(version, "atom_freq", tmp_path)
    assert result.success and "Optimization Convergence" in result.checks
    assert result.energy == pytest.approx(-459.991146, abs=1e-5)
    assert result.free_energy_correction == pytest.approx(-0.0156966, abs=1e-7)
    assert result.electron_count == pytest.approx(17.0, abs=1e-6)
    assert OrcaParser.extract_imaginary_frequencies(content) == []
    assert "Electronic entropy                ...      0.00065446 Eh" in content
    assert not OrcaParser._check_for_optimization_convergence(content, "optimization")


# -- excited states, SOC, ESD ---------------------------------------------------------

def test_soc_singlepoint(version):
    content = output(version, "soc")
    singlets = esd_parser.excitation_energies(content, "SINGLETS")
    triplets = esd_parser.excitation_energies(content, "TRIPLETS")
    assert len(singlets) == len(triplets) == 10 and min([*singlets.values(), *triplets.values()]) > 0
    assert esd_parser.ground_energy(content) == pytest.approx(-232.2443125, abs=1e-6)
    socme = esd_parser.socme(content)
    # 11 singlets (S0 included) per triplet; 7.0.0's SOC matrix elements are up to 8 % off 6.1.1's.
    assert len(socme) == 110 and socme[(1, 0)] == pytest.approx(55.2, rel=0.01)


def test_s1_optimisation(version):
    content = output(version, "s1_opt")
    assert esd_parser.followed_root(content) == 1
    assert esd_parser.followed_root_energy(content) == pytest.approx(0.126495, abs=2e-6)
    assert not esd_parser.s1_dissociates(content) and not esd_parser.needs_libxc(content)
    # The flat S1 surface gives other soft modes: G-E(el) 0.08052 on 6.1.1, 0.08096 on 7.0.0.
    assert 0.0800 < OrcaParser.extract_free_energy_correction(content) < 0.0815


def test_b88_third_derivatives_need_libxc(version, tmp_path):
    assert esd_parser.needs_libxc(output(version, "libxc_needed"))
    assert not judged(version, "libxc_needed", tmp_path).checks["LibXC Needed"]


# Glyoxal, wB97X-D3/def2-SVP: process, rate (s-1, within 25 %: each version optimised its own S0, S1 and T1),
# FC share, 0-0 energy (cm-1).
RATES = {
    "esd_fluor_fc": ("fluorescence", 1.52e4, 100.0, 21655.0),
    "esd_fluor_ht": ("fluorescence", 8.48e4, 17.9, 21655.0),
    "esd_isc_fc": ("ISC", 3.5e5, 100.0, 3815.0),
    "esd_isc_ht": ("ISC", 8.7e4, 0.0, 3815.0),
    "esd_ic": ("internal conversion", 1.0e3, None, 21655.0),
    "esd_phosp_fc": ("phosphorescence", 1.64, 100.0, 17841.0),
}


@pytest.mark.parametrize("name", sorted(RATES))
def test_esd_rates(version, name):
    process, rate, fc, e00 = RATES[name]
    (found,) = esd_parser.rates(output(version, name))
    assert found.process == process and found.rate == pytest.approx(rate, rel=0.25)
    assert found.fc_percent == (None if fc is None else pytest.approx(fc, abs=0.2))
    assert found.e00_cm == pytest.approx(e00, abs=15.0) and found.k_squared > 0
    assert not esd_parser.needs_libxc(output(version, name))


def test_fc_isc_rate_carries_the_given_socme(version):
    (found,) = esd_parser.rates(output(version, "esd_isc_fc"))
    assert found.socme_cm == pytest.approx(4.0e-06 * esd_parser.EH_TO_CM)


# -- conformer search -----------------------------------------------------------------

def test_goat_gxtb_ensemble(version, tmp_path):
    result = judged(version, "goat_gxtb", tmp_path)
    assert result.conformers and len(result.conformers) == len(result.conformer_energies)
    assert result.conformer_energies == sorted(result.conformer_energies)
    assert all(d is None or d >= 1 for d in result.conformer_degeneracies)
    assert all(block.splitlines()[0].strip() == "13" for block in result.conformers)


def test_orca_7_own_xtb_falls_back_to_gfn2(tmp_path):
    work = tmp_path / "job"
    shutil.copytree(job("orca7", "goat_gfn2_fallback"), work)
    result = OrcaParser().check_output(work, "confsearch")
    assert result.checks == {GXTB_FALLBACK: False} and result.orca_version == "7.0.0"
