"""ORCA inputs of the transition-state stages (qm/orca/ts_inputs.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autodft.qm.orca import blocks, defaults
from autodft.qm.orca.advanced import render_settings
from autodft.qm.orca.input_generator import render_orca_input
from autodft.qm.orca.ts_inputs import (
    goat_header, irc_header, neb_header, ts_json, ts_opt_header, xtb_header,
)

FIXTURES = Path(__file__).parent / "fixtures" / "ts"
VERSIONS = ("orca6", "orca7")
OPT = {"grid": "DEFGRID3", "scf_convergence": "Tight", "ri": "RIJCOSX", "aux_basis": "def2/J",
       "solvation": "CPCM", "solvent": "MeCN", "geom_convergence": "Normal", "nprocs": 12, "maxcore": 2000}
# The fixtures' legacy one-line optimisation header (Task 6, gas phase).
LEGACY_OPT = "!B3LYP D3BJ def2-SVP def2/J RIJCOSX DEFGRID3 Opt TightSCF Freq\n%maxcore 1000\n%pal nprocs 4 end\n"
TAUT_CONSTRAINTS = [("B", 0, 6, 1.72), ("B", 2, 6, 1.48)]


def _input(version: str, case: str) -> str:
    return (FIXTURES / version / case / "input.inp").read_text()


def _header(version: str, case: str) -> str:
    """The fixture input up to its geometry line, blank lines dropped."""
    text = _input(version, case).split("*xyzfile")[0]
    return "\n".join(line for line in text.splitlines() if line.strip()) + "\n"


def _rendered_opt(**changes) -> str:
    return render_settings("!wB97X-D3 def2-SVP\n", {**OPT, **changes}, "optimization")


def test_xtb_header_gxtb_is_the_design_text():
    assert xtb_header("gxtb", [("B", 3, 11, 3.2), ("B", 0, 10, 3.2)], 4, 1000) == (
        "! XTB Opt\n"
        "%xtb\n"
        '  XTBInputString "--gxtb"\n'
        "end\n"
        "%pal nprocs 4 end\n"
        "%maxcore 1000\n"
        "%geom\n"
        "  Constraints\n"
        "    {B 3 11 3.2 C}\n"
        "    {B 0 10 3.2 C}\n"
        "  end\n"
        "end\n"
    )


def test_xtb_header_gfn2_has_no_xtb_block():
    text = xtb_header("gfn2", [("B", 0, 5, 3.0)], 4, 1000)
    assert text.startswith("! XTB2 Opt\n%pal nprocs 4 end\n") and "%xtb" not in text
    assert "{B 0 5 3.0 C}" in text


def test_xtb_header_without_constraints_and_bad_level():
    assert "%geom" not in xtb_header("gxtb", [], 4, 1000)
    with pytest.raises(ValueError, match="gfn1"):
        xtb_header("gfn1", [], 4, 1000)


@pytest.mark.parametrize("version", VERSIONS)
def test_xtb_header_equals_fixture(version):
    assert xtb_header("gxtb", [("B", 0, 5, 3.0)], 4, 1000) == _header(version, "ts_endpoints")


def test_neb_header_is_the_design_text():
    assert neb_header("gxtb") == (
        "! XTB NEB-TS Freq\n"
        "%xtb\n"
        '  XTBInputString "--gxtb"\n'
        "end\n"
        "%pal nprocs 8 end\n"
        "%maxcore 1000\n"
        "%neb\n"
        '  Product "product.xyz"\n'
        "  NImages 12\n"
        "  PreOpt true\n"
        "  Interpolation IDPP\n"
        "end\n"
    )
    assert "NImages 16" in neb_header("gxtb", nimages=16)


@pytest.mark.parametrize("version", VERSIONS)
def test_neb_header_equals_fixtures(version):
    assert neb_header("gxtb") == _header(version, "ts_neb")
    assert neb_header("gfn2") == _header(version, "ts_neb_gfn2")
    if version == "orca7":
        assert neb_header("gxtb") == _header(version, "ts_neb_fallback")


def test_ts_opt_header_advanced_is_the_design_text():
    # Same lines as design 1.5; new %geom keys go before the rendered Convergence.
    assert ts_opt_header(_rendered_opt(), [11, 0, 3, 10, 3]) == (
        "!wB97X-D3 def2-SVP\n"
        "! RIJCOSX def2/J DEFGRID3 CPCM(MeCN) OptTS Freq\n"
        "%maxcore 2000\n"
        "%pal nprocs 12 end\n"
        "%scf\n"
        "  Convergence Tight\n"
        "end\n"
        "%geom\n"
        "  Calc_Hess true\n"
        "  TS_Active_Atoms { 0 3 10 11 } end\n"
        "  TS_Active_Atoms_Factor 1.5\n"
        "  MaxIter 150\n"
        "  Convergence Normal\n"
        "end\n"
    )


def test_ts_opt_header_verytight_keeps_the_keyword():
    text = ts_opt_header(_rendered_opt(geom_convergence="VeryTight"), [0, 1])
    assert "OptTS VeryTightOpt Freq" in text
    assert blocks.block_values(text, "geom", "Convergence") == []


def test_ts_opt_header_legacy_opt_levels_become_geom_convergence():
    text = ts_opt_header("!B3LYP def2-SVP TightOpt Freq\n%maxcore 1000\n", [1, 0])
    assert blocks.keyword_lines(text) == ["!B3LYP def2-SVP OptTS Freq"]
    assert blocks.block_values(text, "geom", "Convergence") == ["Tight"]
    assert blocks.block_values(text, "geom", "Calc_Hess") == ["true"]
    loose = ts_opt_header("!B3LYP def2-SVP LooseOpt Freq\n%geom\n  Convergence Normal\nend\n", [0, 1])
    assert blocks.block_values(loose, "geom", "Convergence") == ["Normal"]  # an explicit one is kept


def test_ts_opt_header_keeps_a_larger_maxiter_and_refuses_no_opt():
    text = ts_opt_header("!B3LYP def2-SVP Opt Freq\n%geom MaxIter 300 end\n", [0, 1])
    assert blocks.block_values(text, "geom", "MaxIter") == ["300"]
    assert "TS_Active_Atoms { 0 1 } end" in text
    small = ts_opt_header("!B3LYP def2-SVP Opt Freq\n%geom\n  MaxIter 50\nend\n", [0, 1])
    assert blocks.block_values(small, "geom", "MaxIter") == ["150"]
    with pytest.raises(blocks.HeaderConflict):
        ts_opt_header("!B3LYP def2-SVP Freq\n", [0, 1])


@pytest.mark.parametrize("version", VERSIONS)
def test_ts_opt_header_equals_fixtures(version):
    assert render_orca_input(ts_opt_header(LEGACY_OPT, [0, 1, 2]), 0, 1).rstrip() == _input(version, "ts_opt").rstrip()
    assert render_orca_input(ts_opt_header(LEGACY_OPT, [2, 0]), 0, 1).rstrip() == _input(version, "ts_opt_rotor").rstrip()
    verytight = LEGACY_OPT.replace(" Opt ", " VeryTightOpt ")
    assert render_orca_input(ts_opt_header(verytight, [0, 1, 2]), 0, 1).rstrip() == _input(version, "ts_opt_verytight").rstrip()


def test_irc_header_advanced_is_the_design_text():
    # The design's 1.6 text plus the rendered %scf block.
    assert irc_header(_rendered_opt()) == (
        "!wB97X-D3 def2-SVP\n"
        "! RIJCOSX def2/J DEFGRID3 CPCM(MeCN) IRC\n"
        "%maxcore 2000\n"
        "%pal nprocs 12 end\n"
        "%scf\n"
        "  Convergence Tight\n"
        "end\n"
        "%irc\n"
        "  MaxIter 60\n"
        "  InitHess read\n"
        '  Hess_Filename "ts.hess"\n'
        "end\n"
    )
    assert "VeryTightOpt" not in irc_header(_rendered_opt(geom_convergence="VeryTight"))


@pytest.mark.parametrize("version", VERSIONS)
def test_irc_header_equals_fixture(version):
    assert render_orca_input(irc_header(LEGACY_OPT), 0, 1).rstrip() == _input(version, "ts_irc").rstrip()


def test_set_block_key_edits_the_uppercase_goat_block():
    text = blocks.set_block_key(defaults.DEFAULT_HEADER_CONFSEARCH, "goat", "MAXEN", "3.0")
    assert text == defaults.DEFAULT_HEADER_CONFSEARCH.replace("MAXEN 10.0", "MAXEN 3.0")


def test_goat_header_is_the_design_text():
    text = goat_header(defaults.DEFAULT_HEADER_CONFSEARCH, [("B", 3, 11, 2.27), ("B", 0, 10, 2.27)])
    assert render_settings(text, {"nprocs": 32, "maxcore": 500}, "confsearch") == (
        "!GOAT XTB\n"
        "%xtb\n"
        '  XTBInputString "--gxtb"\n'
        "end\n"
        "%GOAT\n"
        "MAXEN 3.0\n"
        "ENDIFF 0.2\n"
        "RMSD 0.15\n"
        "FREEZECISTRANS TRUE\n"
        "CONFDEGEN AUTO\n"
        "END\n"
        "%geom\n"
        "  Constraints\n"
        "    {B 3 11 2.27 C}\n"
        "    {B 0 10 2.27 C}\n"
        "  end\n"
        "end\n"
        "%maxcore 500\n"
        "%pal nprocs 32 end\n"
    )


def test_goat_header_gfn2_and_without_maxen():
    text = goat_header(defaults.GFN2_HEADER_CONFSEARCH, TAUT_CONSTRAINTS)
    assert blocks.block_values(text, "goat", "MAXEN") == ["3.0"] and "%xtb" not in text
    bare = goat_header("!GOAT XTB2\n", TAUT_CONSTRAINTS)
    assert blocks.block_values(bare, "goat", "MAXEN") == ["3.0"] and "{B 2 6 1.48 C}" in bare


@pytest.mark.parametrize("version", VERSIONS)
def test_goat_header_equals_fixture(version):
    text = goat_header(defaults.DEFAULT_HEADER_CONFSEARCH, TAUT_CONSTRAINTS)
    assert render_settings(text, {"nprocs": 8, "maxcore": 1000}, "confsearch") == _header(version, "ts_goat")


def test_gxtb_block_keeps_the_default_confsearch_header():
    assert defaults.GXTB_BLOCK == '%xtb\n  XTBInputString "--gxtb"\nend\n'
    assert defaults.DEFAULT_HEADER_CONFSEARCH == (
        '!GOAT XTB\n%xtb\n  XTBInputString "--gxtb"\nend\n'
        "%GOAT\nMAXEN 10.0\nENDIFF 0.2\nRMSD 0.15\nFREEZECISTRANS TRUE\nCONFDEGEN AUTO\nEND\n"
    )


def test_fixture_inputs_are_the_same_on_both_versions():
    for case in sorted(p.name for p in (FIXTURES / "orca6").iterdir()):
        assert _input("orca6", case) == _input("orca7", case), case


def test_ts_json():
    data = ts_json([(2, 0), (1, 2)], [(1, 0), (2, 0), (2, 1)], (2, 0), -100, -50)
    assert data == {"active_bonds": [[0, 2], [1, 2]], "union_bonds": [[0, 1], [0, 2], [1, 2]],
                    "mode_bond": [0, 2], "floor": -100.0, "tolerance": -50.0}
    assert data == json.loads((FIXTURES / "orca6" / "ts_opt" / "ts.json").read_text())
    assert ts_json([], [], None, -50, -50)["mode_bond"] is None


def test_ts_opt_header_adds_freq_when_missing():
    assert blocks.keyword_lines(ts_opt_header("!B3LYP def2-SVP Opt\n", [0, 1])) == ["!B3LYP def2-SVP OptTS Freq"]
    two = ts_opt_header("!B3LYP def2-SVP\n! DEFGRID3 Opt # opt\n", [0, 1])
    assert blocks.keyword_lines(two) == ["!B3LYP def2-SVP", "! DEFGRID3 OptTS Freq"]
    assert "Freq" not in ts_opt_header("!B3LYP def2-SVP Opt NumFreq\n", [0, 1]).replace("NumFreq", "")


@pytest.mark.parametrize("key", ["TS_Active_Atoms { 5 6 } end", "TS_Mode {B 0 1} end"])
def test_ts_opt_header_refuses_a_header_setting_ts_keys(key):
    with pytest.raises(blocks.HeaderConflict, match=key.split()[0]):
        ts_opt_header(f"!B3LYP def2-SVP Opt Freq\n%geom\n  {key}\nend\n", [0, 1])


def test_goat_header_refuses_no_goat_and_no_constraints():
    with pytest.raises(blocks.HeaderConflict, match="GOAT"):
        goat_header("!XTB Opt\n", TAUT_CONSTRAINTS)
    with pytest.raises(ValueError, match="constraints"):
        goat_header(defaults.DEFAULT_HEADER_CONFSEARCH, [])


def test_constraint_values_are_rounded():
    text = goat_header(defaults.DEFAULT_HEADER_CONFSEARCH, [("B", 0, 6, 2.2699999999999996), ("B", 2, 6, 1.234567)])
    assert "{B 0 6 2.27 C}" in text and "{B 2 6 1.2346 C}" in text
