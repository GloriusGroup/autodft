"""Value-level checks of the analysis layer: RMSD, derived energies, signs, constants, and the fixed bugs."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
from openpyxl import load_workbook

from autodft.analysis import solvation, spectroscopy, state_analysis, units
from autodft.analysis.state_analysis import StatePick, _compute_derived, kabsch_rmsd
from autodft.config import Settings, set_active_settings
from autodft.db import get_session
from autodft.extraction.extractor import PipelineExtractor
from autodft.models import Molecule, MoleculeState
from autodft.qm.orca.retry import IncreaseResources, build_strategies
from tests.test_export_tree import PROJECT, _standard, db  # noqa: F401 - db is a fixture

HARTREE_EV = 27.211386245988  # CODATA 2018, written out so the module's constant is checked


class TestUnits:
    def test_codata_2018(self):
        assert units.HARTREE_TO_EV == HARTREE_EV
        assert units.CM_TO_EV == pytest.approx(1 / 8065.543937, rel=1e-9)
        assert units.BOLTZMANN_EV == pytest.approx(8.617333262e-5, rel=1e-9)
        assert units.BOLTZMANN_HARTREE == pytest.approx(units.BOLTZMANN_EV / HARTREE_EV, rel=1e-8)


class TestKabsch:
    COORDS = np.array([[0.0, 0.0, 0.0], [1.2, 0.1, -0.3], [-0.4, 1.5, 0.2], [0.3, -0.7, 1.1]])

    def test_a_rotated_translated_copy_is_zero(self):
        a = 0.7
        rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        moved = self.COORDS @ rot.T + np.array([3.0, -1.0, 2.0])
        assert kabsch_rmsd(moved, self.COORDS) == pytest.approx(0.0, abs=1e-12)

    def test_a_mirror_image_is_not_superposed(self):
        assert kabsch_rmsd(self.COORDS * np.array([1, 1, -1]), self.COORDS) > 0.1

    def test_one_displaced_atom(self):
        p = np.array([[0.0, 0, 0], [1, 0, 0]])
        q = np.array([[0.0, 0, 0], [3, 0, 0]])
        # Centred: ±0.5 vs ±1.5 along x, so each atom is 1 Å off.
        assert kabsch_rmsd(p, q) == pytest.approx(1.0)

    def test_shapes_must_match(self):
        with pytest.raises(ValueError):
            kabsch_rmsd(self.COORDS, self.COORDS[:3])


def _pick(state, e_sp=None, e_comb=None, v_ox=None, v_red=None, v_spin=None, mecn=True) -> StatePick:
    return StatePick(state, 1, 1, None, e_sp, None, e_comb, v_ox, v_red, v_spin, opt_mecn=mecn, sp_mecn=mecn)


class TestDerived:
    def test_triplet_gap_and_reorganisation(self):
        ana = _compute_derived({
            "S0": _pick("S0", e_sp=-100.0, e_comb=-99.9, v_spin=-99.85),
            "T1": _pick("T1", e_sp=-99.88, e_comb=-99.79, v_spin=-99.97),
        }, True, "lowest_energy")
        assert ana["triplet"]["dE_adiabatic_h"] == pytest.approx(0.11)
        assert ana["triplet"]["lambda_fwd_h"] == pytest.approx(0.03)   # E_T1(S0 geom) − E_T1(T1 geom)
        assert ana["triplet"]["lambda_bwd_h"] == pytest.approx(0.03)   # E_S0(T1 geom) − E_S0(S0 geom)

    def test_oxidation_sign_value_and_lambdas(self):
        ana = _compute_derived({
            "S0": _pick("S0", e_sp=-100.0, e_comb=-99.9, v_ox=-99.7),
            "ox": _pick("ox", e_sp=-99.75, e_comb=-99.65, v_red=-99.98),
        }, True, "lowest_energy")
        assert ana["ox"]["dG_h"] == pytest.approx(0.25)
        assert ana["ox"]["E_vs_sce_v"] == pytest.approx(0.25 * HARTREE_EV - 4.42)
        assert ana["ox"]["lambda_fwd_h"] == pytest.approx(0.05)
        assert ana["ox"]["lambda_bwd_h"] == pytest.approx(0.02)

    def test_a_favourable_reduction_is_a_positive_red_dg_and_a_less_negative_potential(self):
        # red 0.1 Eh below S0: reduction is downhill, red_dG = G(S0) − G(red) = +0.1.
        ana = _compute_derived({
            "S0": _pick("S0", e_sp=-100.0, e_comb=-99.9, v_red=-100.05),
            "red": _pick("red", e_sp=-100.1, e_comb=-100.0, v_ox=-99.96),
        }, True, "lowest_energy")
        assert ana["red"]["dG_h"] == pytest.approx(0.1)
        assert ana["red"]["E_vs_sce_v"] == pytest.approx(0.1 * HARTREE_EV - 4.42)
        assert ana["red"]["lambda_fwd_h"] == pytest.approx(0.05)
        assert ana["red"]["lambda_bwd_h"] == pytest.approx(0.04)

    def test_no_potential_outside_mecn(self):
        ana = _compute_derived({"S0": _pick("S0", e_comb=-1.0, mecn=False),
                                "red": _pick("red", e_comb=-1.1, mecn=False)}, False, "lowest_energy")
        assert ana["red"]["dG_h"] == pytest.approx(0.1)
        assert ana["red"]["E_vs_sce_v"] is None and "note" not in ana["red"]


class TestSolvation:
    @pytest.mark.parametrize("header", [
        "!B3LYP CPCM(MeCN)", "!B3LYP CPCMC(MeCN)", "!B3LYP SMD(CH3CN)", "! B3LYP CPCM( acetonitrile )",
        '%cpcm smd true SMDsolvent "acetonitrile" end', '%cpcm\n  solvent = "MeCN"\nend',
    ])
    def test_mecn(self, header):
        assert solvation.is_mecn(header)

    @pytest.mark.parametrize("header", [None, "", "!B3LYP def2-SVP", "!B3LYP CPCM(water)", "!B3LYP CPCM"])
    def test_not_mecn(self, header):
        assert not solvation.is_mecn(header)

    def test_solvent_names_in_order(self):
        assert solvation.solvents('!B3LYP CPCMC(Toluene)\n%cpcm SMDsolvent "water" end') == ["toluene", "water"]


def test_methods_page_states_the_clamped_maxcore():
    assert "%maxcore up to 2500 MB" in IncreaseResources(mem_per_core=4000).describe()


def test_every_retry_strategy_describes_itself_from_its_constants():
    text = {type(s).__name__: s.describe() for s in build_strategies()}
    assert "MEMORY=6gb" in text["IncreaseNBOMemory"] and "half the job's --mem" in text["IncreaseNBOMemory"]
    assert "at least 1000, never lowered" in text["IncreaseMaxIter"]
    assert "MaxIter of at least 500" in text["RecoverSinglepointSCF"]
    assert "Sthresh 1e-6" in text["RaiseOverlapThreshold"]
    assert "25 %" in text["IncreaseResources"] and "1.5x" in text["IncreaseMP2ResponseMemory"]


def test_compact_json_still_flags_an_nmr_molecule(db, monkeypatch):
    with get_session() as session:
        mol = Molecule(smiles="C", project_name=PROJECT)
        session.add(mol)
        session.commit()
        session.add(MoleculeState(molecule_id=mol.id, description="S0", multiplicity=1, charge=0,
                                  metadata_json=json.dumps({"request_spec_nmr": True}, separators=(",", ":"))))
        session.commit()
    pending = {"molecules": [{"nmr": {"reference": {"H": {"compound": "TMS", "status": "pending"}}}}]}
    monkeypatch.setattr(spectroscopy, "analyze_spectra", lambda name, **kwargs: pending)
    assert spectroscopy.pending_nmr_references(PROJECT) == ["TMS"]


def test_an_archived_project_is_read_under_the_settings_given(db, tmp_path):
    _standard(db)
    PipelineExtractor(PROJECT, db).archive_project(db.export_data_path, db.comp_data_path)
    elsewhere = Settings()
    elsewhere.storage.data_path = str(tmp_path / "elsewhere")
    set_active_settings(elsewhere)
    payload = state_analysis.analyze_project(PROJECT, use_cache=False, settings=db)
    assert payload["archived"] and payload["archive_source"].startswith(str(db.export_data_path))
    assert state_analysis.analyze_project(PROJECT, use_cache=False)["archive_source"] is None


def test_an_export_extracts_once(db, monkeypatch):
    _standard(db)
    calls = []
    real = PipelineExtractor.extract_results
    monkeypatch.setattr(PipelineExtractor, "extract_results",
                        lambda self, all_conformers=False: calls.append(all_conformers) or real(self, all_conformers))
    PipelineExtractor(PROJECT, db).export_tree(db.export_data_path)
    assert calls == [True]


def test_the_workbook_states_the_redox_sign_and_sce_source(db):
    _standard(db, ox=True)
    wb = load_workbook(io.BytesIO(state_analysis.build_xlsx_bytes(state_analysis.analyze_project(PROJECT, False))))
    rows = {r[0].value: r[1].value for r in wb["Summary"].iter_rows()}
    assert rows["Redox ΔG sign"].startswith("ox_dG = G(ox) − G(S0); red_dG = G(S0) − G(red)")
    assert "4.429" in rows["SCE convention"] and rows["Molecules"] == 1
