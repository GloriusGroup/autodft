"""r2SCAN-3c as the default optimisation header: seeding, submission, Advanced settings and job inputs."""

from __future__ import annotations

import copy
import json

import pytest
from sqlmodel import select

from autodft.config import Settings
from autodft.db import get_session
from autodft.engine import entrypoint_processor as ep
from autodft.models import CalculationEntrypoint, ComputationHeader, Molecule, MoleculeState
from autodft.qm.orca import advanced, blocks, ts_inputs
from autodft.qm.orca.defaults import (
    DEFAULT_HEADER_OPTIMIZATION, DEFAULT_HEADER_SINGLEPOINT, R2SCAN3C_HEADER, SEED_HEADERS, WB97XD3_SVP_HEADER,
)
from autodft.qm.orca.retry import FailureInfo, RaiseOverlapThreshold, TightenConvergence
from tests.conftest import api_client
from tests.fixtures.advanced.generate import CASES, render

SETTINGS = advanced.defaults(Settings())
COMPOSITE = {**SETTINGS["optimization"], "ri": "omit", "aux_basis": "omit"}
HEADERS = {
    "confsearch": '!GOAT XTB\n%xtb\n  XTBInputString "--gxtb"\nend\n%GOAT\nMAXEN 10.0\nEND\n',
    "optimization": R2SCAN3C_HEADER,
    "singlepoint": DEFAULT_HEADER_SINGLEPOINT,
}
GEOM = "%geom\n  Convergence Normal\nend\n"
TAIL = "%maxcore 2000\n%pal nprocs 12 end\n%scf\n  Convergence Tight\nend\n"


def test_the_default_optimisation_header_is_r2scan_3c():
    assert DEFAULT_HEADER_OPTIMIZATION == R2SCAN3C_HEADER == "!r2SCAN-3c\n"
    assert WB97XD3_SVP_HEADER == "!wB97X-D3 def2-SVP\n"
    assert DEFAULT_HEADER_SINGLEPOINT == "!wB97X-D3 def2-TZVP\n"


def test_seed_headers_keep_wb97x_d3_svp_and_add_r2scan_3c_last():
    rows = [(h["kind"], h["description"], h["header_text"]) for h in SEED_HEADERS]
    assert ("optimization", "wB97X-D3 / def2-SVP", "!wB97X-D3 def2-SVP\n") in rows[:-1]
    assert rows[-1] == ("optimization", "r2SCAN-3c", "!r2SCAN-3c\n")


def test_init_db_adds_r2scan_3c_to_an_old_table_and_edits_no_row(tmp_path):
    from autodft.db import _ensure_default_headers, get_engine, reset_engine

    settings = Settings()
    settings.storage.data_path = str(tmp_path)
    reset_engine()
    try:
        from sqlmodel import Session, SQLModel

        engine = get_engine(settings)
        SQLModel.metadata.create_all(engine)
        with Session(engine) as session:
            for h in SEED_HEADERS[:-1]:
                session.add(ComputationHeader(header_text=h["header_text"], kind=h["kind"], description="mine"))
            session.commit()
        _ensure_default_headers(engine)
        with Session(engine) as session:
            rows = session.exec(select(ComputationHeader).order_by(ComputationHeader.id)).all()
        assert [r.description for r in rows[:-1]] == ["mine"] * (len(SEED_HEADERS) - 1)
        assert (rows[-1].id, rows[-1].header_text, rows[-1].kind) == (len(SEED_HEADERS), "!r2SCAN-3c\n", "optimization")
    finally:
        reset_engine()


@pytest.fixture()
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(ep, "_generate_initial_xyz", lambda s: "C 0 0 0\nH 1 0 0\n")
    with api_client(tmp_path, user="nho", project="p") as env:
        yield env


def _process(settings):
    with get_session() as session:
        while ep.process_next_entrypoint(session, settings):
            session.commit()
        session.commit()


def _s0(smiles):
    with get_session() as session:
        state = session.exec(select(MoleculeState).join(Molecule, Molecule.id == MoleculeState.molecule_id)
                             .where(Molecule.smiles == smiles, MoleculeState.description == "S0")).one()
        header = session.get(ComputationHeader, state.optimization_header_id)
        return state.optimization_header_id, header.header_text, json.loads(state.metadata_json)


def test_a_new_submission_runs_r2scan_3c_without_ri_or_aux_basis(api):
    client, key, settings = api
    r = client.post("/api/submit", headers=key, json={"smiles": "CC(C)=O", "project": "p"})
    assert r.status_code == 200, r.text
    _process(settings)
    _, text, meta = _s0("CC(C)=O")
    assert text == "!r2SCAN-3c\n"
    assert meta["advanced"]["optimization"] == COMPOSITE
    # The singlepoint keeps the config's RI and auxiliary basis.
    assert meta["advanced"]["singlepoint"] == SETTINGS["singlepoint"]


@pytest.mark.parametrize("key, value", [("ri", "RIJCOSX"), ("ri", "NoRI"), ("aux_basis", "def2/J"),
                                        ("aux_basis", "AutoAux")])
def test_an_explicit_ri_or_aux_basis_for_r2scan_3c_is_refused(api, key, value):
    client, auth, _ = api
    r = client.post("/api/submit", headers=auth, json={
        "smiles": "CCO", "project": "p", "advanced": {"optimization": {key: value}}})
    assert r.status_code == 400
    assert r.json()["detail"] == (f"advanced.optimization.{key}: r2SCAN-3c sets its own basis, RI and auxiliary "
                                  f"basis; leave {key} at omit")


def test_omit_and_the_old_header_keep_their_settings(api):
    client, auth, settings = api
    ok = client.post("/api/submit", headers=auth, json={
        "smiles": "CCO", "project": "p", "advanced": {"optimization": {"ri": "omit", "grid": "DEFGRID2"}}})
    assert ok.status_code == 200, ok.text
    with get_session() as session:
        old = session.exec(select(ComputationHeader).where(
            ComputationHeader.header_text == WB97XD3_SVP_HEADER, ComputationHeader.kind == "optimization")).one().id
    r = client.post("/api/submit", headers=auth, json={"smiles": "c1ccccc1O", "project": "p",
                                                       "header_optimization_id": old})
    assert r.status_code == 200, r.text
    _process(settings)
    assert _s0("CCO")[2]["advanced"]["optimization"] == {**COMPOSITE, "grid": "DEFGRID2"}
    hid, text, meta = _s0("Oc1ccccc1")
    assert (hid, text) == (old, WB97XD3_SVP_HEADER)
    assert meta["advanced"]["optimization"] == SETTINGS["optimization"]


def _old_default_project(session):
    """A project that ran on the old default: its own wB97X-D3/def2-SVP header row."""
    headers = [ComputationHeader(header_text=t, kind=k) for t, k in (
        (HEADERS["confsearch"], "confsearch"), (WB97XD3_SVP_HEADER, "optimization"),
        (DEFAULT_HEADER_SINGLEPOINT, "singlepoint"))]
    session.add_all(headers)
    session.commit()
    mol = Molecule(smiles="CCO", project_name="nho/p")
    session.add(mol)
    session.commit()
    session.add(MoleculeState(
        molecule_id=mol.id, description="S0", multiplicity=1, charge=0,
        metadata_json=json.dumps({"max_conformers_S0": 1, "advanced": SETTINGS}),
        confsearch_header_id=headers[0].id, optimization_header_id=headers[1].id,
        singlepoint_header_id=headers[2].id))


def test_extend_of_an_old_project_keeps_its_header(tmp_path, monkeypatch):
    monkeypatch.setattr(ep, "_generate_initial_xyz", lambda s: "C 0 0 0\nH 1 0 0\n")
    with api_client(tmp_path, user="nho", project="p", seed=_old_default_project) as (client, key, settings):
        old, _, _ = _s0("CCO")
        r = client.post("/api/projects/p/extend", headers=key, json={"request_t1": True})
        assert r.status_code == 200 and len(r.json()["queued"]) == 1, r.text
        with get_session() as session:
            entry = session.exec(select(CalculationEntrypoint)).one()
            assert entry.header_optimization == WB97XD3_SVP_HEADER
        _process(settings)
        with get_session() as session:
            assert session.exec(select(CalculationEntrypoint)).one().processing_error is None
            t1 = session.exec(select(MoleculeState).where(MoleculeState.description == "T1")).one()
            assert t1.optimization_header_id == old
            assert json.loads(t1.metadata_json)["advanced"] == SETTINGS


def test_composite_method():
    assert advanced.composite_method("!r2SCAN-3c\n") == "r2SCAN-3c"
    assert advanced.composite_method("! B97-3c\n# r2SCAN-3c\n") == "B97-3c"
    assert advanced.composite_method("!wB97X-D3 def2-SVP\n# r2SCAN-3c\n") is None
    assert advanced.composite_method(None) is None


def test_for_submission_drops_the_config_ri_and_keeps_stored_settings():
    headers = (HEADERS["confsearch"], R2SCAN3C_HEADER, DEFAULT_HEADER_SINGLEPOINT)
    full, error = advanced.for_submission(None, headers, Settings())
    assert error is None and full["optimization"] == COMPOSITE and full["singlepoint"] == SETTINGS["singlepoint"]
    stored = copy.deepcopy(SETTINGS)
    assert advanced.for_submission(stored, headers, Settings())[1].startswith("advanced.optimization.ri:")
    assert advanced.for_submission(stored, headers, Settings(), stored=True) == (stored, None)
    sp3c = advanced.for_submission({"singlepoint": {"aux_basis": "def2/J"}},
                                   (None, WB97XD3_SVP_HEADER, R2SCAN3C_HEADER), Settings())
    assert sp3c == (None, "advanced.singlepoint.aux_basis: r2SCAN-3c sets its own basis, RI and auxiliary basis; "
                          "leave aux_basis at omit")


def _input(tmp_path, name, settings=None, **metadata):
    task_type, description, multiplicity, base = CASES[name]
    return render(tmp_path, task_type, description, multiplicity,
                  {**base, **metadata, "advanced": settings or {**SETTINGS, "optimization": COMPOSITE}}, HEADERS)[0]


def test_opt_freq_input(tmp_path):
    assert _input(tmp_path, "optimization") == (
        "!r2SCAN-3c\n! DEFGRID3 CPCM(MeCN) Opt Freq\n" + TAIL + GEOM + "\n*xyzfile 0 1 input.xyz\n\n")


def test_opt_freq_input_in_cpcm_water_and_gas_phase(tmp_path):
    water = {**SETTINGS, "optimization": {**COMPOSITE, "solvent": "water"}}
    assert _input(tmp_path / "w", "optimization", water).startswith("!r2SCAN-3c\n! DEFGRID3 CPCM(water) Opt Freq\n")
    gas = {**SETTINGS, "optimization": {**COMPOSITE, "solvation": "omit"}}
    assert _input(tmp_path / "g", "optimization", gas).startswith("!r2SCAN-3c\n! DEFGRID3 Opt Freq\n")


def test_t1_and_esd_inputs(tmp_path):
    t1 = _input(tmp_path / "t1", "optimization_esd_t1")
    assert t1.startswith("!r2SCAN-3c\n! DEFGRID3 CPCM(MeCN) Opt Freq\n") and "Convergence Tight\nend\n" in t1
    s1 = _input(tmp_path / "s1", "optimization_esd_s1")
    assert s1.startswith("!r2SCAN-3c\n! DEFGRID3 CPCM(MeCN) Opt Freq\n")
    assert "%tddft\n  nroots 5\n  iroot 1\n  tda true\n  cpcmeq true\nend\n" in s1
    # The SOC singlepoint stays on the singlepoint header.
    assert _input(tmp_path / "soc", "singlepoint_soc").startswith(
        "!wB97X-D3 def2-TZVP\n! RIJCOSX def2/J DEFGRID3 CPCM(MeCN)\n")


def test_uvvis_nmr_and_nbo_stay_on_the_singlepoint_header(tmp_path):
    for name in ("singlepoint_uvvis", "singlepoint_nmr", "singlepoint_nbo_densities"):
        assert _input(tmp_path / name, name).startswith("!wB97X-D3 def2-TZVP"), name


def test_ts_opt_and_irc_inputs():
    rendered = advanced.render_settings(R2SCAN3C_HEADER, COMPOSITE, "optimization")
    ts = ts_inputs.ts_opt_header(rendered, [0, 3])
    assert ts.startswith("!r2SCAN-3c\n! DEFGRID3 CPCM(MeCN) OptTS Freq\n")
    irc = ts_inputs.irc_header(rendered)
    assert irc.startswith("!r2SCAN-3c\n! DEFGRID3 CPCM(MeCN) IRC\n")


def _route(text):
    return [line for line in text.splitlines() if line.lstrip().startswith("!")]


@pytest.mark.parametrize("strategy", [TightenConvergence(), RaiseOverlapThreshold()])
def test_retries_leave_the_3c_route_alone(strategy):
    inp = advanced.render_settings(R2SCAN3C_HEADER, COMPOSITE, "optimization") + "\n*xyzfile 0 1 input.xyz\n"
    out, _ = strategy.modify(inp, "", FailureInfo(fail_reason="x", previous_job_path="", attempt=2))
    assert _route(out) == ["!r2SCAN-3c", "! DEFGRID3 CPCM(MeCN) Opt Freq"]


def test_tighten_on_a_legacy_3c_header_adds_only_tightscf():
    out, _ = TightenConvergence().modify("!r2SCAN-3c Opt Freq\n\n*xyzfile 0 1 input.xyz\n", "",
                                        FailureInfo(fail_reason="x", previous_job_path="", attempt=2))
    assert _route(out) == ["!r2SCAN-3c Opt Freq TightSCF"]
    assert not blocks.has_keyword(out, "def2/J")


def test_methods_page_names_the_3c_method_for_ri_and_aux_basis():
    from autodft.analysis.methods import _settings_table

    table = _settings_table({"confsearch": HEADERS["confsearch"], "optimization": R2SCAN3C_HEADER,
                             "singlepoint": DEFAULT_HEADER_SINGLEPOINT},
                            {**SETTINGS, "optimization": COMPOSITE}, [], {})
    assert table["optimization"]["ri"] == table["optimization"]["aux_basis"] == {"value": "r2SCAN-3c",
                                                                                 "source": "header"}
    assert table["singlepoint"]["ri"] == {"value": "RIJCOSX", "source": "setting"}


ESD_7_REFUSAL = ("ESD needs TD-DFT excited-state gradients, which ORCA 7 does not provide for r2SCAN-3c; "
                 "choose ORCA 6.1 or a hybrid optimisation header (e.g. wB97X-D3/def2-SVP).")


@pytest.mark.parametrize("header, version, refused", [
    ("!r2SCAN-3c\n", "7.0", True), ("!r2SCAN-3c\n", "6.1", False), ("!r2SCAN-3c\n", None, False),
    ("!r2SCAN0 def2-SVP\n", "7.0", True), ("!SCAN def2-SVP\n", "7.0", False),
    ("!wB97X-D3 def2-SVP\n", "7.0", False), ("!wB97X-D3 def2-SVP # r2SCAN-3c\n", "7.0", False),
    ("!r2SCAN-D4 def2-TZVP\n", "7.0", True), ("!r2SCAN0-D4 def2-SVP\n", "7.0", True),
    ("!r2SCANh-D4 def2-SVP\n", "7.0", True), ("!R2SCAN-3C\n", "7.0", True), ("!UKS\n! r2SCAN-3c\n", "7.0", True),
    ("#!r2SCAN-3c\n!wB97X-D3 def2-SVP\n", "7.0", False), ("!r2SCAN-3cX\n", "7.0", False),
])
def test_esd_on_r2scan_needs_orca_6(header, version, refused):
    from autodft import categories

    reason = categories.rejection({"multiplicity": 1}, {categories.ESD: True}, header, DEFAULT_HEADER_SINGLEPOINT,
                                  advanced=SETTINGS, orca_version=version)
    if refused:
        method = next(t for line in header.splitlines() if line.startswith("!") for t in line[1:].split()
                      if t.lower().startswith("r2scan"))
        assert reason == ESD_7_REFUSAL.replace("r2SCAN-3c", method)
    else:
        assert reason is None


@pytest.mark.parametrize("version, status", [(None, 400), ("7.0", 400), ("6.1", 200)])
def test_esd_submission_refused_on_orca_7_only(api, version, status):
    client, key, _ = api
    body = {"smiles": "C=O", "project": "p", "request_esd": True, **({"orca_version": version} if version else {})}
    r = client.post("/api/submit", headers=key, json=body)
    assert r.status_code == status, r.text
    if status == 400:
        assert r.json() == {"detail": ESD_7_REFUSAL, "code": "invalid_option", "validation": r.json()["validation"]}
    batch = client.post("/api/submit-batch", headers=key, json={**body, "smiles_list": ["CC=O"], "project": "q"})
    assert [x["detail"] for x in batch.json()["rejected"]] == ([ESD_7_REFUSAL] if status == 400 else [])


def test_extend_adding_esd_follows_each_molecules_version(api):
    client, key, settings = api
    for smiles, version in (("C=O", "7.0"), ("CC=O", "6.1")):
        assert client.post("/api/submit", headers=key, json={
            "smiles": smiles, "project": "p", "orca_version": version}).status_code == 200
    _process(settings)
    r = client.post("/api/projects/p/extend", headers=key, json={"request_esd": True}).json()
    assert r["rejected"] == [{"smiles": "C=O", "detail": ESD_7_REFUSAL, "code": "invalid_option"}]
    assert [q["smiles"] for q in r["queued"]] == ["CC=O"]


def test_expansion_refuses_esd_on_orca_7(api):
    _, _, settings = api
    with get_session() as session:
        session.add(CalculationEntrypoint(
            smiles="C=O", header_optimization=R2SCAN3C_HEADER, header_singlepoint=DEFAULT_HEADER_SINGLEPOINT,
            request_metadata=json.dumps({"project_name": "nho/p", "request_esd": True, "orca_version": "7.0",
                                         "advanced": {}})))
        session.commit()
    _process(settings)
    with get_session() as session:
        assert ESD_7_REFUSAL in session.exec(select(CalculationEntrypoint)).one().processing_error


@pytest.mark.parametrize("header", ["!r2SCAN-3c\n", "!B97-3c\n"])
def test_a_queued_entry_keeps_the_advanced_it_was_accepted_with(api, header):
    """An entry queued before the 3c rule stores the config's RI and auxiliary basis; expansion runs it as is."""
    _, _, settings = api
    with get_session() as session:
        session.add(CalculationEntrypoint(
            smiles="CCO", header_optimization=header, header_singlepoint=DEFAULT_HEADER_SINGLEPOINT,
            request_metadata=json.dumps({"project_name": "nho/p", "orca_version": "7.0", "advanced": SETTINGS})))
        session.commit()
    _process(settings)
    with get_session() as session:
        assert session.exec(select(CalculationEntrypoint)).one().processing_error is None
    assert _s0("CCO")[2]["advanced"] == SETTINGS


def test_a_queued_entry_without_ri_settings_drops_the_config_ones(api):
    _, _, settings = api
    with get_session() as session:
        session.add(CalculationEntrypoint(
            smiles="CCO", header_optimization=R2SCAN3C_HEADER, header_singlepoint=DEFAULT_HEADER_SINGLEPOINT,
            request_metadata=json.dumps({"project_name": "nho/p", "advanced": {"optimization": {"grid": "DEFGRID2"}}})))
        session.commit()
    _process(settings)
    assert _s0("CCO")[2]["advanced"]["optimization"] == {**COMPOSITE, "grid": "DEFGRID2"}


@pytest.fixture()
def old_project(tmp_path, monkeypatch):
    monkeypatch.setattr(ep, "_generate_initial_xyz", lambda s: "C 0 0 0\nH 1 0 0\n")
    with api_client(tmp_path, user="nho", project="p", seed=_old_default_project) as env:
        yield env


def _ids(smiles):
    with get_session() as session:
        state = session.exec(select(MoleculeState).join(Molecule, Molecule.id == MoleculeState.molecule_id)
                             .where(Molecule.smiles == smiles, MoleculeState.description == "S0")).one()
        return state.confsearch_header_id, state.optimization_header_id, state.singlepoint_header_id


def test_a_plain_submit_into_a_project_takes_its_headers(old_project):
    client, key, settings = old_project
    r = client.post("/api/submit", headers=key, json={"smiles": "Oc1ccccc1", "project": "p", "request_esd": True})
    assert r.status_code == 200, r.text  # ESD runs on the project's wB97X-D3, also on ORCA 7
    _process(settings)
    assert _ids("Oc1ccccc1") == _ids("CCO")
    assert _s0("Oc1ccccc1")[1] == WB97XD3_SVP_HEADER


def test_a_named_header_and_a_new_project_take_their_own(old_project):
    client, key, settings = old_project
    with get_session() as session:
        r2 = session.exec(select(ComputationHeader).where(ComputationHeader.header_text == R2SCAN3C_HEADER)).one().id
    for smiles, project, extra in (("Oc1ccccc1", "p", {"header_optimization_id": r2}), ("CC=O", "q", {})):
        assert client.post("/api/submit", headers=key, json={
            "smiles": smiles, "project": project, **extra}).status_code == 200
    _process(settings)
    assert _s0("Oc1ccccc1")[1] == _s0("CC=O")[1] == R2SCAN3C_HEADER
    with get_session() as session:
        sp = [session.get(ComputationHeader, _ids(s)[2]).header_text for s in ("Oc1ccccc1", "CCO")]
    assert sp == [DEFAULT_HEADER_SINGLEPOINT] * 2  # the singlepoint still follows the project


def test_a_deleted_project_header_falls_back_to_the_default(old_project):
    client, key, settings = old_project
    with get_session() as session:
        for row in session.exec(select(ComputationHeader).where(ComputationHeader.header_text == WB97XD3_SVP_HEADER)):
            row.deleted = True
            session.add(row)
        session.commit()
    assert client.post("/api/submit", headers=key, json={"smiles": "Oc1ccccc1", "project": "p"}).status_code == 200
    _process(settings)
    assert _s0("Oc1ccccc1")[1] == R2SCAN3C_HEADER


def test_a_mixed_project_takes_the_default_and_is_flagged(old_project):
    client, key, settings = old_project
    with get_session() as session:
        r2 = session.exec(select(ComputationHeader).where(ComputationHeader.header_text == R2SCAN3C_HEADER)).one().id
    assert client.post("/api/submit", headers=key, json={
        "smiles": "Oc1ccccc1", "project": "p", "header_optimization_id": r2}).status_code == 200
    _process(settings)
    assert client.post("/api/submit", headers=key, json={"smiles": "CC=O", "project": "p"}).status_code == 200
    _process(settings)
    assert _s0("CC=O")[1] == R2SCAN3C_HEADER
    methods = client.get("/api/projects/p/methods", headers=key).json()
    assert methods["pipeline"]["headers_mixed"] == {"optimization": [R2SCAN3C_HEADER, WB97XD3_SVP_HEADER]}


def test_one_header_set_is_not_flagged(old_project):
    client, key, _ = old_project
    assert client.get("/api/projects/p/methods", headers=key).json()["pipeline"]["headers_mixed"] == {}


def test_a_legacy_projects_full_headers_are_no_fallback(api):
    from tests.test_advanced_submission import _legacy_project

    client, key, settings = api
    _legacy_project(settings)
    assert client.post("/api/submit", headers=key, json={"smiles": "CC=O", "project": "p"}).status_code == 200
    _process(settings)
    assert _s0("CC=O")[1] == R2SCAN3C_HEADER


# -- a plain Submit inherits the project's method family --------------------------------

TIGHT_GAS = {**SETTINGS, "optimization": {**SETTINGS["optimization"], "geom_convergence": "Tight",
                                          "solvation": "omit"}}


def _family_project(advanced=TIGHT_GAS, version="6.1", extra=()):
    """A seed: nho/p's CCO S0 at wB97X-D3/def2-SVP with *advanced* on ORCA *version*; *extra* more (smiles, adv, ver)."""
    def seed(session):
        headers = [ComputationHeader(header_text=t, kind=k) for t, k in (
            (HEADERS["confsearch"], "confsearch"), (WB97XD3_SVP_HEADER, "optimization"),
            (DEFAULT_HEADER_SINGLEPOINT, "singlepoint"))]
        session.add_all(headers)
        session.commit()
        for smiles, adv, ver, archived in (("CCO", advanced, version, False), *extra):
            mol = Molecule(smiles=smiles, project_name="nho/p", archived=archived)
            session.add(mol)
            session.commit()
            session.add(MoleculeState(
                molecule_id=mol.id, description="S0", multiplicity=1, charge=0,
                metadata_json=json.dumps({"advanced": adv, "orca_version": ver}),
                confsearch_header_id=headers[0].id, optimization_header_id=headers[1].id,
                singlepoint_header_id=headers[2].id))
    return seed


def _family(tmp_path, monkeypatch, seed, user="nho"):
    monkeypatch.setattr(ep, "_generate_initial_xyz", lambda s: "C 0 0 0\nH 1 0 0\n")
    return api_client(tmp_path, user=user, project="p", seed=seed)


def test_a_plain_submit_inherits_the_projects_advanced_and_orca_version(tmp_path, monkeypatch):
    with _family(tmp_path, monkeypatch, _family_project()) as (client, key, settings):
        assert client.post("/api/submit", headers=key, json={"smiles": "CC=O", "project": "p"}).status_code == 200
        _process(settings)
        _, text, meta = _s0("CC=O")
        assert text == WB97XD3_SVP_HEADER and meta["orca_version"] == "6.1"
        assert advanced.method_settings(meta["advanced"]) == advanced.method_settings(TIGHT_GAS)


def test_what_the_request_names_wins(tmp_path, monkeypatch):
    with _family(tmp_path, monkeypatch, _family_project()) as (client, key, settings):
        r = client.post("/api/submit", headers=key, json={
            "smiles": "CC=O", "project": "p", "orca_version": "7.0",
            "advanced": {"optimization": {"geom_convergence": "Normal"}}})
        assert r.status_code == 200, r.text
        _process(settings)
        meta = _s0("CC=O")[2]
        assert meta["orca_version"] == "7.0"
        # The named key wins; the rest of the stage is still the project's.
        assert meta["advanced"]["optimization"] == {**TIGHT_GAS["optimization"], "geom_convergence": "Normal"}


def test_a_mixed_project_gets_the_defaults_and_flags(tmp_path, monkeypatch):
    seed = _family_project(extra=(("CC#N", SETTINGS, "7.0", False),))
    with _family(tmp_path, monkeypatch, seed) as (client, key, settings):
        assert client.post("/api/submit", headers=key, json={"smiles": "CC=O", "project": "p"}).status_code == 200
        _process(settings)
        meta = _s0("CC=O")[2]
        assert meta["orca_version"] == settings.orca.default_version
        assert meta["advanced"]["optimization"] == SETTINGS["optimization"]
        assert _s0("CC=O")[1] == WB97XD3_SVP_HEADER  # one header text: still the project's
        pipeline = client.get("/api/projects/p/methods", headers=key).json()["pipeline"]
        assert pipeline["advanced_mixed"] == ["optimization"]
        assert pipeline["headers_mixed"] == {}


def test_archived_molecules_are_not_counted(tmp_path, monkeypatch):
    seed = _family_project(extra=(("CC#N", SETTINGS, "7.0", True),))
    with _family(tmp_path, monkeypatch, seed) as (client, key, settings):
        defaults = client.get("/api/submit-defaults", headers=key, params={"project": "p"}).json()
        assert defaults["orca_version"] == "6.1"
        pipeline = client.get("/api/projects/p/methods", headers=key).json()["pipeline"]
        assert pipeline["advanced_mixed"] == [] and pipeline["headers_mixed"] == {}


@pytest.mark.parametrize("project", ["p", "new"])
def test_submit_defaults_are_what_a_plain_submit_stores(tmp_path, monkeypatch, project):
    with _family(tmp_path, monkeypatch, _family_project()) as (client, key, settings):
        shown = client.get("/api/submit-defaults", headers=key, params={"project": project}).json()
        assert client.post("/api/submit", headers=key, json={"smiles": "CC=O", "project": project}).status_code == 200
        _process(settings)
        ids, (_, text, meta) = _ids("CC=O"), _s0("CC=O")
        assert shown["project"] == f"nho/{project}"
        assert [shown["headers"][s]["text"] for s in ("confsearch", "optimization", "singlepoint")][1] == text
        with get_session() as session:
            assert [session.get(ComputationHeader, i).header_text for i in ids] == [
                shown["headers"][s]["text"] for s in ("confsearch", "optimization", "singlepoint")]
        assert (shown["advanced"], shown["orca_version"]) == (meta["advanced"], meta["orca_version"])
        assert shown["inherited"] == ({"headers": ["confsearch", "optimization", "singlepoint"],
                                       "advanced": ["confsearch", "optimization", "singlepoint"],
                                       "orca_version": True} if project == "p"
                                      else {"headers": [], "advanced": [], "orca_version": False})


def test_an_admins_bare_name_is_the_admins_own_project(tmp_path, monkeypatch):
    with _family(tmp_path, monkeypatch, _family_project(), user=None) as (client, key, settings):
        shown = client.get("/api/submit-defaults", headers=key, params={"project": "p"}).json()
        assert shown["project"] == "admin/p" and shown["headers"]["optimization"]["text"] == R2SCAN3C_HEADER


# -- the resolved method family in replies, unconfigured versions, Methods flags --------------------


def test_the_submit_reply_names_the_method_family(tmp_path, monkeypatch):
    with _family(tmp_path, monkeypatch, _family_project()) as (client, key, settings):
        one = client.post("/api/submit", headers=key, json={"smiles": "CC=O", "project": "p"}).json()
        batch = client.post("/api/submit-batch", headers=key, json={
            "smiles_list": ["CC#N"], "project": "p", "orca_version": "7.0"}).json()
        shown = client.get("/api/submit-defaults", headers=key, params={"project": "p"}).json()
        assert one["method"] == {k: v for k, v in shown.items() if k != "project"}
        assert one["method"]["headers"]["optimization"]["text"] == WB97XD3_SVP_HEADER
        assert one["method"]["inherited"]["orca_version"] is True and one["method"]["warnings"] == []
        assert batch["method"]["orca_version"] == "7.0" and batch["method"]["inherited"]["orca_version"] is False


def test_a_dry_run_names_the_method_family_and_the_mcp_schema_carries_it(tmp_path, monkeypatch):
    from autodft import service
    from autodft.api.identity import Identity
    from autodft.api.mcp_server import Submitted
    from autodft.schemas import Submission

    with _family(tmp_path, monkeypatch, _family_project()):
        out = service.submit(Identity(username="nho", is_admin=False),
                             Submission(smiles="CC=O", project="p"), dry_run=True)
        assert out["queued"] and out["method"]["orca_version"] == "6.1"
        assert out["method"]["inherited"]["advanced"] == ["confsearch", "optimization", "singlepoint"]
        assert Submitted(**out).method == out["method"]


def test_the_cli_dry_run_prints_the_method_family(tmp_path, monkeypatch, site_config):
    from typer.testing import CliRunner

    from autodft.cli.main import app as cli_app

    with _family(tmp_path, monkeypatch, _family_project()):
        result = CliRunner().invoke(cli_app, ["submit", "--config", str(site_config), "--smiles", "CC=O",
                                              "--project", "p", "--user", "nho", "--dry-run"])
        assert result.exit_code == 0, result.output
        text = " ".join(result.output.split())
        assert "optimization: !wB97X-D3 def2-SVP (the project's)" in text
        assert "ORCA 6.1 (the project's)" in text
        assert "Advanced: the project's for confsearch, optimization, singlepoint" in text


def test_an_unconfigured_project_version_falls_back_with_a_warning(tmp_path, monkeypatch):
    with _family(tmp_path, monkeypatch, _family_project(version="5.0")) as (client, key, settings):
        shown = client.get("/api/submit-defaults", headers=key, params={"project": "p"})
        assert shown.status_code == 200, shown.text
        r = client.post("/api/submit", headers=key, json={"smiles": "CC=O", "project": "p"})
        assert r.status_code == 200, r.text
        method = r.json()["method"]
        assert method["orca_version"] == settings.orca.default_version and not method["inherited"]["orca_version"]
        assert method["warnings"] == [
            f"The project's molecules run on ORCA 5.0, which [orca.versions] no longer lists; this submission "
            f"runs on {settings.orca.default_version}."]
        assert shown.json()["warnings"] == method["warnings"]
        # Named, an unconfigured version is still refused.
        named = client.post("/api/submit", headers=key, json={"smiles": "CCC", "project": "p", "orca_version": "5.0"})
        assert named.status_code == 400


def _legacy_and_new(advanced):
    def seed(session):
        legacy = ComputationHeader(header_text="!wB97X-D3 def2-SVP def2/J RIJCOSX DEFGRID3 Opt TightSCF CPCM(MeCN) "
                                               "Freq\n", kind="optimization")
        new = ComputationHeader(header_text=WB97XD3_SVP_HEADER, kind="optimization")
        sp = ComputationHeader(header_text="!wB97X-D3 def2-TZVP def2/J RIJCOSX DEFGRID3 TightSCF CPCM(MeCN)\n",
                               kind="singlepoint")
        sp_new = ComputationHeader(header_text=DEFAULT_HEADER_SINGLEPOINT, kind="singlepoint")
        session.add_all([legacy, new, sp, sp_new])
        session.commit()
        for smiles, opt, single, meta in (("CCO", legacy, sp, {}), ("CC=O", new, sp_new, {"advanced": advanced})):
            mol = Molecule(smiles=smiles, project_name="nho/p")
            session.add(mol)
            session.commit()
            session.add(MoleculeState(molecule_id=mol.id, description="S0", multiplicity=1, charge=0,
                                      metadata_json=json.dumps(meta), optimization_header_id=opt.id,
                                      singlepoint_header_id=single.id))
    return seed


@pytest.mark.parametrize("adv, mixed", [(SETTINGS, []), (TIGHT_GAS, ["optimization"])])
def test_advanced_mixed_compares_values_and_skips_resource_only_stages(tmp_path, monkeypatch, adv, mixed):
    with _family(tmp_path, monkeypatch, _legacy_and_new(adv)) as (client, key, _):
        assert client.get("/api/projects/p/methods", headers=key).json()["pipeline"]["advanced_mixed"] == mixed
