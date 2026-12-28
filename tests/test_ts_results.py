"""Transition-state barriers, the per-reaction results payload, its workbook and the export."""

from __future__ import annotations

import json
import math
from io import BytesIO

import pytest
from openpyxl import load_workbook
from sqlmodel import select

from autodft.analysis import transition_states as tsr
from autodft.analysis.units import HARTREE_TO_KCAL
from autodft.db import get_session
from autodft.extraction import results
from autodft.extraction.extractor import PipelineExtractor, write_transition_states
from autodft.models import (
    ComputationHeader, ComputationJob, ComputationTask, Molecule, MoleculeGeometry, MoleculeState, ProjectJobKind,
    TaskStatus, TaskType,
)
from autodft.models.molecule import project_is_archived
from autodft.models.result import JobResult
from autodft.models.ts_reaction import TsReaction
from tests.test_export_tree import PROJECT, _root, _standard, db  # noqa: F401 - fixture
from tests.test_ts_engine import (  # noqa: F401 - fixture
    ORCA6, TS_XYZ, _fail_task, _finish, _judge, _moved, _tasks, _tick, _to_confsearch, _to_ts_opt, project,
)
from tests.test_ts_readers import URL, _api, _export_files, env  # noqa: F401 - fixture

E = tsr.Energies
C = tsr.STANDARD_STATE_KCAL
INTERP = (ORCA6 / "ts_neb" / "input.final.interp").read_text()


# -- barriers ------------------------------------------------------------------

def test_the_standard_state_term_is_rt_ln_24_46():
    assert round(-C, 2) == -1.89


def _kcal(eh):
    return eh / HARTREE_TO_KCAL


def test_two_to_one_solvated_corrects_the_forward_barrier_only():
    # TS 20 kcal/mol above A + B, 30 above P; G = E + 1 kcal/mol each.
    ts, a, b, p = (E(_kcal(20), _kcal(21)), E(0.0, _kcal(1)), E(0.0, _kcal(1)), E(_kcal(-10), _kcal(-9)))
    out = tsr.barriers(ts, [a, b], [p], solvated=True)
    fwd, rev, rxn = out["forward"], out["reverse"], out["reaction"]
    assert fwd["dE_kcal"] == pytest.approx(20) and fwd["dG_raw_kcal"] == pytest.approx(19)
    assert fwd["dG_kcal"] == pytest.approx(19 - C) and round(fwd["correction_kcal"], 2) == -1.89
    assert fwd["dG_eh"] == pytest.approx(_kcal(19 - C)) and fwd["dE_eh"] == pytest.approx(_kcal(20))
    assert rev["dG_kcal"] == pytest.approx(rev["dG_raw_kcal"]) == pytest.approx(30) and rev["correction_kcal"] == 0
    assert rev["dE_kcal"] == pytest.approx(30)
    assert rxn["dE_kcal"] == pytest.approx(-10) and rxn["dG_kcal"] == pytest.approx(-11 - C)
    assert out["solvated"] and out["standard_state_kcal"] == C


def test_gas_phase_gets_no_correction():
    out = tsr.barriers(E(_kcal(20), _kcal(21)), [E(0.0, 0.0), E(0.0, 0.0)], [E(0.0, 0.0)], solvated=False)
    assert out["forward"]["dG_kcal"] == out["forward"]["dG_raw_kcal"] == pytest.approx(21)
    assert out["forward"]["correction_kcal"] == 0 and out["standard_state_kcal"] == 0


def test_a_one_species_side_has_a_plain_zero_correction():
    out = tsr.barriers(E(1.0, 1.0), [E(0.0, 0.0)], [E(0.0, 0.0)], solvated=True)
    assert all(math.copysign(1, out[d]["correction_kcal"]) == 1 for d in ("forward", "reverse", "reaction"))


def test_two_to_two_and_one_to_two():
    # Each barrier of 2->2 starts from two separated species and ends at one TS; the reaction keeps the count.
    two = tsr.barriers(E(1.0, 1.0), [E(0.0, 0.0)] * 2, [E(0.0, 0.0)] * 2, solvated=True)
    assert two["forward"]["correction_kcal"] == two["reverse"]["correction_kcal"] == -C
    assert two["reaction"]["correction_kcal"] == 0
    split = tsr.barriers(E(1.0, 1.0), [E(0.0, 0.0)], [E(0.0, 0.0)] * 2, solvated=True)
    assert split["forward"]["correction_kcal"] == 0 and round(split["reverse"]["correction_kcal"], 2) == -1.89
    assert split["reaction"]["correction_kcal"] == pytest.approx(C)


def test_a_missing_energy_leaves_that_value_out():
    out = tsr.barriers(E(1.0, None), [E(0.5, 0.4)], [E(None, 0.1)], solvated=True)
    assert out["forward"]["dE_eh"] == 0.5 and out["forward"]["dG_kcal"] is None
    assert out["reverse"]["dE_eh"] is None and out["reaction"]["dE_eh"] is None
    assert out["reaction"]["dG_eh"] == pytest.approx(-0.3)


def test_solvation_is_read_from_the_rendered_opt_or_sp_header(session):
    gas = ComputationHeader(header_text="! B3LYP def2-SVP\n")
    cpcm = ComputationHeader(header_text="! B3LYP CPCM(water)\n")
    session.add_all([gas, cpcm])
    session.commit()
    state = MoleculeState(molecule_id=1, description="TS", optimization_header_id=gas.id,
                          singlepoint_header_id=gas.id, metadata_json="{}")
    assert not tsr.solvated(session, state)
    state.singlepoint_header_id = cpcm.id
    assert tsr.solvated(session, state)
    advanced = {stage: {"solvation": "SMD", "solvent": "water", "maxcore": 1000, "nprocs": 1}
                for stage in ("optimization", "singlepoint")}
    state = MoleculeState(molecule_id=1, description="TS", optimization_header_id=gas.id,
                          singlepoint_header_id=gas.id, metadata_json=json.dumps({"advanced": advanced}))
    assert tsr.solvated(session, state)


# -- finish: the reported TS ---------------------------------------------------

def _conf(n, g, verdict="ok", status="successful"):
    return {"conformer": n, "status": status, "g": g, "e_sp": g, "sp_task_id": 10 + n,
            "irc": {"task_id": 20 + n, "verdict": verdict} if verdict else None}


def _payload(conformers, n_reactants=1):
    species = {"e_sp": -1.0, "g": -1.0, "pinned": True}
    return {"conformers": conformers, "solvated": False, "tasks": [],
            "species": {"reactants": [species] * n_reactants, "products": [species]}}


def _row(flag=None, stage="done", status="successful", neb_level="gxtb"):
    return TsReaction(project_name=PROJECT, host_molecule_id=1, reactant_state_ids="[1]", product_state_ids="[2]",
                      orca_version="7.0", flag=flag, stage=stage, status=status, neb_level=neb_level)


def test_the_reported_ts_is_the_lowest_g_passing_conformer():
    out = tsr.finish(_payload([_conf(0, -0.9), _conf(1, -0.95), _conf(2, -2.0, status="failed")]), _row())
    assert out["reported_conformer"] == 1 and out["irc"] == {"task_id": 21, "verdict": "ok"}
    assert [c["reported"] for c in out["conformers"]] == [False, True, False]
    assert out["barriers"]["forward"]["dE_eh"] == pytest.approx(0.05) and out["no_barrier"] is None


def test_a_flag_gives_no_barrier_but_keeps_the_conformers():
    out = tsr.finish(_payload([_conf(0, -0.9, verdict="connects other species")]), _row("connects other species"))
    assert out["barriers"] is None and out["no_barrier"] == "connects other species"
    assert out["reported_conformer"] == 0 and len(out["conformers"]) == 1


def test_no_barrier_before_the_reported_ts_has_its_irc():
    out = tsr.finish(_payload([_conf(0, -0.9), _conf(1, -0.95, verdict=None)]), _row(stage="irc_lowest",
                                                                                      status="running"))
    assert out["reported_conformer"] == 1 and out["barriers"] is None
    assert out["no_barrier"] == "the IRC of the reported TS has not confirmed it yet"
    assert tsr.finish(_payload([]), _row())["no_barrier"] == "no TS conformer has a free energy yet"


def test_finish_is_idempotent_and_adds_the_warnings():
    payload = _payload([_conf(0, -0.9)])
    payload["tasks"] = [{"stage": "confsearch", "status": "failed"}]
    payload["species"]["products"] = [{"e_sp": -1.0, "g": -1.0, "pinned": False}]
    once = tsr.finish(payload, _row(neb_level="gfn2"))
    assert once["warnings"] == [tsr.WARN_GOAT, tsr.WARN_GFN2, tsr.WARN_SPECIES]
    assert tsr.finish(once, _row(neb_level="gfn2")) == once


# -- the payload of an engine-driven reaction ----------------------------------

def _payload_of(reaction):
    return json.loads(reaction.results_json)


def test_the_payload_follows_the_reaction_and_its_tasks(session, project, tmp_path):
    reaction = _to_ts_opt(session, project, tmp_path)
    first = _payload_of(reaction)
    assert (first["stage"], first["status"], first["kind"], first["reaction"]) == (
        "ts_opt", "running", "1to1", "C#N>>[C-]#[NH+]")
    [neb] = _tasks(session, reaction, "neb")
    # Collected before the tick created the OptTS; the next tick sees it.
    assert first["conformers"] == [] and first["neb"] is None
    _tick(session)
    assert _payload_of(reaction)["conformers"][0]["status"] == "created"
    assert [(s["smiles"], s["e_sp"], s["g"], s["pinned"]) for s in first["species"]["reactants"]] == [
        ("C#N", -1.0, -0.9, True)]

    [opt] = _tasks(session, reaction, "ts_opt")
    _judge(session, opt, "ts_opt", tmp_path)
    _tick(session)
    _tick(session)
    [conf0] = _payload_of(reaction)["conformers"]
    assert conf0["imaginary_cm"] < -100 and conf0["ts_character"] == pytest.approx(0.999, abs=1e-3)
    assert conf0["rmsd"] == 0.0 and [b["kind"] for b in conf0["active_bonds"]] == ["formed", "broken"]
    # The most negative mode, rounded, from the stored record: the page animates it after archive too.
    stored = results.for_task(session, opt)["imaginary_modes"][0]
    assert conf0["mode"] == [[round(x, 4) for x in row] for row in stored]
    assert len(conf0["mode"]) == len(conf0["xyz"].strip().splitlines()) - 2
    assert conf0["active_bonds"][0]["label"].startswith(("C", "N", "H"))
    assert conf0["irc"]["status"] == "created" and conf0["irc"]["verdict"] is None
    files = {t["task_id"]: t["files"] for t in _payload_of(reaction)["tasks"]}
    assert files[opt.id] == ["input.inp", "input.xyz", "output.out"] and files[neb.id] == ["input_NEB-CI_converged.xyz"]


def test_the_neb_profile_and_a_failed_goat(session, project, tmp_path):
    from tests.test_ts_engine import _to_neb

    reaction = _to_neb(session, project)
    [neb] = _tasks(session, reaction, "neb")
    _finish(session, neb, tmp_path, TS_XYZ, files={tsr.NEB_INTERP: INTERP})
    _tick(session)
    profile = _payload_of(reaction)["neb"]
    assert profile["task_id"] == neb.id and profile["level"] == "gxtb"
    assert profile["images"][0] == [0.0, 0.0] and profile["barrier_kcal"] == pytest.approx(0.11505024 * 627.509474,
                                                                                            abs=1e-2)
    assert len(profile["interp"]) > len(profile["images"])
    [opt] = _tasks(session, reaction, "ts_opt")
    _judge(session, opt, "ts_opt", tmp_path)
    _tick(session)
    [irc] = _tasks(session, reaction, "irc")
    _judge(session, irc, "ts_irc", tmp_path)
    _tick(session)
    [goat] = _tasks(session, reaction, "confsearch")
    _fail_task(session, goat, tmp_path, "['Conformer Ensemble']")
    _tick(session)
    assert _payload_of(reaction)["warnings"] == [tsr.WARN_GOAT]


def test_a_deduplicated_conformer_is_listed_as_such(session, project, tmp_path):
    reaction = _to_confsearch(session, project, tmp_path)
    [goat] = _tasks(session, reaction, "confsearch")
    _finish(session, goat, tmp_path, conformers=[(_moved(TS_XYZ, [1], [0, 1.0, 0]), 1.0)])
    _tick(session)
    [conf] = _tasks(session, reaction, "conf_opt")
    [opt] = _tasks(session, reaction, "ts_opt")
    ts0 = session.get(MoleculeGeometry, opt.output_geometry_id)
    _finish(session, conf, tmp_path, _moved(ts0.xyz_data, [0], [0.02, 0, 0]), energy=ts0.energy + 1e-5)
    _tick(session)
    _tick(session)
    c0, c1 = _payload_of(reaction)["conformers"]
    assert (c0["duplicate"], c1["duplicate"]) == (False, True)
    assert 0 < c1["rmsd"] < 0.1


def test_a_failing_collect_never_keeps_a_reaction_from_done(session, project, tmp_path, monkeypatch):
    def broken(*args):
        raise RuntimeError("results bug")

    monkeypatch.setattr(tsr, "collect", broken)
    reaction = _to_confsearch(session, project, tmp_path)
    [goat] = _tasks(session, reaction, "confsearch")
    _fail_task(session, goat, tmp_path, "['Conformer Ensemble']")
    _tick(session)
    [sp] = _tasks(session, reaction, "singlepoint")
    _finish(session, sp, tmp_path, record={"energy": -0.9})
    _tick(session)
    assert (reaction.stage, reaction.status, reaction.results_json) == ("done", "successful", None)


def test_a_flagged_reaction_has_no_barrier_but_its_conformers(session, project, tmp_path):
    reaction = _to_ts_opt(session, project, tmp_path)
    [opt] = _tasks(session, reaction, "ts_opt")
    _judge(session, opt, "ts_opt", tmp_path)
    _tick(session)
    [irc] = _tasks(session, reaction, "irc")
    end = (ORCA6 / "ts_irc" / "input_IRC_B.xyz").read_text()
    _finish(session, irc, tmp_path, record={"irc_end_xyz": [end, end]})
    _tick(session)
    [goat] = _tasks(session, reaction, "confsearch")
    _fail_task(session, goat, tmp_path, "['Conformer Ensemble']")
    _tick(session)
    [sp] = _tasks(session, reaction, "singlepoint")
    _finish(session, sp, tmp_path, record={"energy": -93.5})
    _tick(session)
    out = _payload_of(reaction)
    assert (out["status"], out["flag"], out["barriers"]) == ("successful", "connects other species", None)
    assert out["reported_conformer"] == 0 and out["conformers"][0]["irc"]["verdict"] == "connects other species"


def test_the_barriers_come_from_the_species_and_the_reported_ts(session, project, tmp_path):
    reaction = _to_confsearch(session, project, tmp_path)
    [goat] = _tasks(session, reaction, "confsearch")
    _fail_task(session, goat, tmp_path, "['Conformer Ensemble']")
    _tick(session)
    [sp] = _tasks(session, reaction, "singlepoint")
    _finish(session, sp, tmp_path, record={"energy": -0.9})
    _tick(session)
    out = _payload_of(reaction)
    [opt] = _tasks(session, reaction, "ts_opt")
    g = -0.9 + results.for_task(session, opt)["free_energy_correction"]
    # Both species: E = -1.0, G = -0.9 (the project fixture); gas phase.
    assert out["barriers"]["forward"]["dE_eh"] == pytest.approx(0.1)
    assert out["barriers"]["forward"]["dG_eh"] == pytest.approx(g + 0.9)
    assert out["barriers"]["reverse"]["dG_raw_eh"] == pytest.approx(g + 0.9) and not out["solvated"]


# -- workbook ------------------------------------------------------------------

def test_the_workbook_has_a_row_per_reaction_and_a_conformer_sheet():
    payload = tsr.finish(_payload([_conf(0, -0.9), _conf(1, -0.95)]), _row())
    for c in payload["conformers"]:
        c.update(ts_opt_task_id=1, duplicate=False, imaginary_cm=-500.0, ts_character=0.9, rmsd=0.0,
                 active_bonds=[{"label": "C1-H2", "kind": "formed", "length": 1.3}])
    payload["species"] = {"reactants": [{"smiles": "C", "description": "S0", "state_id": 1, "multiplicity": 1,
                                         "charge": 0, "conformer": 1, "opt_task_id": 2, "e_sp": -1.0, "g": -1.0}],
                          "products": []}
    payload.update(reaction_id=7, reaction="C>>C", kind="1to1", orca_version="7.0", charge=0, multiplicity=1,
                   neb={"barrier_kcal": 12.0})
    book = load_workbook(BytesIO(tsr.build_xlsx([payload, {**payload, "reaction_id": 8}])))
    assert book.sheetnames == ["Reactions", "Species", "TS conformers"]
    rows = [list(r) for r in book["Reactions"].iter_rows(values_only=True)]
    header = rows[0]
    assert [r[0] for r in rows[1:]] == [7, 8]
    assert rows[1][header.index("reported_conformer")] == 1
    assert rows[1][header.index("dE_fwd_kcal")] == pytest.approx(0.05 * HARTREE_TO_KCAL)
    assert rows[1][header.index("neb_barrier_kcal")] == 12.0
    conformers = [list(r) for r in book["TS conformers"].iter_rows(values_only=True)]
    assert len(conformers) == 5 and conformers[1][11] == "C1-H2 formed 1.300"


# -- export --------------------------------------------------------------------

def _reaction(settings) -> TsReaction:
    """A finished reaction of PROJECT on _standard's species, with an NEB and an OptTS job on disk."""
    _standard(settings, ox=True)
    with get_session() as session:
        s0, ox = session.exec(select(MoleculeState).order_by(MoleculeState.id)).all()[:2]
        host = Molecule(smiles="c1ccccc1>>c1ccccc1", project_name=PROJECT, kind="ts")
        session.add(host)
        session.commit()
        reaction = TsReaction(project_name=PROJECT, host_molecule_id=host.id, reactant_state_ids=json.dumps([s0.id]),
                              product_state_ids=json.dumps([ox.id]), orca_version="7.0", stage="done",
                              status="successful", results_json="{}")
        session.add(reaction)
        session.commit()
        state = MoleculeState(molecule_id=host.id, description="TS", multiplicity=1, charge=0,
                              metadata_json=json.dumps({"ts_reaction_id": reaction.id}))
        session.add(state)
        session.commit()
        files = {"neb": ("input.inp", "output.out", "input.xyz", "input_MEP_trj.xyz", "input.final.interp",
                         "input.hess", "ts.json", "input.gbw"),
                 "ts_opt": ("input.inp", "output.out", "input.xyz", "input.hess")}
        for stage, task_type in (("neb", TaskType.ts_neb), ("ts_opt", TaskType.ts_opt)):
            task = ComputationTask(task_type=task_type, status=TaskStatus.successful, state_id=state.id,
                                   header_id=1, has_followups=False,
                                   inputs_json=json.dumps({"stage": stage, "role": stage, "conformer": 0}))
            session.add(task)
            session.commit()
            path = settings.comp_data_path / f"mol_{host.id}" / stage / "job_1"
            path.mkdir(parents=True)
            for name in files[stage]:
                (path / name).write_text(INTERP if name.endswith(".interp") else f"{stage} {name}")
            job = ComputationJob(task_id=task.id, attempt=1, job_path=str(path), success=True,
                                 slurm_status="COMPLETED")
            session.add(job)
            session.commit()
            if stage == "ts_opt":
                session.add(JobResult(job_id=job.id, task_id=task.id, job_path=job.job_path,
                                      finished_at=job.time_end, parser_version=results.PARSER_VERSION,
                                      data_json=json.dumps({"energy": -2.0, "free_energy_correction": 0.1,
                                                            "imaginary": [-900.0], "ts_character": 0.8})))
                session.commit()
        session.refresh(reaction)
        return reaction


def test_export_without_reactions_writes_no_ts_files(db):
    _standard(db)
    files = _export_files({"settings": db})
    assert not [name for name in files if "transition_states" in name]
    assert write_transition_states(PROJECT, _root(db), "p") == ([], [])


def test_export_with_reactions_writes_the_workbook_json_and_job_files(db):
    reaction = _reaction(db)
    files = _export_files({"settings": db})
    base = f"transition_states/{reaction.id}"
    ts_files = sorted(name for name in files if name.startswith("transition_states/"))
    neb, opt = sorted({name.split("/")[2] for name in ts_files})
    assert neb.startswith("neb_") and opt.startswith("ts_opt_")
    assert ts_files == sorted([*(f"{base}/{neb}/{f}" for f in ("input.final.interp", "input.inp", "input.xyz",
                                                                "input_MEP_trj.xyz", "output.out")),
                               *(f"{base}/{opt}/{f}" for f in ("input.inp", "input.xyz", "output.out"))])
    data = json.loads(files["p_transition_states.json"])
    [payload] = data["reactions"]
    assert data["project"] == PROJECT and payload["reaction_id"] == reaction.id
    assert payload["neb"]["barrier_kcal"] > 0 and payload["conformers"][0]["imaginary_cm"] == -900.0
    assert files["p_transition_states.xlsx"]["Reactions"][1][0] == reaction.id
    assert all(name in files for name in ("p.csv", "p_all_conformers.csv", "p_state_analysis.xlsx"))


def test_a_re_export_clears_the_ts_files_of_a_deleted_reaction(db):
    reaction = _reaction(db)
    PipelineExtractor(PROJECT).export_tree(db.export_data_path)
    with get_session() as session:
        session.delete(session.get(TsReaction, reaction.id))
        session.commit()
    PipelineExtractor(PROJECT).export_tree(db.export_data_path)
    names = {p.name for p in _root(db).iterdir()}
    assert "p_transition_states.xlsx" not in names and "p_transition_states.json" not in names


def test_archiving_a_project_with_reactions_archives_its_hosts(db, monkeypatch):
    from autodft.api import project_jobs

    reaction = _reaction(db)
    monkeypatch.setattr(project_jobs, "_wait_for_quiescence", lambda name: None)
    summary = project_jobs._execute(ProjectJobKind.archive, PROJECT, {}, db)
    with get_session() as session:
        assert project_is_archived(session, PROJECT) is True
        host = session.get(Molecule, reaction.host_molecule_id)
        frozen = json.loads(session.get(TsReaction, reaction.id).results_json)
    assert host.archived and not (db.comp_data_path / f"mol_{host.id}").exists()
    assert summary["archived"] == 1
    assert frozen["neb"]["barrier_kcal"] > 0
    assert (_root(db) / "transition_states" / str(reaction.id)).is_dir()


def test_a_resumed_archive_keeps_an_archived_hosts_folder_and_row(db):
    reaction = _reaction(db)
    PipelineExtractor(PROJECT).export_tree(db.export_data_path)
    with get_session() as session:
        host = session.get(Molecule, reaction.host_molecule_id)
        host.archived = True
        row = session.get(TsReaction, reaction.id)
        row.results_json = json.dumps({**tsr.reaction_payload(session, row), "reaction": "cached"})
        session.add_all([host, row])
        session.commit()
    folder = _root(db) / "transition_states" / str(reaction.id)
    before = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*"))
    PipelineExtractor(PROJECT).archive_project(db.export_data_path, db.comp_data_path)
    assert sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")) == before
    data = json.loads((_root(db) / "p_transition_states.json").read_text())
    assert data["reactions"][0]["reaction"] == "cached"


def test_an_archive_killed_after_the_hosts_resumes_to_archived(db, monkeypatch):
    reaction = _reaction(db)
    real, calls = PipelineExtractor._mark_archived, []

    def dies_second(ids):
        calls.append(ids)
        if len(calls) == 2:
            raise KeyboardInterrupt
        real(ids)

    monkeypatch.setattr(PipelineExtractor, "_mark_archived", staticmethod(dies_second))
    with pytest.raises(KeyboardInterrupt):
        PipelineExtractor(PROJECT).archive_project(db.export_data_path, db.comp_data_path)
    with get_session() as session:
        flags = {m.id: m.archived for m in session.exec(select(Molecule)).all()}
    assert calls[0] == [reaction.host_molecule_id] and flags.pop(reaction.host_molecule_id)
    assert not any(flags.values())
    monkeypatch.setattr(PipelineExtractor, "_mark_archived", staticmethod(real))
    PipelineExtractor(PROJECT).archive_project(db.export_data_path, db.comp_data_path)
    with get_session() as session:
        assert project_is_archived(session, PROJECT) is True
    assert (_root(db) / "transition_states" / str(reaction.id)).is_dir()


def test_raw_data_gone_keeps_the_cached_payload_and_folder(db):
    import shutil

    reaction = _reaction(db)
    PipelineExtractor(PROJECT).export_tree(db.export_data_path)
    with get_session() as session:
        row = session.get(TsReaction, reaction.id)
        row.results_json = json.dumps({**tsr.reaction_payload(session, row), "reaction": "cached"})
        session.add(row)
        session.commit()
        host_id = row.host_molecule_id
    folder = _root(db) / "transition_states" / str(reaction.id)
    before = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*"))
    shutil.rmtree(db.comp_data_path / f"mol_{host_id}")
    PipelineExtractor(PROJECT).archive_project(db.export_data_path, db.comp_data_path)
    assert sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")) == before
    assert json.loads((_root(db) / "p_transition_states.json").read_text())["reactions"][0]["reaction"] == "cached"
    with get_session() as session:
        assert json.loads(session.get(TsReaction, reaction.id).results_json)["reaction"] == "cached"
        assert session.get(Molecule, host_id).archived


def test_the_api_reads_archived_as_project_is_archived(env):
    reaction = _reaction(env["settings"])

    def archived():
        listed = {p["name"]: p for p in _api(env, "/api/projects")}[PROJECT]["archived"]
        with get_session() as session:
            return listed, _api(env, f"/api/projects/{URL}")["archived"], project_is_archived(session, PROJECT)

    with get_session() as session:
        for m in session.exec(select(Molecule).where(Molecule.kind.is_(None))).all():
            m.archived = True
            session.add(m)
        session.commit()
    assert archived() == (False, False, False)
    with get_session() as session:
        host = session.get(Molecule, reaction.host_molecule_id)
        host.archived = True
        session.add(host)
        session.commit()
    assert archived() == (True, True, True)
