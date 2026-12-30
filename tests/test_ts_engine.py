"""The transition-state stage machine: reaction creation, step 4d ticks with fake and fixture jobs."""

from __future__ import annotations

import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import event
from sqlmodel import col, select

from autodft.config import Settings
from autodft.engine import transition_states as ts
from autodft.engine.state_machine import _process_finished_job, update_task_statuses
from autodft.extraction import extractor, results
from autodft.extraction.extractor import ConformerResult
from autodft.models import (
    ComputationHeader, ComputationJob, ComputationTask, Molecule, MoleculeGeometry, MoleculeState,
    TaskStatus, TaskType,
)
from autodft.models.enums import ProjectJobKind
from autodft.models.project_job import ProjectJob
from autodft.models.ts_reaction import STAGES, TsReaction  # noqa: F401
from autodft.qm.orca import ts_parser
from autodft.qm.orca.parser import GXTB_FALLBACK, OrcaParser, format_checks
from autodft.ts import endpoints

FIXTURES = Path(__file__).parent / "fixtures"
SPECIES = FIXTURES / "ts"
ORCA6 = FIXTURES / "orca6"
TS_XYZ = (ORCA6 / "ts_opt" / "input.xyz").read_text()
PROJECT = "nho/p"


def _xyz(name: str) -> str:
    return (SPECIES / f"{name}.xyz").read_text()


def _moved(xyz: str, atoms, shift) -> str:
    """*xyz* with *atoms* shifted by *shift* (Å)."""
    lines = xyz.splitlines()
    n = int(lines[0])
    rows = []
    for k, row in enumerate(lines[2:2 + n]):
        sym, *x = row.split()
        x = np.array([float(v) for v in x[:3]]) + (np.asarray(shift) if k in atoms else 0.0)
        rows.append(f"{sym} {x[0]:.6f} {x[1]:.6f} {x[2]:.6f}")
    return f"{n}\n{lines[1]}\n" + "\n".join(rows) + "\n"


@pytest.fixture()
def project(session, monkeypatch):
    """make(name, ...) -> a finished species state of PROJECT whose geometry is fixtures/ts/<name>.xyz."""
    headers = [ComputationHeader(header_text=t) for t in ("!GOAT XTB\n", "!B3LYP Opt Freq\n", "!B3LYP\n", "!PBE\n")]
    session.add_all(headers)
    session.commit()
    energies = {}

    def make(name, smiles=None, m=1, q=0, meta=None, family=(0, 1, 2), xyz=None, sp=TaskStatus.successful):
        mol = Molecule(smiles=smiles or name, project_name=PROJECT)
        session.add(mol)
        session.commit()
        ids = dict(zip(("confsearch_header_id", "optimization_header_id", "singlepoint_header_id"),
                       (headers[k].id for k in family)))
        state = MoleculeState(molecule_id=mol.id, description="S0", multiplicity=m, charge=q,
                              metadata_json=json.dumps(meta if meta is not None else {"orca_version": "7.0"}),
                              **ids)
        session.add(state)
        session.commit()
        opt = ComputationTask(task_type=TaskType.optimization, status=TaskStatus.successful, state_id=state.id,
                              header_id=state.optimization_header_id, has_followups=False)
        session.add(opt)
        session.commit()
        geom = MoleculeGeometry(state_id=state.id, xyz_data=xyz or _xyz(name), origin_task_id=opt.id)
        session.add(geom)
        session.commit()
        opt.output_geometry_id = geom.id
        session.add(opt)
        session.add(ComputationTask(task_type=TaskType.singlepoint, status=sp, state_id=state.id,
                                    header_id=state.singlepoint_header_id, depends_on_task_id=opt.id,
                                    has_followups=False))
        session.commit()
        energies[state.id] = opt.id
        return state

    def conformers(session_, mol, state):
        return [ConformerResult(molecule_id=mol.id, smiles=mol.smiles, state=state.description, conformer_index=1,
                                opt_task_id=energies[state.id], e_singlepoint=-1.0, e_combined=-0.9)]

    monkeypatch.setattr(extractor, "extract_state_results", conformers)
    make.headers = headers
    return make


def _create(session, reactants, products, **kwargs) -> TsReaction:
    reaction = ts.create_reaction(session, Settings(), PROJECT, [s.id for s in reactants],
                                  [s.id for s in products], **kwargs)
    session.commit()
    return reaction


def _tick(session):
    ts.advance_transition_states(session, Settings())
    session.commit()


def _host(session, reaction) -> MoleculeState:
    return session.exec(select(MoleculeState).where(MoleculeState.molecule_id == reaction.host_molecule_id)).one()


def _tasks(session, reaction, stage=None) -> list:
    tasks = session.exec(select(ComputationTask).where(ComputationTask.state_id == _host(session, reaction).id)
                         .order_by(col(ComputationTask.id))).all()
    return [t for t in tasks if stage is None or json.loads(t.inputs_json)["stage"] == stage]


def _inputs(task) -> dict:
    return json.loads(task.inputs_json)


def _geom(session, geometry_id) -> MoleculeGeometry:
    return session.get(MoleculeGeometry, geometry_id)


def _job(session, task, tmp_path, success=True, reason=None, files=None) -> ComputationJob:
    path = tmp_path / f"job_{task.id}_{len(task.jobs) + 1}"
    path.mkdir(parents=True)
    for name, text in (files or {}).items():
        (path / name).write_text(text)
    job = ComputationJob(task_id=task.id, attempt=len(task.jobs) + 1, job_path=str(path), success=success,
                         fail_reason=reason, slurm_status="COMPLETED", time_end=datetime.now(timezone.utc))
    session.add(job)
    session.flush()
    return job


def _finish(session, task, tmp_path, xyz=None, energy=-1.0, record=None, conformers=None, files=None):
    """A successful fake job: store_outputs as the judge calls it, plus an optional stored record."""
    job = _job(session, task, tmp_path, files=files)
    name = ts.OUTPUT_FILES.get(task.task_type)
    verdict = SimpleNamespace(
        result=SimpleNamespace(energy=energy, conformers=[c for c, _ in conformers or []],
                               conformer_energies=[e for _, e in conformers or []], conformer_degeneracies=None),
        ts_files={name: xyz} if name else {})
    ts.store_outputs(session, task, verdict)
    if record is not None:
        results.save(session, task, job, record)
    task.status = TaskStatus.successful
    session.add(task)
    session.commit()


def _fail_task(session, task, tmp_path, reason="['TS Mode']"):
    _job(session, task, tmp_path, success=False, reason=reason)
    task.status = TaskStatus.failed
    session.add(task)
    session.commit()


def _judge(session, task, fixture, tmp_path):
    """Judge a fixture job of *task* as step 2 and 3 do."""
    path = tmp_path / f"judged_{task.id}"
    shutil.copytree(ORCA6 / fixture, path)
    task.status = TaskStatus.pending
    job = ComputationJob(task_id=task.id, attempt=1, job_path=str(path), slurm_status="COMPLETED")
    session.add_all([task, job])
    session.commit()
    _process_finished_job(session, job.id, OrcaParser(), 3)
    update_task_statuses(session)
    session.commit()
    assert task.status == TaskStatus.successful, session.get(ComputationJob, job.id).fail_reason


def _counts(session, reaction) -> int:
    return len(_tasks(session, reaction))


def _ticks_idle(session, reaction):
    """A second tick creates nothing and moves nothing."""
    before = (_counts(session, reaction), reaction.stage, reaction.status)
    _tick(session)
    assert (_counts(session, reaction), reaction.stage, reaction.status) == before


# -- creation ------------------------------------------------------------------

def test_create_builds_the_host_molecule_state_and_reaction(session, project):
    meta = {"orca_version": "7.0", "advanced": {"optimization": {}}, "imag_freq_tolerance": -30.0, "uvvis": True}
    hcn, hnc = project("hcn", "C#N", meta=meta), project("hnc", "[C-]#[NH+]", meta=meta)
    reaction = _create(session, [hcn], [hnc])
    host = session.get(Molecule, reaction.host_molecule_id)
    assert (host.kind, host.smiles, host.project_name) == ("ts", "C#N>>[C-]#[NH+]", PROJECT)
    state = _host(session, reaction)
    assert (state.description, state.charge, state.multiplicity) == ("TS", 0, 1)
    assert (state.confsearch_header_id, state.optimization_header_id, state.singlepoint_header_id) == (
        hcn.confsearch_header_id, hcn.optimization_header_id, hcn.singlepoint_header_id)
    assert json.loads(state.metadata_json) == {"advanced": {"optimization": {}}, "imag_freq_tolerance": -30.0,
                                               "orca_version": "7.0", "ts_reaction_id": reaction.id}
    assert (reaction.stage, reaction.status, reaction.orca_version, reaction.neb_level) == (
        "mapping", "created", "7.0", "gxtb")
    assert json.loads(reaction.reactant_state_ids) == [hcn.id]
    assert json.loads(reaction.spin_sets_json) == {"reactants": [1], "products": [1], "allowed": [1]}
    assert _tasks(session, reaction) == []


def test_create_takes_a_multiplicity_in_the_allowed_set(session, project):
    a, b = project("ch3", "[CH3]", m=2, xyz="4\n\nC 0 0 0\nH 1.08 0 0\nH -0.54 0.94 0\nH -0.54 -0.94 0\n"), \
        project("h", "[H]", m=2, xyz="1\n\nH 5 0 0\n")
    c = project("ch4", "C", xyz="5\n\nC 0 0 0\nH 0.63 0.63 0.63\nH -0.63 -0.63 0.63\nH -0.63 0.63 -0.63\n"
                                "H 0.63 -0.63 -0.63\n")
    with pytest.raises(ts.ReactionRefused, match=r"multiplicity 3 is not one of the allowed \[1\]"):
        _create(session, [a, b], [c], multiplicity=3)


def test_elements_outside_gxtb_start_at_gfn2(session, project, monkeypatch):
    monkeypatch.setattr("autodft.ts.species.gxtb_covers", lambda elements: False)
    reaction = _create(session, [project("hcn")], [project("hnc")])
    assert reaction.neb_level == "gfn2"


@pytest.mark.parametrize("case, message, status", [
    ("family", "do not share one method family", 400),
    ("version", r"different ORCA versions \(6.1 and 7.0\)", 400),
    ("spin", "spin-forbidden", 400),
    ("atoms", "do not contain the same atoms", 400),
    ("charge", "same total charge", 400),
    ("unfinished", "Its work is not finished", 400),
    ("metal", "with a metal are not supported", 400),
    ("multiplicity", r"multiplicity 2 is not one of the allowed \[1\]", 400),
    ("same", "the products are the reactants", 400),
    ("stoichiometry", "each side takes 1 or 2 species", 400),
    ("archived", "is archived", 409),
])
def test_create_refusals(session, project, case, message, status):
    hcn = project("hcn")
    other = {
        "family": lambda: project("hnc", family=(0, 1, 3)),
        "version": lambda: project("hnc", meta={"orca_version": "6.1"}),
        "spin": lambda: project("hnc", m=3),
        "atoms": lambda: project("acetaldehyde"),
        "charge": lambda: project("hnc", q=-1),
        "unfinished": lambda: project("hnc", sp=TaskStatus.pending),
    }.get(case, lambda: project("hnc"))()
    kwargs, reactants, products = {}, [hcn], [other]
    if case == "metal":
        reactants = [project("feh", xyz="2\n\nFe 0 0 0\nH 1.6 0 0\n")]
        products = [project("hfe", xyz="2\n\nH 0 0 0\nFe 1.6 0 0\n")]
    elif case == "multiplicity":
        kwargs = {"multiplicity": 2}
    elif case == "same":
        products = [hcn]
    elif case == "stoichiometry":
        reactants = [hcn, hcn, hcn]
    elif case == "archived":
        mol = session.get(Molecule, hcn.molecule_id)
        mol.archived = True
        session.add(mol)
        session.commit()
    with pytest.raises(ts.ReactionRefused, match=message) as info:
        _create(session, reactants, products, **kwargs)
    assert info.value.status == status
    assert session.exec(select(TsReaction)).all() == []
    assert session.exec(select(Molecule).where(Molecule.kind == "ts")).all() == []


def test_an_unfinished_species_says_to_wait(session, project):
    hcn, hnc = project("hcn"), project("hnc", sp=TaskStatus.pending)
    with pytest.raises(ts.ReactionRefused, match="Wait until its molecule's status shows it finished") as info:
        _create(session, [hcn], [hnc])
    assert info.value.detail.endswith("See docs/guide/transition-states.md#species-and-what-may-be-combined.")


def test_create_refuses_a_state_of_another_project_or_a_host(session, project):
    hcn, hnc = project("hcn"), project("hnc")
    reaction = _create(session, [hcn], [hnc])
    with pytest.raises(ts.ReactionRefused, match="not a species of project"):
        _create(session, [hcn], [_host(session, reaction)])
    stranger = Molecule(smiles="N#C", project_name="nho/q")
    session.add(stranger)
    session.commit()
    state = MoleculeState(molecule_id=stranger.id, description="S0", multiplicity=1, charge=0)
    session.add(state)
    session.commit()
    with pytest.raises(ts.ReactionRefused, match="not a species of project"):
        _create(session, [hcn], [state])


# -- 1->1: HCN -> HNC, fixture OptTS and IRC ------------------------------------

def _to_neb(session, project, **kwargs):
    reaction = _create(session, [project("hcn", "C#N")], [project("hnc", "[C-]#[NH+]")], **kwargs)
    _tick(session)
    return reaction


def _to_ts_opt(session, project, tmp_path):
    reaction = _to_neb(session, project)
    [neb] = _tasks(session, reaction, "neb")
    _finish(session, neb, tmp_path, TS_XYZ, files={ts.NEB_CI_XYZ: _moved(TS_XYZ, [2], [0.05, 0, 0])})
    _tick(session)
    return reaction


def _to_confsearch(session, project, tmp_path):
    reaction = _to_ts_opt(session, project, tmp_path)
    [opt] = _tasks(session, reaction, "ts_opt")
    _judge(session, opt, "ts_opt", tmp_path)
    _tick(session)
    [irc] = _tasks(session, reaction, "irc")
    _judge(session, irc, "ts_irc", tmp_path)
    _tick(session)
    return reaction


def test_one_to_one_skips_endpoint_jobs_and_stores_both_ends(session, project):
    reaction = _to_neb(session, project)
    assert (reaction.stage, reaction.status) == ("neb", "running")
    assert _tasks(session, reaction, "endpoints") == []
    [neb] = _tasks(session, reaction)
    assert (neb.task_type, neb.has_followups, neb.status) == (TaskType.ts_neb, False, TaskStatus.created)
    reactant, product = _geom(session, neb.input_geometry_id), _geom(session, _inputs(neb)["product_geometry_id"])
    assert (reactant.label, product.label) == ("ts_reactant", "ts_product")
    assert reactant.origin_task_id is None and product.origin_task_id is None
    assert _inputs(neb) == {"stage": "neb", "role": "neb", "product_geometry_id": product.id, "level": "gxtb"}
    assert neb.header_id == _host(session, reaction).optimization_header_id
    mapped = json.loads(reaction.mapping_json)
    assert (mapped["kind"], mapped["mapping"], mapped["formed"], mapped["broken"]) == ("1to1", [2, 1, 0], [[1, 2]],
                                                                                        [[0, 2]])
    assert json.loads(reaction.active_bonds_json) == {"formed": [[1, 2]], "broken": [[0, 2]],
                                                      "union": [[0, 1], [0, 2], [1, 2]], "mode": [1, 2]}
    _ticks_idle(session, reaction)


def test_a_one_to_one_reaction_walks_to_done(session, project, tmp_path):
    reaction = _to_ts_opt(session, project, tmp_path)
    [neb] = _tasks(session, reaction, "neb")
    [opt] = _tasks(session, reaction, "ts_opt")
    assert reaction.stage == "ts_opt"
    assert _inputs(opt) == {"stage": "ts_opt", "role": "ts", "conformer": 0, "from_task": neb.id}
    assert opt.input_geometry_id == neb.output_geometry_id
    _ticks_idle(session, reaction)

    _judge(session, opt, "ts_opt", tmp_path)
    _tick(session)
    [irc] = _tasks(session, reaction, "irc")
    assert reaction.stage == "irc" and irc.task_type == TaskType.ts_irc
    # The confirmed OptTS gets its singlepoint at once, beside the IRC.
    assert [(_inputs(t)["conformer"], t.depends_on_task_id) for t in _tasks(session, reaction, "singlepoint")] == [
        (0, opt.id)]
    assert _inputs(irc) == {"stage": "irc", "role": "irc", "conformer": 0, "from_task": opt.id}
    assert irc.input_geometry_id == opt.output_geometry_id
    _ticks_idle(session, reaction)

    _judge(session, irc, "ts_irc", tmp_path)
    _tick(session)
    assert reaction.flag is None and reaction.stage == "confsearch"
    [goat] = _tasks(session, reaction, "confsearch")
    assert goat.header_id == _host(session, reaction).confsearch_header_id
    assert goat.input_geometry_id == opt.output_geometry_id
    _ticks_idle(session, reaction)

    other = _moved(TS_XYZ, [1], [0, 1.0, 0])
    _finish(session, goat, tmp_path, conformers=[(TS_XYZ, 0.0), (other, 1.0)])
    _tick(session)
    [conf] = _tasks(session, reaction, "conf_opt")
    assert (reaction.stage, conf.task_type, _inputs(conf)["conformer"]) == ("conf_opt", TaskType.ts_opt, 1)
    assert _geom(session, conf.input_geometry_id).xyz_data == other
    _ticks_idle(session, reaction)

    _finish(session, conf, tmp_path, other, energy=-93.2, record={"energy": -93.2, "free_energy_correction": 0.01})
    _tick(session)
    sps = _tasks(session, reaction, "singlepoint")
    assert reaction.stage == "singlepoint"
    assert [(_inputs(t)["conformer"], t.depends_on_task_id, t.task_type) for t in sps] == [
        (0, opt.id, TaskType.ts_singlepoint), (1, conf.id, TaskType.ts_singlepoint)]
    assert sps[0].header_id == _host(session, reaction).singlepoint_header_id
    _ticks_idle(session, reaction)

    _finish(session, sps[0], tmp_path, record={"energy": -93.5})
    _finish(session, sps[1], tmp_path, record={"energy": -93.4})
    _tick(session)
    # Conformer 0 is the lowest: no second IRC.
    assert (reaction.stage, reaction.status) == ("done", "successful")
    payload = json.loads(reaction.results_json)
    assert (payload["stage"], payload["status"], payload["reported_conformer"]) == ("done", "successful", 0)
    assert payload["irc"]["verdict"] == "ok" and payload["barriers"] is not None
    assert [t["task_id"] for t in payload["tasks"]] == [t.id for t in _tasks(session, reaction)]
    assert _tasks(session, reaction, "irc_lowest") == []
    _ticks_idle(session, reaction)


def test_a_lower_conformer_gets_its_own_irc_and_its_verdict(session, project, tmp_path):
    reaction = _to_confsearch(session, project, tmp_path)
    [goat] = _tasks(session, reaction, "confsearch")
    other = _moved(TS_XYZ, [1], [0, 1.0, 0])
    _finish(session, goat, tmp_path, conformers=[(other, 0.5)])
    _tick(session)
    [conf] = _tasks(session, reaction, "conf_opt")
    _finish(session, conf, tmp_path, other, energy=-93.0, record={"energy": -93.0, "free_energy_correction": 0.0})
    _tick(session)
    sp0, sp1 = _tasks(session, reaction, "singlepoint")
    _finish(session, sp0, tmp_path, record={"energy": -93.0})
    _finish(session, sp1, tmp_path, record={"energy": -94.0})
    _tick(session)
    [irc2] = _tasks(session, reaction, "irc_lowest")
    assert reaction.stage == "irc_lowest"
    assert _inputs(irc2) == {"stage": "irc_lowest", "role": "irc", "conformer": 1, "from_task": conf.id}
    assert irc2.input_geometry_id == conf.output_geometry_id
    _ticks_idle(session, reaction)
    _fail_task(session, irc2, tmp_path, "['IRC Endpoints']")
    _tick(session)
    assert (reaction.stage, reaction.status, reaction.flag) == ("done", "successful", "IRC failed")


def test_an_irc_to_other_species_is_flagged_and_the_reaction_goes_on(session, project, tmp_path):
    reaction = _to_ts_opt(session, project, tmp_path)
    [opt] = _tasks(session, reaction, "ts_opt")
    _judge(session, opt, "ts_opt", tmp_path)
    _tick(session)
    [irc] = _tasks(session, reaction, "irc")
    end = (ORCA6 / "ts_irc" / "input_IRC_B.xyz").read_text()
    _finish(session, irc, tmp_path, record={"irc_end_xyz": [end, end]})
    _tick(session)
    assert (reaction.flag, reaction.stage, reaction.status) == ("connects other species", "confsearch", "running")


def test_a_failed_irc_is_flagged_and_the_reaction_goes_on(session, project, tmp_path):
    reaction = _to_ts_opt(session, project, tmp_path)
    [opt] = _tasks(session, reaction, "ts_opt")
    _judge(session, opt, "ts_opt", tmp_path)
    _tick(session)
    [irc] = _tasks(session, reaction, "irc")
    _fail_task(session, irc, tmp_path, "['IRC Endpoints']")
    _tick(session)
    assert (reaction.flag, reaction.stage) == ("IRC failed", "confsearch")


def test_a_failed_goat_leaves_conformer_zero_alone(session, project, tmp_path):
    reaction = _to_confsearch(session, project, tmp_path)
    [goat] = _tasks(session, reaction, "confsearch")
    _fail_task(session, goat, tmp_path, "['Conformer Ensemble']")
    _tick(session)
    assert _tasks(session, reaction, "conf_opt") == []
    [sp] = _tasks(session, reaction, "singlepoint")
    assert reaction.stage == "singlepoint" and _inputs(sp)["conformer"] == 0


def test_a_goat_without_a_species_confsearch_header_uses_the_default(session, project, tmp_path):
    from autodft.qm.orca.defaults import DEFAULT_HEADER_CONFSEARCH

    reaction = _to_ts_opt(session, project, tmp_path)
    state = _host(session, reaction)
    state.confsearch_header_id = None
    session.add(state)
    [opt] = _tasks(session, reaction, "ts_opt")
    _judge(session, opt, "ts_opt", tmp_path)
    _tick(session)
    [irc] = _tasks(session, reaction, "irc")
    _judge(session, irc, "ts_irc", tmp_path)
    _tick(session)
    [goat] = _tasks(session, reaction, "confsearch")
    assert session.get(ComputationHeader, goat.header_id).header_text == DEFAULT_HEADER_CONFSEARCH


def test_conformer_fan_out_takes_at_most_four_and_skips_conformer_zero_lookalikes(session, project, tmp_path):
    reaction = _to_confsearch(session, project, tmp_path)
    [goat] = _tasks(session, reaction, "confsearch")
    rows = [(_moved(TS_XYZ, [2], [0.01, 0, 0]), 0.0),  # RMSD < 0.25 to conformer 0
            (_moved(TS_XYZ, [1], [0, 0.9, 0]), 3.5)]  # outside the window
    rows += [(_moved(TS_XYZ, [1], [0, 1.0 + 0.3 * k, 0]), 0.5 + 0.4 * k) for k in range(5)]
    _finish(session, goat, tmp_path, conformers=rows)
    _tick(session)
    confs = _tasks(session, reaction, "conf_opt")
    assert [_inputs(t)["conformer"] for t in confs] == [1, 2, 3, 4]
    assert [_geom(session, t.input_geometry_id).xyz_data for t in confs] == [rows[2 + k][0] for k in range(4)]
    _ticks_idle(session, reaction)
    # Failed conformers are dropped, never failing the reaction.
    for t in confs[1:]:
        _fail_task(session, t, tmp_path)
    _tick(session)
    assert reaction.stage == "conf_opt"
    _finish(session, confs[0], tmp_path, rows[2][0], energy=-93.0, record={"energy": -93.0,
                                                                           "free_energy_correction": 0.0})
    _tick(session)
    assert [_inputs(t)["conformer"] for t in _tasks(session, reaction, "singlepoint")] == [0, 1]


def test_each_finished_conformer_starts_its_singlepoint_while_others_run(session, project, tmp_path):
    reaction = _to_confsearch(session, project, tmp_path)
    [goat] = _tasks(session, reaction, "confsearch")
    rows = [(_moved(TS_XYZ, [1], [0, 1.0 + 0.3 * k, 0]), 0.5 + 0.4 * k) for k in range(2)]
    _finish(session, goat, tmp_path, conformers=rows)
    _tick(session)
    first, second = _tasks(session, reaction, "conf_opt")
    _finish(session, second, tmp_path, rows[1][0], energy=-93.0, record={"energy": -93.0,
                                                                          "free_energy_correction": 0.0})
    _tick(session)
    assert reaction.stage == "conf_opt"
    assert [_inputs(t)["conformer"] for t in _tasks(session, reaction, "singlepoint")] == [0, 2]
    _finish(session, first, tmp_path, rows[0][0], energy=-93.1, record={"energy": -93.1,
                                                                         "free_energy_correction": 0.0})
    _tick(session)
    assert reaction.stage == "singlepoint"
    assert [_inputs(t)["conformer"] for t in _tasks(session, reaction, "singlepoint")] == [0, 2, 1]


def test_an_optts_conformer_landing_on_a_known_ts_is_deduplicated(session, project, tmp_path):
    reaction = _to_confsearch(session, project, tmp_path)
    [goat] = _tasks(session, reaction, "confsearch")
    _finish(session, goat, tmp_path, conformers=[(_moved(TS_XYZ, [1], [0, 1.0, 0]), 1.0)])
    _tick(session)
    [conf] = _tasks(session, reaction, "conf_opt")
    [opt] = _tasks(session, reaction, "ts_opt")
    ts0 = _geom(session, opt.output_geometry_id)
    _finish(session, conf, tmp_path, _moved(ts0.xyz_data, [0], [0.02, 0, 0]), energy=ts0.energy + 1e-5)
    _tick(session)
    assert [_inputs(t)["conformer"] for t in _tasks(session, reaction, "singlepoint")] == [0]


def test_dedup_needs_both_geometry_and_energy():
    a, b = TS_XYZ, _moved(TS_XYZ, [0], [0.02, 0, 0])
    assert ts.dedup([(0, a, -1.0), (1, b, -1.0 + 1e-5)]) == [0]
    assert ts.dedup([(0, a, -1.0), (1, b, -1.001)]) == [0, 1]
    assert ts.dedup([(0, a, -1.0), (1, _moved(TS_XYZ, [1], [0, 1.0, 0]), -1.0)]) == [0, 1]


# The pilot's CH3. + C2H4 TS (wB97X-D3/def2-SVP); GOAT returned it with the methyl turned by 120°.
METHYL_TS = """10
CH3 + C2H4 TS
C -1.177241 -0.740872 -0.638869
H -0.592057 -1.102828 -1.488051
H -1.300207 -1.431585 0.199201
H -2.027087 -0.091937 -0.869076
C 1.409141 0.222898 0.636012
C 0.250212 0.828286 0.265836
H 1.527755 -0.225199 1.627534
H 2.240067 0.102870 -0.066215
H 0.188939 1.382360 -0.675414
H -0.519522 1.056007 1.009041
"""


def test_a_turned_methyl_is_the_same_ts_conformer():
    lines = METHYL_TS.splitlines()
    turned = "\n".join(lines[:3] + [lines[4], lines[5], lines[3]] + lines[6:]) + "\n"
    assert ts.mapping.rmsd_aligned(ts._coords(turned), ts._coords(METHYL_TS)) > ts.SKIP_RMSD
    assert ts.dedup([(0, METHYL_TS, -1.0), (1, turned, -1.0 + 1e-6)]) == [0]
    assert ts.pick_conformers(METHYL_TS, [MoleculeGeometry(id=1, xyz_data=turned, relative_energy=0.0)]) == []


def test_no_singlepoint_fails_the_reaction(session, project, tmp_path):
    reaction = _to_confsearch(session, project, tmp_path)
    [goat] = _tasks(session, reaction, "confsearch")
    _fail_task(session, goat, tmp_path)
    _tick(session)
    [sp] = _tasks(session, reaction, "singlepoint")
    _fail_task(session, sp, tmp_path, "['SCF Convergence']")
    _tick(session)
    assert (reaction.status, reaction.error) == ("failed", "no TS conformer finished its singlepoint")


# -- NEB failures ---------------------------------------------------------------

def test_a_failed_gxtb_neb_runs_once_at_gfn2_then_fails(session, project, tmp_path):
    reaction = _to_neb(session, project)
    [neb] = _tasks(session, reaction, "neb")
    _fail_task(session, neb, tmp_path, "['NEB Convergence']")
    _tick(session)
    first, gfn2 = _tasks(session, reaction, "neb")
    assert reaction.neb_level == "gfn2" and reaction.status == "running"
    assert _inputs(gfn2) == {**_inputs(first), "level": "gfn2"}
    assert gfn2.input_geometry_id == first.input_geometry_id
    _ticks_idle(session, reaction)
    _fail_task(session, gfn2, tmp_path, "['TS Mode Too Soft']")
    _tick(session)
    assert reaction.status == "failed" and reaction.error.startswith(f"NEB-TS failed: task {gfn2.id}: ")
    assert len(_tasks(session, reaction, "neb")) == 2


def test_a_gxtb_fallback_switches_to_gfn2_at_once(session, project, tmp_path):
    reaction = _to_neb(session, project)
    [neb] = _tasks(session, reaction, "neb")
    _fail_task(session, neb, tmp_path, format_checks([GXTB_FALLBACK]))
    _tick(session)
    assert reaction.neb_level == "gfn2" and [_inputs(t)["level"] for t in _tasks(session, reaction)] == [
        "gxtb", "gfn2"]


def test_a_neb_intermediate_fails_the_reaction_at_once(session, project, tmp_path):
    reaction = _to_neb(session, project)
    [neb] = _tasks(session, reaction, "neb")
    _fail_task(session, neb, tmp_path, format_checks([ts_parser.NEB_INTERMEDIATE, "NEB Convergence"]))
    _tick(session)
    assert (reaction.status, reaction.error) == ("failed", "NEB found an intermediate: the step is not elementary")
    assert reaction.neb_level == "gxtb" and len(_tasks(session, reaction)) == 1


def test_a_gfn2_reaction_has_no_second_neb(session, project, tmp_path, monkeypatch):
    monkeypatch.setattr("autodft.ts.species.gxtb_covers", lambda elements: False)
    reaction = _to_neb(session, project)
    [neb] = _tasks(session, reaction, "neb")
    assert _inputs(neb)["level"] == "gfn2"
    _fail_task(session, neb, tmp_path, "['NEB Convergence']")
    _tick(session)
    assert reaction.status == "failed" and len(_tasks(session, reaction)) == 1


def test_a_flat_gxtb_neb_runs_once_at_gfn2_then_fails_as_flat(session, project, tmp_path):
    reaction = _to_neb(session, project)
    [neb] = _tasks(session, reaction, "neb")
    _fail_task(session, neb, tmp_path, format_checks([ts_parser.NEB_FLAT]))
    _tick(session)
    first, gfn2 = _tasks(session, reaction, "neb")
    assert reaction.neb_level == "gfn2" and _inputs(gfn2) == {**_inputs(first), "level": "gfn2"}
    _fail_task(session, gfn2, tmp_path, format_checks([ts_parser.TS_MODE, ts_parser.NEB_FLAT]))
    _tick(session)
    assert (reaction.status, reaction.error) == ("failed", "NEB path is flat: no barrier at xTB")


def test_the_pilot_flat_gfn2_neb_fails_the_reaction_without_a_retry(session, project, tmp_path, monkeypatch):
    monkeypatch.setattr("autodft.ts.species.gxtb_covers", lambda elements: False)
    reaction = _to_neb(session, project)
    [neb] = _tasks(session, reaction, "neb")
    job = _judge_failed(session, neb, FIXTURES / "orca7" / "ts_neb_flat", tmp_path)
    assert job.fail_reason == format_checks([ts_parser.NEB_FLAT]) and neb.status == TaskStatus.failed
    _tick(session)
    assert (reaction.status, reaction.error) == ("failed", "NEB path is flat: no barrier at xTB")
    assert len(_tasks(session, reaction)) == 1


# -- OptTS failures -------------------------------------------------------------

def test_a_failed_optts_restarts_once_from_the_climbing_image(session, project, tmp_path):
    reaction = _to_ts_opt(session, project, tmp_path)
    [opt] = _tasks(session, reaction, "ts_opt")
    _fail_task(session, opt, tmp_path)
    _tick(session)
    first, ci = _tasks(session, reaction, "ts_opt")
    assert _inputs(ci) == {**_inputs(first), "geometry": "ci"}
    geom = _geom(session, ci.input_geometry_id)
    assert geom.label == "ts_ci" and geom.xyz_data == _moved(TS_XYZ, [2], [0.05, 0, 0])
    _ticks_idle(session, reaction)
    _fail_task(session, ci, tmp_path)
    _tick(session)
    assert reaction.status == "failed" and reaction.error.startswith("OptTS failed from the NEB saddle")


def test_a_failed_optts_without_a_climbing_image_fails(session, project, tmp_path):
    reaction = _to_neb(session, project)
    [neb] = _tasks(session, reaction, "neb")
    _finish(session, neb, tmp_path, TS_XYZ)
    _tick(session)
    [opt] = _tasks(session, reaction, "ts_opt")
    _fail_task(session, opt, tmp_path)
    _tick(session)
    assert reaction.status == "failed" and "kept no climbing image" in reaction.error


# -- 2->1 and 2->2 endpoints ----------------------------------------------------

def _da(session, project):
    return _create(session, [project("butadiene", "C=CC=C"), project("ethylene", "C=C")],
                   [project("cyclohexene", "C1=CCCCC1")])


def _apart(session, reaction) -> str:
    """The two reactants side by side, 8 Å apart, in reactant order: a passing reactant complex."""
    reactants = [_xyz("butadiene"), _xyz("ethylene")]
    n_a = int(reactants[0].split()[0])
    joined = endpoints._block(*endpoints._read(reactants)[:2], "rc")
    return _moved(joined, range(n_a, n_a + int(reactants[1].split()[0])), [8.0, 0, 0])


def test_a_two_to_one_reaction_walks_to_done(session, project, tmp_path):
    reaction = _da(session, project)
    _tick(session)
    [rc] = _tasks(session, reaction, "endpoints")
    inputs = _inputs(rc)
    assert (reaction.stage, rc.task_type, inputs["role"]) == ("endpoints", TaskType.ts_endpoints, "rc")
    assert sorted((c[1], c[2], c[3]) for c in inputs["constraints"] if c[3] == endpoints.STRETCH) == [
        (0, 10, 3.2), (3, 11, 3.2)]
    assert _geom(session, rc.input_geometry_id).label == "ts_start"
    assert rc.header_id == _host(session, reaction).optimization_header_id
    _ticks_idle(session, reaction)

    _finish(session, rc, tmp_path, _apart(session, reaction))
    _tick(session)
    [neb] = _tasks(session, reaction, "neb")
    assert reaction.stage == "neb" and neb.input_geometry_id == rc.output_geometry_id
    product = _geom(session, _inputs(neb)["product_geometry_id"])
    assert (product.label, product.origin_task_id) == ("ts_product", None)
    assert json.loads(reaction.active_bonds_json)["mode"] in ([0, 10], [3, 11])

    _finish(session, neb, tmp_path, product.xyz_data)
    _tick(session)
    [opt] = _tasks(session, reaction, "ts_opt")
    _finish(session, opt, tmp_path, product.xyz_data, record={"energy": -234.0, "free_energy_correction": 0.1})
    _tick(session)
    [irc] = _tasks(session, reaction, "irc")
    _finish(session, irc, tmp_path, record={"irc_end_xyz": [product.xyz_data, _apart(session, reaction)]})
    _tick(session)
    assert reaction.flag is None
    [goat] = _tasks(session, reaction, "confsearch")
    _finish(session, goat, tmp_path, conformers=[(product.xyz_data, 0.0)])
    _tick(session)
    [sp] = _tasks(session, reaction, "singlepoint")
    _finish(session, sp, tmp_path, record={"energy": -234.5})
    _tick(session)
    assert (reaction.stage, reaction.status, reaction.flag) == ("done", "successful", None)
    assert [g.label for g in session.exec(select(MoleculeGeometry).where(
        MoleculeGeometry.state_id == _host(session, reaction).id).order_by(col(MoleculeGeometry.id))).all()] == [
        "ts_product", "ts_start", "ts_reactant", "ts_guess", "ts_opt", "ts_conf_0"]


def test_a_failing_endpoint_is_retried_once_at_3_5_a(session, project, tmp_path):
    reaction = _da(session, project)
    _tick(session)
    [rc] = _tasks(session, reaction, "endpoints")
    # Succeeded, but on the product graph: the gate fails it.
    _finish(session, rc, tmp_path, _geom(session, rc.input_geometry_id).xyz_data)
    _tick(session)
    first, retry = _tasks(session, reaction, "endpoints")
    assert _inputs(retry)["stretch"] == 3.5 and "stretch" not in _inputs(first)
    assert {c[3] for c in _inputs(retry)["constraints"]} >= {3.5}
    assert reaction.stage == "endpoints" and reaction.status == "running"
    _ticks_idle(session, reaction)
    _fail_task(session, retry, tmp_path, "['Optimization Convergence']")
    _tick(session)
    assert reaction.status == "failed"
    assert reaction.error == f"endpoints failed: task {retry.id}: ['Optimization Convergence']"


def test_endpoint_gate_reports_a_close_contact(session, project, tmp_path):
    reaction = _da(session, project)
    _tick(session)
    [rc] = _tasks(session, reaction, "endpoints")
    apart = _apart(session, reaction)
    _finish(session, rc, tmp_path, apart)
    m = json.loads(reaction.mapping_json)
    x = endpoints._read(apart)[1]
    symbols = endpoints._read(apart)[0]
    a = next(i for i in range(10) if symbols[i] == "H")
    b = next(i for i in range(10, 16) if symbols[i] == "H")
    out = (x[a] - x[:10].mean(0)) / np.linalg.norm(x[a] - x[:10].mean(0))
    close = _moved(apart, range(10, 16), x[a] + 1.7 * out - x[b])
    assert endpoints.graph_ok(close, [tuple(e) for e in m["reactant_bonds"]])
    assert 1.0 < endpoints.min_contact(close, m["reactant_fragments"]) < endpoints.MIN_CONTACT
    geom = _geom(session, rc.output_geometry_id)
    geom.xyz_data = close
    session.add(geom)
    session.commit()
    assert "has a contact of" in ts._endpoint_gate(session, rc, m)


def _sn2(session, project):
    return _create(session, [project("fluoride", "[F-]", q=-1), project("chloromethane", "CCl")],
                   [project("fluoromethane", "CF"), project("chloride", "[Cl-]", q=-1)])


def test_a_two_to_two_reaction_builds_rc_then_pc_from_it(session, project, tmp_path):
    reaction = _sn2(session, project)
    _tick(session)
    [rc] = _tasks(session, reaction, "endpoints")
    assert _inputs(rc)["role"] == "rc" and _inputs(rc)["constraints"] == [["B", 0, 1, 3.0]]
    start = _geom(session, rc.input_geometry_id)
    _ticks_idle(session, reaction)

    _finish(session, rc, tmp_path, start.xyz_data)
    _tick(session)
    _, pc = _tasks(session, reaction, "endpoints")
    assert _inputs(pc)["role"] == "pc" and pc.input_geometry_id == rc.output_geometry_id
    assert [c[:3] for c in _inputs(pc)["constraints"]] == [["B", 0, 1], ["B", 1, 2]]
    assert reaction.stage == "endpoints"
    _ticks_idle(session, reaction)

    m = json.loads(reaction.mapping_json)
    product = endpoints.renumber([_xyz("fluoromethane"), _xyz("chloride")], m["mapping"])
    away = [i for i, f in enumerate(m["product_fragments"]) if f == 1]
    _finish(session, pc, tmp_path, _moved(product, away, [6.0, 0, 0]))
    _tick(session)
    [neb] = _tasks(session, reaction, "neb")
    assert (neb.input_geometry_id, _inputs(neb)["product_geometry_id"]) == (rc.output_geometry_id,
                                                                            pc.output_geometry_id)
    assert _geom(session, pc.output_geometry_id).label == "ts_product"


def test_a_two_to_two_without_a_bond_between_the_reactants_fails_at_mapping(session, project, monkeypatch):
    def refuse(*args, **kwargs):
        raise endpoints.EndpointError("no bond forms between the two reactants: not one elementary step")

    monkeypatch.setattr(endpoints, "build", refuse)
    reaction = _sn2(session, project)
    _tick(session)
    assert reaction.status == "failed" and reaction.error.startswith("no endpoints: no bond forms")


def test_an_unmappable_reaction_fails_with_the_reason(session, project):
    reaction = _create(session, [project("hcn")], [project("hnc")], mapped_smiles="[C:1]#[N:2]")
    _tick(session)
    assert (reaction.stage, reaction.status) == ("mapping", "failed")
    assert reaction.error.startswith("no mapping: ")


# -- gating ---------------------------------------------------------------------

def test_archived_and_paused_projects_are_not_advanced(session, project, monkeypatch):
    reaction = _create(session, [project("hcn")], [project("hnc")])
    monkeypatch.setattr(ts, "_begin_immediate", lambda *a: pytest.fail("locked with nothing runnable"))
    host = session.get(Molecule, reaction.host_molecule_id)
    host.archived = True
    session.add(host)
    session.commit()
    _tick(session)
    assert reaction.stage == "mapping"
    host.archived = False
    session.add_all([host, ProjectJob(qualified_name=PROJECT, kind=ProjectJobKind.export_csv)])
    session.commit()
    _tick(session)
    assert reaction.stage == "mapping"


def test_mappings_per_tick_are_capped(session, project, monkeypatch):
    monkeypatch.setattr(ts, "MAPPINGS_PER_TICK", 1)
    hcn, hnc = project("hcn"), project("hnc")
    first, second = _create(session, [hcn], [hnc]), _create(session, [hnc], [hcn])
    _tick(session)
    assert (first.stage, second.stage) == ("neb", "mapping")
    _tick(session)
    assert second.stage == "neb"


def test_without_reactions_the_step_is_one_query(session, engine):
    statements = []

    def count(conn, cursor, statement, *args):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", count)
    try:
        ts.advance_transition_states(session, Settings())
    finally:
        event.remove(engine, "before_cursor_execute", count)
    assert len(statements) == 1 and "ts_reactions" in statements[0]


def test_settled_reactions_are_not_looked_at(session, project, monkeypatch):
    reaction = _create(session, [project("hcn")], [project("hnc")])
    reaction.status = "failed"
    session.add(reaction)
    session.commit()
    monkeypatch.setattr(ts, "_advance", lambda *a: pytest.fail("a failed reaction was advanced"))
    _tick(session)


def test_every_stage_has_its_function():
    assert tuple(ts._STAGE_FNS) == STAGES


def test_the_pipeline_runs_step_4d_after_4c(session, monkeypatch):
    from contextlib import nullcontext

    from autodft.engine import pipeline

    labels = []
    monkeypatch.setattr(pipeline, "get_session", lambda: nullcontext(session))
    worker = pipeline.PipelineWorker(Settings(), scheduler=None, qm_engine=None)
    monkeypatch.setattr(worker, "_run_step", lambda session, label, fn: labels.append(label) and False)
    monkeypatch.setattr(pipeline.circuit_breaker, "check", lambda session, settings: [])
    worker.tick()
    assert labels.index("4d: advance transition states") == labels.index("4c: start work from S0*") + 1


# -- repeatable errors end the reaction; one raising reaction leaves no rows -----

def test_a_species_geometry_gone_at_endpoints_fails_the_reaction(session, project, tmp_path):
    reaction = _da(session, project)
    _tick(session)
    [rc] = _tasks(session, reaction, "endpoints")
    reaction.options_json = json.dumps({**json.loads(reaction.options_json),
                                        "species_geometry_ids": {"reactants": [99999, 99998], "products": [99997]}})
    session.add(reaction)
    session.commit()
    _fail_task(session, rc, tmp_path)
    _tick(session)
    assert (reaction.status, reaction.error) == ("failed", "no endpoints: a reactant geometry is gone")


def test_a_rerun_neb_is_waited_for_and_its_failure_ends_the_reaction(session, project, tmp_path):
    reaction = _to_ts_opt(session, project, tmp_path)
    [neb] = _tasks(session, reaction, "neb")
    neb.status = TaskStatus.created  # as rerun_task leaves it
    session.add(neb)
    session.commit()
    _ticks_idle(session, reaction)
    _fail_task(session, neb, tmp_path)
    _tick(session)
    assert (reaction.status, reaction.error) == ("failed", "the NEB this stage builds on is gone")


def test_a_reaction_whose_host_is_gone_fails(session, project):
    from sqlmodel import delete

    reaction = _to_neb(session, project)
    host_id = reaction.host_molecule_id
    for task in _tasks(session, reaction):
        session.delete(task)
    session.exec(delete(MoleculeGeometry).where(MoleculeGeometry.state_id == _host(session, reaction).id))
    session.exec(delete(MoleculeState).where(MoleculeState.molecule_id == host_id))
    session.exec(delete(Molecule).where(Molecule.id == host_id))
    session.commit()
    _tick(session)
    assert (reaction.status, reaction.error) == ("failed", "the host molecule or its state is gone")


def test_a_raising_reaction_leaves_no_rows_fails_and_the_others_advance(session, project, tmp_path, monkeypatch):
    stuck = _to_ts_opt(session, project, tmp_path)
    hcn, hnc = (session.get(MoleculeState, json.loads(ids)[0])
                for ids in (stuck.reactant_state_ids, stuck.product_state_ids))
    fresh = _create(session, [hnc], [hcn])
    state = _host(session, stuck)

    def broken(ctx):
        ctx.session.add(MoleculeGeometry(state_id=ctx.state.id, xyz_data=TS_XYZ, label="half-written"))
        ctx.session.flush()
        raise RuntimeError("boom")

    monkeypatch.setitem(ts._STAGE_FNS, "ts_opt", broken)
    _tick(session)
    assert session.exec(select(MoleculeGeometry).where(MoleculeGeometry.label == "half-written")).all() == []
    assert (stuck.stage, stuck.status, stuck.error) == ("ts_opt", "failed", "internal error: RuntimeError: boom")
    assert fresh.stage == "neb" and len(_tasks(session, fresh, "neb")) == 1
    assert session.exec(select(MoleculeGeometry).where(MoleculeGeometry.state_id == state.id)).all()


def test_mapping_runs_before_any_write(session, project, tmp_path, monkeypatch):
    stuck = _to_ts_opt(session, project, tmp_path)
    hcn, hnc = (session.get(MoleculeState, json.loads(ids)[0])
                for ids in (stuck.reactant_state_ids, stuck.product_state_ids))
    _create(session, [hnc], [hcn])
    calls = []
    real_map, real_advance = ts._map, ts._advance
    monkeypatch.setattr(ts, "_map", lambda *a: calls.append("map") or real_map(*a))
    monkeypatch.setattr(ts, "_advance", lambda *a: calls.append("advance") or real_advance(*a))
    _tick(session)
    assert calls == ["map", "advance", "advance"]


def test_a_preparation_error_fails_the_reaction_without_mapping_under_the_lock(session, project, monkeypatch):
    reaction = _create(session, [project("hcn")], [project("hnc")])
    calls = []

    def broken(*args):
        calls.append(1)
        raise RuntimeError("rdkit")

    monkeypatch.setattr(ts, "_map", broken)
    _tick(session)
    assert (reaction.stage, reaction.status, reaction.error) == ("mapping", "failed",
                                                                  "internal error: RuntimeError: rdkit")
    assert calls == [1]
    _tick(session)
    assert calls == [1]


def test_mappings_stop_for_the_tick_once_the_budget_is_spent(session, project, monkeypatch):
    hcn, hnc = project("hcn"), project("hnc")
    first, second = _create(session, [hcn], [hnc]), _create(session, [hnc], [hcn])
    real_map = ts._map

    def slow(*args):
        time.sleep(0.06)
        return real_map(*args)

    monkeypatch.setattr(ts, "MAPPING_BUDGET_S", 0.05)
    monkeypatch.setattr(ts, "_map", slow)
    _tick(session)
    assert (first.stage, second.stage) == ("neb", "mapping")
    _tick(session)
    assert second.stage == "neb"


# -- real fixtures through the judge ---------------------------------------------

def _judge_failed(session, task, fixture_dir, tmp_path):
    from autodft.engine.state_machine import create_retry_jobs

    path = tmp_path / f"judged_{task.id}"
    shutil.copytree(fixture_dir, path)
    task.status = TaskStatus.pending
    job = ComputationJob(task_id=task.id, attempt=1, job_path=str(path), slurm_status="COMPLETED")
    session.add_all([task, job])
    session.commit()
    _process_finished_job(session, job.id, OrcaParser(), 3)
    create_retry_jobs(session, Settings(), False)
    session.commit()
    return session.get(ComputationJob, job.id)


def test_a_real_gxtb_fallback_neb_switches_to_gfn2(session, project, tmp_path):
    reaction = _create(session, [project("vinyl_alcohol", "C=CO")], [project("acetaldehyde", "CC=O")])
    _tick(session)
    [neb] = _tasks(session, reaction, "neb")
    job = _judge_failed(session, neb, FIXTURES / "orca7" / "ts_neb_fallback", tmp_path)
    assert GXTB_FALLBACK in job.fail_reason and neb.status == TaskStatus.failed
    _tick(session)
    assert reaction.neb_level == "gfn2" and [_inputs(t)["level"] for t in _tasks(session, reaction, "neb")] == [
        "gxtb", "gfn2"]


def test_a_real_neb_and_goat_ensemble_drive_the_conformer_fan_out(session, project, tmp_path):
    reaction = _create(session, [project("vinyl_alcohol", "C=CO")], [project("acetaldehyde", "CC=O")])
    _tick(session)
    [neb] = _tasks(session, reaction, "neb")
    _judge(session, neb, "ts_neb", tmp_path)
    _tick(session)
    [opt] = _tasks(session, reaction, "ts_opt")
    saddle = _geom(session, neb.output_geometry_id).xyz_data
    assert saddle == (ORCA6 / "ts_neb" / ts_parser.NEB_TS_XYZ).read_text()
    _finish(session, opt, tmp_path, saddle, energy=-153.7, record={"energy": -153.7, "free_energy_correction": 0.03})
    _tick(session)
    [irc] = _tasks(session, reaction, "irc")
    _fail_task(session, irc, tmp_path, "['IRC Endpoints']")
    _tick(session)
    [goat] = _tasks(session, reaction, "confsearch")
    _judge(session, goat, "ts_goat", tmp_path)
    rows = session.exec(select(MoleculeGeometry).where(MoleculeGeometry.origin_task_id == goat.id)).all()
    assert rows and all(g.label.startswith("ts_conf_") for g in rows)
    _tick(session)
    expected = ts.pick_conformers(saddle, rows)
    confs = _tasks(session, reaction, "conf_opt")
    assert [t.input_geometry_id for t in confs] == [g.id for g in expected]
    assert reaction.stage == ("conf_opt" if expected else "singlepoint")


def test_a_one_to_two_reaction_walks_to_done(session, project, tmp_path):
    reaction = _create(session, [project("cyclohexene", "C1=CCCCC1")],
                       [project("butadiene", "C=CC=C"), project("ethylene", "C=C")])
    _tick(session)
    [pc] = _tasks(session, reaction, "endpoints")
    assert _inputs(pc)["role"] == "pc" and _geom(session, pc.input_geometry_id).label == "ts_start"
    m = json.loads(reaction.mapping_json)
    product = endpoints.renumber([_xyz("butadiene"), _xyz("ethylene")], m["mapping"])
    away = [i for i, f in enumerate(m["product_fragments"]) if f == 1]
    complex_ = _moved(product, away, [8.0, 0, 0])
    _finish(session, pc, tmp_path, complex_)
    _tick(session)
    [neb] = _tasks(session, reaction, "neb")
    reactant = _geom(session, neb.input_geometry_id)
    assert (reactant.label, reactant.origin_task_id) == ("ts_reactant", None)
    assert _inputs(neb)["product_geometry_id"] == pc.output_geometry_id
    _finish(session, neb, tmp_path, reactant.xyz_data)
    _tick(session)
    [opt] = _tasks(session, reaction, "ts_opt")
    _finish(session, opt, tmp_path, reactant.xyz_data, record={"energy": -234.0, "free_energy_correction": 0.1})
    _tick(session)
    [irc] = _tasks(session, reaction, "irc")
    _finish(session, irc, tmp_path, record={"irc_end_xyz": [complex_, reactant.xyz_data]})
    _tick(session)
    assert reaction.flag is None
    [goat] = _tasks(session, reaction, "confsearch")
    _fail_task(session, goat, tmp_path)
    _tick(session)
    [sp] = _tasks(session, reaction, "singlepoint")
    _finish(session, sp, tmp_path, record={"energy": -234.5})
    _tick(session)
    assert (reaction.stage, reaction.status, reaction.flag) == ("done", "successful", None)
