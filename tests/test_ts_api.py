"""/api/projects/{name}/ts routes, the species-wipe cascade (D22) and project status with reactions."""

from __future__ import annotations

import json

import pytest
from sqlmodel import select

from autodft import accounts
from autodft.api import admin_ops, project_jobs
from autodft.config import Settings
from autodft.db import get_session
from autodft.engine import transition_states as ts
from autodft.extraction import extractor
from autodft.extraction.extractor import ConformerResult
from autodft.models import (
    ComputationHeader, ComputationJob, ComputationTask, Molecule, MoleculeGeometry, MoleculeState, TaskStatus,
    TaskType,
)
from autodft.models.enums import ProjectJobKind
from autodft.models.project_job import ProjectJob
from autodft.models.ts_reaction import TsReaction
from autodft.ts import species
from tests.conftest import api_client
from tests.test_ts_engine import _finish, _xyz

PROJECT = "nho/p"
URL = "/api/projects/nho:p/ts"


def _opt(session, state_id) -> ComputationTask:
    return session.exec(select(ComputationTask).where(ComputationTask.state_id == state_id,
                                                      ComputationTask.task_type == TaskType.optimization)).first()


@pytest.fixture(autouse=True)
def _conformers(monkeypatch):
    """Every species state reports its one optimisation as a finished conformer."""
    def conformers(session, mol, state):
        return [ConformerResult(molecule_id=mol.id, smiles=mol.smiles, state=state.description, conformer_index=1,
                                opt_task_id=_opt(session, state.id).id, e_singlepoint=-1.0, e_combined=-0.9)]

    monkeypatch.setattr(extractor, "extract_state_results", conformers)


def _species(session, name, smiles, m=1, version="7.0", project=PROJECT) -> int:
    headers = session.exec(select(ComputationHeader).order_by(ComputationHeader.id)).all()[:3]
    mol = Molecule(smiles=smiles, project_name=project, priority=7)
    session.add(mol)
    session.flush()
    state = MoleculeState(molecule_id=mol.id, description="S0", multiplicity=m, charge=0,
                          metadata_json=json.dumps({"orca_version": version}),
                          confsearch_header_id=headers[0].id, optimization_header_id=headers[1].id,
                          singlepoint_header_id=headers[2].id)
    session.add(state)
    session.flush()
    opt = ComputationTask(task_type=TaskType.optimization, status=TaskStatus.successful, state_id=state.id,
                          header_id=state.optimization_header_id, has_followups=False)
    session.add(opt)
    session.flush()
    geom = MoleculeGeometry(state_id=state.id, xyz_data=_xyz(name), origin_task_id=opt.id)
    session.add(geom)
    session.flush()
    opt.output_geometry_id = geom.id
    session.add(opt)
    session.add(ComputationTask(task_type=TaskType.singlepoint, status=TaskStatus.successful, state_id=state.id,
                                header_id=state.singlepoint_header_id, depends_on_task_id=opt.id,
                                has_followups=False))
    session.flush()
    return state.id


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """(client, {who: headers}, settings, {species: state id}) with nho owning nho/p, eve a stranger."""
    ids, keys = {}, {}

    def seed(session):
        eve, key = accounts.create_user(session, "eve")
        accounts.get_or_create_project(session, eve, "p")
        keys["eve"] = {"X-AutoDFT-API-Key": key}
        keys["admin"] = {"X-AutoDFT-API-Key": accounts.rotate_api_key(
            session, accounts.get_user_by_username(session, "admin"))}
        for name, smiles in (("hcn", "C#N"), ("hnc", "[C-]#[NH+]"), ("butadiene", "C=CC=C"),
                             ("ethylene", "C=C"), ("cyclohexene", "C1=CCCCC1")):
            ids[name] = _species(session, name, smiles)
        ids["hnc_61"] = _species(session, "hnc", "[C-]#[NH+]", version="6.1")
        _species(session, "hcn", "C#N", project="eve/p")

    monkeypatch.setattr(admin_ops, "admin_scheduler", lambda settings: _Scheduler())
    with api_client(tmp_path, user="nho", project="p", seed=seed) as (client, owner, settings):
        keys["nho"] = owner
        yield client, keys, settings, ids


class _Scheduler:
    cancelled: list = []

    def cancel_many(self, slurm_ids, timeout=None):
        _Scheduler.cancelled.extend(slurm_ids)
        return len(slurm_ids)


def _create(client, keys, ids, r=("hcn",), p=("hnc",), who="nho", **extra):
    body = {"reactants": [ids[x] for x in r], "products": [ids[x] for x in p], **extra}
    return client.post(URL, json=body, headers=keys[who])


def _count(model) -> int:
    with get_session() as session:
        return len(session.exec(select(model)).all())


def test_a_dry_run_logs_no_creation(env, caplog):
    from autodft import service
    from autodft.api.identity import local_admin

    _, _, _, ids = env
    spec = service.Submission(project="nho/p", reactions=[{"reactants": [ids["hcn"]], "products": [ids["hnc"]]}])
    with caplog.at_level("INFO"):
        service.submit(local_admin(), spec, dry_run=True)
    assert "created" not in caplog.text
    with caplog.at_level("INFO"):
        service.submit(local_admin(), spec)
    assert "Reaction 1 created in nho/p" in caplog.text


def test_the_same_reaction_twice_is_refused_as_a_conflict(env):
    client, keys, _, ids = env
    [row] = _create(client, keys, ids).json()["created"]
    response = _create(client, keys, ids)
    assert response.status_code == 409 and response.json()["code"] == "conflict"
    assert f"reaction {row['id']}" in response.json()["detail"]
    assert _create(client, keys, ids, ("hnc",), ("hcn",)).status_code == 200  # the reverse is its own request
    assert _count(TsReaction) == 2


def test_a_dry_run_checks_the_reactions_and_creates_none(env):
    from autodft import service
    from autodft.api.identity import Identity

    client, keys, _, ids = env
    with get_session() as session:
        nho = Identity(username="nho", is_admin=False, user_id=accounts.get_user_by_username(session, "nho").id)
    spec = service.Submission(project="nho/p", reactions=[{"reactants": [ids["hcn"]], "products": [ids["hnc"]]}])
    assert service.submit(nho, spec, dry_run=True)["reactions"] == [
        {"id": None, "reaction": "C#N>>[C-]#[NH+]", "multiplicity": 1, "reactants": [ids["hcn"]],
         "products": [ids["hnc"]]}]
    assert _count(TsReaction) == 0
    [reaction_id] = service.submit(nho, spec)["reactions"]
    assert service.status(nho, reaction_id=reaction_id)["id"] == reaction_id
    assert service.cancel(nho, reaction_id=reaction_id)["confirmation_required"] == "C#N>>[C-]#[NH+]"


# -- access (C4) ---------------------------------------------------------------

@pytest.mark.parametrize("path", ["", "/species", "/candidates?reactants=1"])
def test_owner_and_admin_see_the_routes_and_a_stranger_gets_404(env, path):
    client, keys, _, _ = env
    assert client.get(URL + path, headers=keys["nho"]).status_code in (200, 400)
    assert client.get(URL + path, headers=keys["admin"]).status_code in (200, 400)
    assert client.get(URL + path, headers=keys["eve"]).status_code == 404


def test_a_stranger_cannot_create_preview_retry_or_delete(env):
    client, keys, _, ids = env
    assert _create(client, keys, ids, who="eve").status_code == 404
    assert client.post(URL + "/preview", json={"reactants": [ids["hcn"]], "products": [ids["hnc"]]},
                       headers=keys["eve"]).status_code == 404
    [row] = _create(client, keys, ids).json()["created"]
    for method, path in (("post", "/retry"), ("get", "/delete-preview"), ("get", "")):
        assert getattr(client, method)(f"{URL}/{row['id']}{path}", headers=keys["eve"]).status_code == 404
    assert client.post(f"{URL}/{row['id']}/delete", json={"confirm": "x"}, headers=keys["eve"]).status_code == 404
    assert client.post(f"{URL}/{row['id']}/delete", json={"confirm": "x"},
                       headers=keys["admin"]).status_code == 400  # admin reaches it; wrong confirmation


# -- species and candidates ------------------------------------------------------

def test_species_are_grouped_by_family_and_orca_version(env):
    client, keys, _, ids = env
    body = client.get(URL + "/species", headers=keys["nho"]).json()
    assert body["skipped"] == []
    by_version = {f["orca_version"]: f for f in body["families"]}
    assert set(by_version) == {"7.0", "6.1"}
    assert [s["state_id"] for s in by_version["6.1"]["species"]] == [ids["hnc_61"]]
    hcn = next(s for s in by_version["7.0"]["species"] if s["state_id"] == ids["hcn"])
    assert (hcn["formula"], hcn["charge"], hcn["multiplicity"], hcn["smiles"]) == ("CHN", 0, 1, "C#N")
    assert by_version["7.0"]["headers"]["optimization"]["label"]


def test_candidates_list_singles_and_pairs_of_the_same_family_and_version(env):
    client, keys, _, ids = env
    body = client.get(f"{URL}/candidates?reactants={ids['butadiene']},{ids['ethylene']}",
                      headers=keys["nho"]).json()
    assert body["formula"] == "C6H10" and body["spin_set"] == [1]
    assert [[p["state_id"] for p in c["products"]] for c in body["singles"]] == [[ids["cyclohexene"]]]
    assert body["singles"][0]["allowed"] == [1] and body["singles"][0]["default"] == 1
    hcn = client.get(f"{URL}/candidates?reactants={ids['hcn']}", headers=keys["nho"]).json()
    # hnc on ORCA 6.1 is never listed (R1)
    assert [[p["state_id"] for p in c["products"]] for c in hcn["singles"]] == [[ids["hnc"]]]


def test_species_and_candidates_carry_the_energies(env):
    client, keys, _, ids = env
    [fam] = [f for f in client.get(URL + "/species", headers=keys["nho"]).json()["families"]
             if f["orca_version"] == "7.0"]
    assert {(s["e_sp_eh"], s["g_eh"]) for s in fam["species"]} == {(-1.0, -0.9)}
    body = client.get(f"{URL}/candidates?reactants={ids['hcn']}", headers=keys["nho"]).json()
    assert (body["singles"][0]["products"][0]["e_sp_eh"], body["reactants"][0]["g_eh"]) == (-1.0, -0.9)


def test_candidates_name_the_existing_reactions_create_would_refuse(env):
    client, keys, settings, ids = env
    with get_session() as session:
        other = _species(session, "hnc", "[C-]#[NH+]")
        session.commit()

    def existing(r="hcn"):
        body = client.get(f"{URL}/candidates?reactants={ids[r]}", headers=keys["nho"]).json()
        return {c["products"][0]["state_id"]: c["existing"] for c in body["singles"]}

    assert existing() == {ids["hnc"]: [], other: []}
    [row] = _create(client, keys, ids).json()["created"]
    with get_session() as session:  # a mapped reaction is another one: create accepts it again unmapped
        ts.create_reaction(session, settings, PROJECT, [ids["hcn"]], [other], mapped_smiles="[C:1]#[N:2]")
        session.commit()
    assert existing() == {ids["hnc"]: [{"multiplicity": 1, "reaction_id": row["id"]}], other: []}
    # Same direction only: hnc -> hcn is free.
    assert existing("hnc")[ids["hcn"]] == []
    assert _create(client, keys, ids).status_code == 409
    assert client.post(URL, json={"reactants": [ids["hcn"]], "products": [other]},
                       headers=keys["nho"]).status_code == 200


@pytest.mark.parametrize("query, detail", [
    ("x", "state ids"), ("1,2,3", "one or two"), ("999", "not a species"),
])
def test_candidates_refuse_bad_reactants(env, query, detail):
    client, keys, _, _ = env
    response = client.get(f"{URL}/candidates?reactants={query}", headers=keys["nho"])
    assert response.status_code == 400 and detail in response.json()["detail"]


def test_candidates_refuse_reactants_on_two_orca_versions(env):
    client, keys, _, ids = env
    response = client.get(f"{URL}/candidates?reactants={ids['hcn']},{ids['hnc_61']}", headers=keys["nho"])
    assert response.status_code == 400 and "ORCA versions" in response.json()["detail"]


# -- preview ---------------------------------------------------------------------

def test_preview_maps_and_builds_endpoints_without_writing(env):
    client, keys, _, ids = env
    before = (_count(Molecule), _count(TsReaction), _count(MoleculeState))
    response = client.post(URL + "/preview", json={"reactants": [ids["butadiene"], ids["ethylene"]],
                                                    "products": [ids["cyclohexene"]]}, headers=keys["nho"])
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["kind"] == "2to1" and body["multiplicity"] == 1 and body["neb_level"] == "gxtb"
    assert len(body["formed"]) == 2 and all(b["label"].startswith("C") for b in body["formed"])
    assert body["endpoints"]["product"] and body["endpoints"]["reactant"] is None
    assert len(body["endpoints"]["constraints"]) == 2 and body["warnings"] == []
    assert (_count(Molecule), _count(TsReaction), _count(MoleculeState)) == before


def test_preview_reports_a_bad_mapped_smiles_as_400(env):
    client, keys, _, ids = env
    response = client.post(URL + "/preview", json={"reactants": [ids["hcn"]], "products": [ids["hnc"]],
                                                    "mapped_smiles": "[C:1]#[N:2]>>[C:1]#[N:2]"}, headers=keys["nho"])
    assert response.status_code == 400 and response.json()["detail"].startswith("no mapping")


# -- create ----------------------------------------------------------------------

def test_create_one_reaction(env):
    client, keys, _, ids = env
    response = _create(client, keys, ids)
    assert response.status_code == 200, response.text
    [row] = response.json()["created"]
    assert (row["reaction"], row["stage"], row["status"], row["kind"], row["multiplicity"]) == (
        "C#N>>[C-]#[NH+]", "mapping", "created", "1to1", 1)
    with get_session() as session:
        host = session.get(Molecule, row["host_molecule_id"])
        assert (host.kind, host.priority) == ("ts", 7)


@pytest.mark.parametrize("body, detail", [
    ({"r": ("hcn",), "p": ("hcn",)}, "the products are the reactants"),
    ({"r": ("hcn",), "p": ("hnc_61",)}, "different ORCA versions"),
    ({"r": ("hcn",), "p": ("ethylene",)}, "same atoms"),
    ({"r": ("hcn",), "p": ("hnc",), "multiplicity": 3}, "multiplicity 3 is not one of the allowed [1]"),
])
def test_create_answers_400_with_the_refusal_reason(env, body, detail):
    client, keys, _, ids = env
    extra = {k: v for k, v in body.items() if k not in ("r", "p")}
    response = _create(client, keys, ids, body["r"], body["p"], **extra)
    assert response.status_code == 400 and detail in response.json()["detail"]
    assert _count(TsReaction) == 0


def test_create_refuses_a_foreign_state_and_a_priority(env):
    client, keys, _, ids = env
    with get_session() as session:
        foreign = session.exec(select(MoleculeState).join(Molecule).where(Molecule.project_name == "eve/p")).one()
    response = client.post(URL, json={"reactants": [foreign.id], "products": [ids["hnc"]]}, headers=keys["nho"])
    assert response.status_code == 400 and "not a species of project" in response.json()["detail"]
    assert _create(client, keys, ids, priority=50).status_code == 422  # D19


def test_a_species_wiped_after_the_report_is_refused_409(env):
    _, _, _, ids = env
    with get_session() as session:
        report = species.species_report(session, PROJECT)
        admin_ops._delete_molecule_rows(session, [session.get(MoleculeState, ids["hnc"]).molecule_id])
        session.commit()
        with pytest.raises(ts.ReactionRefused, match="no longer exists") as info:
            ts.create_reaction(session, Settings(), PROJECT, [ids["hcn"]], [ids["hnc"]], report=report)
    assert info.value.status == 409


def test_the_species_scan_runs_outside_the_creation_lock(env, monkeypatch):
    client, keys, _, ids = env
    held, scan = [], species.species_report

    def report(session, project):
        held.append(project_jobs._CREATE_LOCK.locked())
        return scan(session, project)

    monkeypatch.setattr(species, "species_report", report)
    assert _create(client, keys, ids).status_code == 200
    assert held == [False]


def test_a_list_is_created_all_or_nothing(env):
    client, keys, _, ids = env
    good = {"reactants": [ids["hcn"]], "products": [ids["hnc"]]}
    bad = {"reactants": [ids["hcn"]], "products": [ids["ethylene"]]}
    response = client.post(URL, json={"reactions": [good, bad]}, headers=keys["nho"])
    assert response.status_code == 400
    assert response.json()["detail"].startswith("reaction 2: ") and "none was created" in response.json()["detail"]
    assert "all-or-nothing" in response.json()["policy"]
    assert (_count(TsReaction), _count(Molecule)) == (0, 7)
    diels_alder = {"reactants": [ids["butadiene"], ids["ethylene"]], "products": [ids["cyclohexene"]]}
    response = client.post(URL, json={"reactions": [good, diels_alder]}, headers=keys["nho"])
    assert response.status_code == 200 and len(response.json()["created"]) == 2
    assert "all-or-nothing" in response.json()["policy"]


def test_a_batch_naming_one_reaction_twice_creates_none(env):
    client, keys, _, ids = env
    good = {"reactants": [ids["hcn"]], "products": [ids["hnc"]]}
    response = client.post(URL, json={"reactions": [good, {**good, "multiplicity": 1}]}, headers=keys["nho"])
    detail = response.json()["detail"]
    assert response.status_code == 409 and detail.startswith("reaction 2: ")
    # The first was never created: the refusal names the species, not an id.
    assert "listed earlier in this batch" in detail and f"[{ids['hcn']}]" in detail and "reaction 1" not in detail
    assert _count(TsReaction) == 0


def test_writes_are_refused_while_archived(env):
    client, keys, _, ids = env
    [row] = _create(client, keys, ids).json()["created"]
    with get_session() as session:
        for mol in session.exec(select(Molecule).where(Molecule.project_name == PROJECT)).all():
            mol.archived = True
            session.add(mol)
        session.commit()
    assert _create(client, keys, ids).status_code == 409
    assert client.post(f"{URL}/{row['id']}/retry", headers=keys["nho"]).status_code == 409
    response = client.post(f"{URL}/{row['id']}/delete", json={"confirm": row["reaction"]}, headers=keys["nho"])
    assert response.status_code == 409
    # T12-9: a live reaction whose host is archived reads archived.
    [listed] = client.get(URL, headers=keys["nho"]).json()
    assert (listed["status"], listed["archived"]) == ("archived", True)


def test_writes_are_refused_while_a_background_job_runs(env):
    client, keys, _, ids = env
    [row] = _create(client, keys, ids).json()["created"]
    with get_session() as session:
        session.add(ProjectJob(qualified_name=PROJECT, kind=ProjectJobKind.export_csv))
        session.commit()
    assert _create(client, keys, ids).status_code == 409
    assert client.post(f"{URL}/{row['id']}/retry", headers=keys["nho"]).status_code == 409
    response = client.post(f"{URL}/{row['id']}/delete", json={"confirm": row["reaction"]}, headers=keys["nho"])
    assert response.status_code == 409 and _count(TsReaction) == 1


# -- list, detail, retry ---------------------------------------------------------

def _tick(settings):
    with get_session() as session:
        ts.advance_transition_states(session, settings)
        session.commit()


def test_list_and_detail_follow_the_engine(env):
    client, keys, settings, ids = env
    [row] = _create(client, keys, ids).json()["created"]
    _tick(settings)
    [listed] = client.get(URL, headers=keys["nho"]).json()
    assert (listed["stage"], listed["status"], listed["neb_level"]) == ("neb", "running", "gxtb")
    assert listed["tasks"] == {"total": 1, "successful": 0, "failed": 0, "open": 1}
    assert listed["summary"]["dG_fwd_kcal"] is None
    detail = client.get(f"{URL}/{row['id']}", headers=keys["nho"]).json()
    assert detail["spin_sets"]["allowed"] == [1] and detail["active_bonds"]["formed"]
    assert detail["results"]["stage"] == "neb" and detail["mapped_smiles"] is None
    assert client.get(f"{URL}/9999", headers=keys["nho"]).status_code == 404


def test_retry_restarts_a_failed_reaction_and_refuses_a_running_one(env):
    client, keys, settings, ids = env
    [row] = _create(client, keys, ids).json()["created"]
    response = client.post(f"{URL}/{row['id']}/retry", headers=keys["nho"])
    assert response.status_code == 409 and "has not failed" in response.json()["detail"]
    with get_session() as session:
        reaction = session.get(TsReaction, row["id"])
        reaction.status, reaction.error = "failed", "no mapping: test"
        session.add(reaction)
        session.commit()
    response = client.post(f"{URL}/{row['id']}/retry", headers=keys["nho"])
    assert response.status_code == 200, response.text
    assert (response.json()["status"], response.json()["error"]) == ("created", None)


def test_reassigning_a_project_moves_its_reactions(env):
    client, keys, _, ids = env
    [row] = _create(client, keys, ids).json()["created"]
    with get_session() as session:
        accounts.create_user(session, "lab")
    response = client.post("/api/admin/projects/nho:p/reassign", json={"owner": "lab"}, headers=keys["admin"])
    assert response.status_code == 200, response.text
    [listed] = client.get("/api/projects/lab:p/ts", headers=keys["admin"]).json()
    assert listed["id"] == row["id"]
    assert client.get(URL, headers=keys["nho"]).status_code == 404
    assert client.get(URL, headers=keys["admin"]).json() == []
    with get_session() as session:
        assert session.get(TsReaction, row["id"]).project_name == "lab/p"


# -- delete ----------------------------------------------------------------------

def test_delete_preview_and_typed_confirmation(env):
    client, keys, settings, ids = env
    [row] = _create(client, keys, ids).json()["created"]
    _tick(settings)
    with get_session() as session:
        [neb] = session.exec(select(ComputationTask).join(MoleculeState)
                             .where(MoleculeState.molecule_id == row["host_molecule_id"])).all()
        session.add(ComputationJob(task_id=neb.id, attempt=1, job_path="/x", slurm_jobid="77",
                                   slurm_status="RUNNING"))
        session.commit()
    host_dir = settings.comp_data_path / f"mol_{row['host_molecule_id']}"
    host_dir.mkdir(parents=True)
    (host_dir / "f").write_text("x")
    preview = client.get(f"{URL}/{row['id']}/delete-preview", headers=keys["nho"]).json()
    assert preview["confirmation_required"] == row["reaction"]
    assert preview["rows"]["ts_reactions"] == 1 and preview["rows"]["tasks"] == 1
    response = client.post(f"{URL}/{row['id']}/delete", json={"confirm": "C#N"}, headers=keys["nho"])
    assert response.status_code == 400 and _count(TsReaction) == 1
    _Scheduler.cancelled = []
    response = client.post(f"{URL}/{row['id']}/delete", json={"confirm": row["reaction"]}, headers=keys["nho"])
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["deleted"] and body["rows"]["ts_reactions"] == 1 and body["jobs_cancelled"] == 1
    assert _Scheduler.cancelled == ["77"] and body["comp_data_removed"] and not host_dir.exists()
    assert _count(TsReaction) == 0 and _count(Molecule) == 7


# -- wipes (D22) -----------------------------------------------------------------

def test_a_molecule_wipe_lists_and_removes_the_reactions_built_on_it(env):
    client, keys, settings, ids = env
    [row] = _create(client, keys, ids).json()["created"]
    [other] = _create(client, keys, ids, ("butadiene", "ethylene"), ("cyclohexene",)).json()["created"]
    with get_session() as session:
        hcn = session.get(MoleculeState, ids["hcn"]).molecule_id
        ethylene = session.get(MoleculeState, ids["ethylene"]).molecule_id
    host_dir = settings.comp_data_path / f"mol_{row['host_molecule_id']}"
    host_dir.mkdir(parents=True)
    preview = client.get(f"/api/molecules/{hcn}/wipe-preview", headers=keys["nho"]).json()
    assert preview["rows"]["ts_reactions"] == 1
    assert preview["transition_states"] == [{"id": row["id"], "reaction": row["reaction"],
                                             "host_molecule_id": row["host_molecule_id"],
                                             "stage": "mapping", "status": "created"}]
    response = client.post(f"/api/molecules/{hcn}/wipe", json={"confirm": "C#N"}, headers=keys["nho"])
    assert response.status_code == 200, response.text
    assert response.json()["transition_states"] == [row["id"]] and response.json()["rows"]["ts_reactions"] == 1
    assert not host_dir.exists()
    with get_session() as session:
        assert session.get(TsReaction, row["id"]) is None
        assert session.get(Molecule, row["host_molecule_id"]) is None
        assert session.get(TsReaction, other["id"]) is not None
    # A species no reaction uses previews as before: no new keys.
    with get_session() as session:
        unused = session.exec(select(Molecule).where(Molecule.smiles == "[C-]#[NH+]")).first().id
    preview = client.get(f"/api/molecules/{unused}/wipe-preview", headers=keys["nho"]).json()
    assert "transition_states" not in preview and "ts_reactions" not in preview["rows"]
    assert client.get(f"/api/molecules/{ethylene}/wipe-preview",
                      headers=keys["nho"]).json()["transition_states"][0]["id"] == other["id"]


def test_the_molecule_wipe_preview_counts_the_cascaded_hosts(env):
    client, keys, settings, ids = env
    [row] = _create(client, keys, ids).json()["created"]
    _tick(settings)
    with get_session() as session:
        hcn = session.get(MoleculeState, ids["hcn"]).molecule_id
    host_dir = settings.comp_data_path / f"mol_{row['host_molecule_id']}"
    host_dir.mkdir(parents=True)
    (host_dir / "f").write_text("x" * 100)
    preview = client.get(f"/api/molecules/{hcn}/wipe-preview", headers=keys["nho"]).json()
    assert preview["files"]["bytes"] == 100
    response = client.post(f"/api/molecules/{hcn}/wipe", json={"confirm": "C#N"}, headers=keys["nho"])
    assert response.status_code == 200, response.text
    done = response.json()
    assert preview["rows"] == {k: v for k, v in done["rows"].items() if k != "molecules"}
    assert preview["rows"]["tasks"] == 3 and done["bytes_freed"] == 100


def test_a_project_wipe_removes_reactions_and_hosts(env):
    client, keys, settings, ids = env
    _create(client, keys, ids)
    _create(client, keys, ids, ("butadiene", "ethylene"), ("cyclohexene",))
    _tick(settings)
    preview = client.get("/api/projects/nho:p/wipe-preview", headers=keys["nho"]).json()
    assert preview["rows"]["ts_reactions"] == 2 and preview["rows"]["molecules"] == 8
    response = client.post("/api/projects/nho:p/wipe", json={"confirm": PROJECT}, headers=keys["nho"])
    assert response.status_code == 200, response.text
    assert response.json()["rows"]["ts_reactions"] == 2
    with get_session() as session:
        assert session.exec(select(Molecule).where(Molecule.project_name == PROJECT)).all() == []
    assert _count(TsReaction) == 0


def test_the_wipe_preview_of_a_project_without_reactions_is_unchanged(env):
    client, keys, _, _ = env
    preview = client.get("/api/projects/eve:p/wipe-preview", headers=keys["admin"]).json()
    assert list(preview["rows"]) == ["molecules", "states", "tasks", "geometries", "jobs", "job_results",
                                     "queued_entrypoints"]
    with get_session() as session:
        mol = session.exec(select(Molecule).where(Molecule.project_name == "eve/p")).one()
    preview = client.get(f"/api/molecules/{mol.id}/wipe-preview", headers=keys["admin"]).json()
    assert list(preview) == ["molecule_id", "smiles", "project", "rows", "files", "confirmation_required"]
    assert list(preview["rows"]) == ["states", "tasks", "geometries", "jobs", "job_results"]


# -- files -----------------------------------------------------------------------

def test_files_of_the_neb_and_the_reported_ts(env, tmp_path):
    client, keys, settings, ids = env
    [row] = _create(client, keys, ids).json()["created"]
    _tick(settings)
    assert client.get(f"{URL}/{row['id']}/files/mep", headers=keys["nho"]).status_code == 404
    with get_session() as session:
        [neb] = session.exec(select(ComputationTask).join(MoleculeState)
                             .where(MoleculeState.molecule_id == row["host_molecule_id"])).all()
        _finish(session, neb, tmp_path, _xyz("hcn"), files={"input_MEP_trj.xyz": "MEP", "input.final.interp": "I",
                                                            "output.out": "OUT"})
        neb_id = neb.id
    response = client.get(f"{URL}/{row['id']}/files/mep", headers=keys["nho"])
    assert response.status_code == 200 and response.text == "MEP"
    assert f"ts{row['id']}_task{neb_id}_input_MEP_trj.xyz" in response.headers["content-disposition"]
    assert client.get(f"{URL}/{row['id']}/files/interp", headers=keys["nho"]).text == "I"
    assert client.get(f"{URL}/{row['id']}/files/out?task_id={neb_id}", headers=keys["nho"]).text == "OUT"
    assert client.get(f"{URL}/{row['id']}/files/out?task_id=1", headers=keys["nho"]).status_code == 404
    assert client.get(f"{URL}/{row['id']}/files/hess", headers=keys["nho"]).status_code == 400
    assert client.get(f"{URL}/{row['id']}/files/xyz", headers=keys["nho"]).status_code == 404
    with get_session() as session:
        reaction = session.get(TsReaction, row["id"])
        reaction.results_json = json.dumps({"conformers": [{"conformer": 2, "reported": True, "xyz": "XYZ"}]})
        session.add(reaction)
        session.commit()
    response = client.get(f"{URL}/{row['id']}/files/xyz", headers=keys["nho"])
    assert response.text == "XYZ" and f"ts{row['id']}_conf2.xyz" in response.headers["content-disposition"]
    assert client.get(f"{URL}/{row['id']}/files/xyz", headers=keys["eve"]).status_code == 404


# -- project status (parked item) -------------------------------------------------

def test_project_status_runs_while_only_reactions_run(env):
    client, keys, settings, ids = env
    before = client.get("/api/projects/nho:p", headers=keys["nho"]).json()
    assert before["status"] == "complete" and "transition_states" not in before
    [row] = _create(client, keys, ids).json()["created"]
    _tick(settings)
    body = client.get("/api/projects/nho:p", headers=keys["nho"]).json()
    assert body["status"] == "running" and body["in_flight_tasks"] == 1 and body["in_flight_molecules"] == 0
    assert body["transition_states"] == {"total": 1, "in_flight": 1, "in_flight_tasks": 1, "successful": 0,
                                         "failed": 0, "archived": 0}
    with get_session() as session:
        reaction = session.get(TsReaction, row["id"])
        reaction.status = "failed"
        session.add(reaction)
        for task in session.exec(select(ComputationTask).join(MoleculeState)
                                 .where(MoleculeState.molecule_id == row["host_molecule_id"])).all():
            task.status = TaskStatus.failed
            session.add(task)
        session.commit()
    body = client.get("/api/projects/nho:p", headers=keys["nho"]).json()
    assert body["status"] == "complete_with_failures" and body["in_flight_tasks"] == 0
    assert {k: v for k, v in before.items() if k != "transition_states"} == {
        k: v for k, v in body.items() if k not in ("transition_states", "status")} | {"status": "complete"}
