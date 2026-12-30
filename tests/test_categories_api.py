"""Category flags through POST /api/submit and /api/submit-batch."""

from __future__ import annotations

import json

import pytest
from sqlmodel import select

from autodft import accounts, categories
from autodft.db import get_session
from autodft.models import CalculationEntrypoint, Molecule
from tests.conftest import api_client


def _stored(text: str) -> None:
    """Save *text* as a header, as admin would; a user may only send stored text."""
    from autodft.models import ComputationHeader

    with get_session() as session:
        session.add(ComputationHeader(header_text=text))
        session.commit()


def _with_cco(session):
    session.add(Molecule(smiles="CCO", project_name="nho/p"))


@pytest.fixture()
def api(tmp_path):
    with api_client(tmp_path, user="nho", project="p", seed=_with_cco) as (client, headers, _):
        yield client, headers


@pytest.fixture()
def api_with_nbo(tmp_path):
    with api_client(tmp_path, user="nho", project="p", seed=_with_cco, nbo_exe="/path/to/nbo7.i8.exe") as env:
        yield env[:2]


def _metadata(entry_id: int) -> dict:
    with get_session() as session:
        return json.loads(session.get(CalculationEntrypoint, entry_id).request_metadata)


class TestSubmit:
    def test_a_flag_is_recorded(self, api):
        client, key = api
        r = client.post("/api/submit", headers=key,
                        json={"smiles": "c1ccccc1", "project": "p", "request_spec_uvvis": True})
        assert r.status_code == 200, r.text
        assert _metadata(r.json()["queue_id"])[categories.UVVIS] is True

    def test_an_unflagged_submission_carries_no_category_keys(self, api):
        client, key = api
        r = client.post("/api/submit", headers=key, json={"smiles": "c1ccccc1", "project": "p"})
        assert r.status_code == 200
        meta = _metadata(r.json()["queue_id"])
        # request_singlepoint_nbo is always present (False by default),
        # unrelated to category snapshots -- see _new_entrypoint.
        assert not set(meta) & (set(categories.CATEGORIES) - {categories.NBO})
        assert meta[categories.NBO] is False

    def test_esd_is_accepted(self, api):
        client, key = api
        r = client.post("/api/submit", headers=key,
                        json={"smiles": "c1ccccc1", "project": "p", "request_esd": True, "orca_version": "6.1"})
        assert r.status_code == 200, r.text

    def test_ir_follows_the_chosen_optimisation_header(self, api):
        client, key = api
        ok = client.post("/api/submit", headers=key,
                         json={"smiles": "c1ccccc1", "project": "p", "request_spec_ir": True})
        assert ok.status_code == 200  # the default optimisation header has Freq
        _stored("!B3LYP def2-SVP Opt\n")
        bad = client.post("/api/submit", headers=key, json={
            "smiles": "c1ccncc1", "project": "p", "request_spec_ir": True,
            "header_optimization": "!B3LYP def2-SVP Opt\n",
        })
        assert bad.status_code == 400 and "Freq" in bad.json()["detail"]

    def test_categories_are_refused_for_an_existing_molecule(self, api):
        client, key = api
        r = client.post("/api/submit", headers=key,
                        json={"smiles": "OCC", "project": "p", "request_spec_uvvis": True})
        assert r.status_code == 400
        assert "already exists" in r.json()["detail"]

    def test_esd_ht_alone_is_a_400(self, api):
        client, key = api
        r = client.post("/api/submit", headers=key,
                        json={"smiles": "c1ccccc1", "project": "p", "request_esd_ht": True})
        assert r.status_code == 400
        assert "request_esd" in r.json()["detail"]


class TestBatch:
    def test_rejections_are_per_smiles(self, api):
        client, key = api
        r = client.post("/api/submit-batch", headers=key, json={
            "smiles_list": ["c1ccccc1", "CCO"], "project": "p", "request_spec_uvvis": True,
        })
        assert r.status_code == 200
        body = r.json()
        assert [q["smiles"] for q in body["queued"]] == ["c1ccccc1"]
        assert body["rejected"][0]["smiles"] == "CCO"
        assert "already exists" in body["rejected"][0]["detail"]
        assert body["rejected"][0]["code"] == "conflict"  # as the service, MCP and CLI rows carry it

    def test_a_queued_molecule_conflicts_like_a_stored_one(self, api):
        client, key = api
        first = client.post("/api/submit", headers=key, json={"smiles": "CCCO", "project": "p"})
        assert first.status_code == 200, first.text
        r = client.post("/api/submit-batch", headers=key, json={
            "smiles_list": ["OCCC", "c1ccccc1"], "project": "p", "request_spec_uvvis": True,
        })
        assert r.status_code == 200
        body = r.json()
        assert [q["smiles"] for q in body["queued"]] == ["c1ccccc1"]
        assert f"entrypoint {first.json()['queue_id']}" in body["rejected"][0]["detail"]
        assert "UV/Vis" in body["rejected"][0]["detail"]
        single = client.post("/api/submit", headers=key,
                             json={"smiles": "OCCC", "project": "p", "request_spec_uvvis": True})
        assert single.status_code == 400 and single.json()["code"] == "conflict"

    def test_the_queue_is_canonicalized_once_per_request(self, api, monkeypatch):
        from autodft.engine import entrypoint_processor

        client, key = api
        queued = ["CCCO", "CCCN", "CCCC", "CCCCl", "CCCF"]
        r = client.post("/api/submit-batch", headers=key, json={"smiles_list": queued, "project": "p"})
        assert len(r.json()["queued"]) == 5
        real, calls = entrypoint_processor.canonicalize_smiles, []
        monkeypatch.setattr(entrypoint_processor, "canonicalize_smiles", lambda s: calls.append(s) or real(s))
        batch = ["c1ccccc1", "c1ccncc1", "c1ccoc1", "OCCC"]
        r = client.post("/api/submit-batch", headers=key, json={
            "smiles_list": batch, "project": "p", "request_spec_uvvis": True})
        assert [x["smiles"] for x in r.json()["rejected"]] == ["OCCC"]
        assert sorted(calls) == sorted(queued)  # each queued row once, not once per submitted SMILES

    def test_the_same_request_while_queued_is_accepted(self, api):
        client, key = api
        for _ in range(2):
            r = client.post("/api/submit", headers=key,
                            json={"smiles": "CCCO", "project": "p", "request_spec_uvvis": True})
            assert r.status_code == 200, r.text

    def test_the_loop_does_not_hold_the_write_lock(self, api, tmp_path, monkeypatch):
        import sqlite3

        client, key = api
        original, seen = categories.existing_conflict, []

        def probe(*args, **kwargs):
            result = original(*args, **kwargs)
            other = sqlite3.connect(tmp_path / "autodft.db", timeout=0, isolation_level=None)
            try:
                other.execute("BEGIN IMMEDIATE")
                other.execute("ROLLBACK")
                seen.append("free")
            except sqlite3.OperationalError as exc:
                seen.append(str(exc))
            finally:
                other.close()
            return result

        monkeypatch.setattr(categories, "existing_conflict", probe)
        smiles = ["C" * n for n in range(1, 51)]
        r = client.post("/api/submit-batch", headers=key, json={"smiles_list": smiles, "project": "p"})
        assert r.status_code == 200, r.text
        assert seen == ["free"] * 50
        assert [q["smiles"] for q in r.json()["queued"]] == smiles
        with get_session() as session:
            rows = session.exec(select(CalculationEntrypoint).order_by(CalculationEntrypoint.id)).all()
        assert [(e.id, e.smiles) for e in rows] == [(q["queue_id"], q["smiles"]) for q in r.json()["queued"]]


class TestUvvisOptions:
    def test_options_are_recorded_with_the_category(self, api):
        client, key = api
        r = client.post("/api/submit", headers=key, json={
            "smiles": "c1ccccc1", "project": "p", "request_spec_uvvis": True,
            "uvvis_nroots": 30, "uvvis_tda": True,
        })
        assert r.status_code == 200, r.text
        meta = _metadata(r.json()["queue_id"])
        assert (meta["uvvis_nroots"], meta["uvvis_tda"]) == (30, True)

    def test_options_without_the_category_are_not_recorded(self, api):
        client, key = api
        r = client.post("/api/submit", headers=key,
                        json={"smiles": "c1ccccc1", "project": "p", "uvvis_nroots": 30})
        assert r.status_code == 200
        assert "uvvis_nroots" not in _metadata(r.json()["queue_id"])

    def test_out_of_range_nroots_is_a_400(self, api):
        client, key = api
        r = client.post("/api/submit", headers=key, json={
            "smiles": "c1ccccc1", "project": "p", "request_spec_uvvis": True, "uvvis_nroots": 0,
        })
        assert r.status_code == 400 and "uvvis_nroots" in r.json()["detail"]

    def test_a_stale_option_never_blocks_an_unflagged_submission(self, api):
        # The dashboard keeps the field's last value after UV/Vis is unticked.
        client, key = api
        r = client.post("/api/submit", headers=key, json={
            "smiles": "c1ccccc1", "project": "p", "request_spec_uvvis": False, "uvvis_nroots": 150,
        })
        assert r.status_code == 200, r.text
        assert "uvvis_nroots" not in _metadata(r.json()["queue_id"])


class TestDensityOptions:
    def test_options_are_recorded_with_the_category(self, api):
        client, key = api
        r = client.post("/api/submit", headers=key, json={
            "smiles": "c1ccccc1", "project": "p", "request_densities": True,
            "density_grid": 50, "density_eldens_file": "e.cube", "density_spindens_file": "s.cube",
        })
        assert r.status_code == 200, r.text
        meta = _metadata(r.json()["queue_id"])
        assert meta[categories.DENSITIES] is True
        assert (meta["density_grid"], meta["density_eldens_file"], meta["density_spindens_file"]) \
            == (50, "e.cube", "s.cube")

    def test_options_without_the_category_are_not_recorded(self, api):
        client, key = api
        r = client.post("/api/submit", headers=key,
                        json={"smiles": "c1ccccc1", "project": "p", "density_grid": 50})
        assert r.status_code == 200
        assert "density_grid" not in _metadata(r.json()["queue_id"])

    def test_out_of_range_grid_is_a_400(self, api):
        client, key = api
        r = client.post("/api/submit", headers=key, json={
            "smiles": "c1ccccc1", "project": "p", "request_densities": True, "density_grid": 5,
        })
        assert r.status_code == 400 and "density_grid" in r.json()["detail"]

    def test_a_plots_block_in_the_singlepoint_header_is_a_400(self, api):
        client, key = api
        _stored("!B3LYP\n%plots dim1 40 end\n")
        r = client.post("/api/submit", headers=key, json={
            "smiles": "c1ccccc1", "project": "p", "request_densities": True,
            "header_singlepoint": "!B3LYP\n%plots dim1 40 end\n",
        })
        assert r.status_code == 400 and "%plots" in r.json()["detail"]


class TestNboOptions:
    def test_keywords_are_recorded_with_the_category(self, api_with_nbo):
        client, key = api_with_nbo
        r = client.post("/api/submit", headers=key, json={
            "smiles": "c1ccccc1", "project": "p", "request_singlepoint_nbo": True,
            "nbo_keywords": "BNDIDX",
        })
        assert r.status_code == 200, r.text
        meta = _metadata(r.json()["queue_id"])
        assert meta[categories.NBO] is True
        assert meta["nbo_keywords"] == "BNDIDX"

    def test_keywords_without_the_category_are_not_recorded(self, api_with_nbo):
        client, key = api_with_nbo
        r = client.post("/api/submit", headers=key,
                        json={"smiles": "c1ccccc1", "project": "p", "nbo_keywords": "BNDIDX"})
        assert r.status_code == 200
        assert "nbo_keywords" not in _metadata(r.json()["queue_id"])

    def test_bad_keywords_are_a_400(self, api_with_nbo):
        client, key = api_with_nbo
        r = client.post("/api/submit", headers=key, json={
            "smiles": "c1ccccc1", "project": "p", "request_singlepoint_nbo": True,
            "nbo_keywords": "$NBO",
        })
        assert r.status_code == 400 and "nbo_keywords" in r.json()["detail"]


class TestNboAvailability:
    def test_nbo_without_an_executable_is_a_400(self, api):
        client, key = api
        r = client.post("/api/submit", headers=key,
                        json={"smiles": "c1ccccc1", "project": "p", "request_singlepoint_nbo": True})
        assert r.status_code == 400
        assert "nbo_exe" in r.json()["detail"]

    def test_nbo_with_a_configured_executable_is_accepted(self, api_with_nbo):
        client, key = api_with_nbo
        r = client.post("/api/submit", headers=key,
                        json={"smiles": "c1ccccc1", "project": "p", "request_singlepoint_nbo": True})
        assert r.status_code == 200, r.text

    def test_batch_nbo_without_an_executable_is_a_400(self, api):
        client, key = api
        r = client.post("/api/submit-batch", headers=key, json={
            "smiles_list": ["c1ccccc1"], "project": "p", "request_singlepoint_nbo": True,
        })
        assert r.status_code == 400
        assert "nbo_exe" in r.json()["detail"]

    def test_an_invalid_smiles_wins_over_nbo_but_a_batch_refuses_nbo_first(self, api):
        client, key = api
        body = {"project": "p", "request_singlepoint_nbo": True}
        r = client.post("/api/submit", headers=key, json={"smiles": "C1CC", **body})
        assert r.status_code == 400 and "nbo_exe" not in r.json()["detail"]
        r = client.post("/api/submit-batch", headers=key, json={"smiles_list": ["C1CC"], **body})
        assert r.status_code == 400 and "nbo_exe" in r.json()["detail"]

    def test_batch_nbo_with_a_configured_executable_is_accepted(self, api_with_nbo):
        client, key = api_with_nbo
        r = client.post("/api/submit-batch", headers=key, json={
            "smiles_list": ["c1ccccc1"], "project": "p", "request_singlepoint_nbo": True,
        })
        assert r.status_code == 200, r.text
        assert r.json()["counts"]["queued"] == 1


class TestPhotophysicsEndpoint:
    def test_owner_reads_it(self, api):
        client, key = api
        r = client.get("/api/projects/nho:p/photophysics", headers=key)
        assert r.status_code == 200
        assert r.json()["project"] == "nho/p"
        assert r.json()["molecules"] == []  # the fixture molecule has no categories

    def test_someone_else_gets_404(self, api, tmp_path):
        client, _ = api
        with get_session() as session:
            _, other_key = accounts.create_user(session, "other")
        r = client.get("/api/projects/nho:p/photophysics",
                       headers={"X-AutoDFT-API-Key": other_key})
        assert r.status_code == 404

    def test_molecules_detail_reports_the_uvvis_slot(self, api):
        from autodft.models import ComputationHeader, ComputationTask, MoleculeState, TaskStatus, TaskType

        client, key = api
        with get_session() as session:
            mol = session.exec(select(Molecule).where(Molecule.project_name == "nho/p")).first()
            state = MoleculeState(molecule_id=mol.id, description="S0", multiplicity=1, charge=0)
            session.add(state)
            session.commit()
            header_id = session.exec(select(ComputationHeader.id)).first()
            opt = ComputationTask(task_type=TaskType.optimization, status=TaskStatus.successful,
                                  state_id=state.id, header_id=header_id)
            session.add(opt)
            session.commit()
            session.add(ComputationTask(task_type=TaskType.singlepoint_uvvis,
                                        status=TaskStatus.pending, state_id=state.id,
                                        header_id=header_id, depends_on_task_id=opt.id))
            session.commit()
        r = client.get("/api/projects/nho:p/molecules-detail", headers=key)
        conformer = r.json()["molecules"][0]["states"][0]["conformers"][0]
        assert conformer["singlepoint_uvvis"] == "pending"

    def test_molecule_id_is_passed_through(self, api, monkeypatch):
        from autodft.analysis import spectroscopy

        seen = {}
        monkeypatch.setattr(spectroscopy, "analyze_spectra",
                            lambda name, molecule_id=None, settings=None: seen.update(
                                name=name, molecule_id=molecule_id) or {"molecules": []})
        client, key = api
        r = client.get("/api/projects/nho:p/photophysics?molecule_id=7", headers=key)
        assert r.status_code == 200
        assert seen == {"name": "nho/p", "molecule_id": 7}

    def test_molecules_detail_reports_the_nmr_slot(self, api):
        from autodft.models import ComputationHeader, ComputationTask, MoleculeState, TaskStatus, TaskType

        client, key = api
        with get_session() as session:
            mol = session.exec(select(Molecule).where(Molecule.project_name == "nho/p")).first()
            state = MoleculeState(molecule_id=mol.id, description="S0", multiplicity=1, charge=0)
            session.add(state)
            session.commit()
            header_id = session.exec(select(ComputationHeader.id)).first()
            opt = ComputationTask(task_type=TaskType.optimization, status=TaskStatus.successful,
                                  state_id=state.id, header_id=header_id)
            session.add(opt)
            session.commit()
            session.add(ComputationTask(task_type=TaskType.singlepoint_nmr, status=TaskStatus.failed,
                                        state_id=state.id, header_id=header_id, depends_on_task_id=opt.id))
            session.commit()
        conformer = client.get("/api/projects/nho:p/molecules-detail", headers=key).json()[
            "molecules"][0]["states"][0]["conformers"][0]
        assert conformer["singlepoint_nmr"] == "failed"

    def test_molecules_detail_reports_one_esd_slot(self, api):
        from autodft.models import ComputationHeader, ComputationTask, MoleculeState, TaskStatus, TaskType

        client, key = api
        with get_session() as session:
            mol = session.exec(select(Molecule).where(Molecule.project_name == "nho/p")).first()
            state = MoleculeState(molecule_id=mol.id, description="S1", multiplicity=1, charge=0)
            session.add(state)
            session.commit()
            header_id = session.exec(select(ComputationHeader.id)).first()
            opt = ComputationTask(task_type=TaskType.optimization, status=TaskStatus.successful,
                                  state_id=state.id, header_id=header_id)
            session.add(opt)
            session.commit()
            for task_type, status in ((TaskType.singlepoint_soc, TaskStatus.successful),
                                      (TaskType.esd_isc, TaskStatus.pending),
                                      (TaskType.esd_ic, TaskStatus.failed)):
                session.add(ComputationTask(task_type=task_type, status=status, state_id=state.id,
                                            header_id=header_id, depends_on_task_id=opt.id))
            session.commit()
        r = client.get("/api/projects/nho:p/molecules-detail", headers=key)
        [s1] = [s for s in r.json()["molecules"][0]["states"] if s["description"] == "S1"]
        assert s1["conformers"][0]["esd"] == "failed"

    def test_molecules_detail_carries_a_stored_bond_check(self, api):
        from autodft.extraction import results
        from autodft.models import (
            ComputationHeader, ComputationJob, ComputationTask, MoleculeState, TaskStatus, TaskType,
        )
        from autodft.models.result import JobResult

        client, key = api
        broken = {"ok": False, "lost": True, "fragments": 2, "detail": "dissociated: 2 fragments (C2H5 + H)"}
        with get_session() as session:
            mol = session.exec(select(Molecule).where(Molecule.project_name == "nho/p")).first()
            state = MoleculeState(molecule_id=mol.id, description="T1", multiplicity=3, charge=0)
            session.add(state)
            session.commit()
            header_id = session.exec(select(ComputationHeader.id)).first()
            opts = [ComputationTask(task_type=TaskType.optimization, status=TaskStatus.successful,
                                    state_id=state.id, header_id=header_id) for _ in range(2)]
            session.add_all(opts)
            session.commit()
            job = ComputationJob(task_id=opts[0].id, attempt=1, job_path="/jobs/1", success=True)
            session.add(job)
            session.commit()
            session.add(JobResult(job_id=job.id, task_id=opts[0].id, job_path=job.job_path,
                                  parser_version=results.PARSER_VERSION,
                                  data_json=json.dumps({"connectivity": broken})))
            session.commit()
            mol_id = mol.id
        r = client.get("/api/projects/nho:p/molecules-detail", headers=key)
        [t1] = [s for s in r.json()["molecules"][0]["states"] if s["description"] == "T1"]
        assert t1["conformers"][0]["connectivity"] == broken
        assert "connectivity" not in t1["conformers"][1]

        detail = client.get(f"/api/molecules/{mol_id}", headers=key).json()
        [t1] = [s for s in detail["states"] if s["description"] == "T1"]
        assert [t.get("connectivity") for t in t1["tasks"]] == [broken, None]
