"""A header text is resolved to the row of its slot's kind; a project keeps the ids its states already use."""

from __future__ import annotations

import json

import pytest
from sqlmodel import Session, select

from autodft import categories
from autodft.engine import entrypoint_processor
from autodft.models import ComputationHeader, Molecule, MoleculeState
from tests.test_esd_states import _expand
from tests.test_extend import HEADERS, _error, _finish_s0, _queue

SP = HEADERS["header_singlepoint"]


def _row(session, text, kind):
    row = ComputationHeader(header_text=text, kind=kind)
    session.add(row)
    session.commit()
    return row.id


def _s0(session, smiles):
    molecule = session.exec(select(Molecule).where(Molecule.smiles == smiles)).one()
    return session.exec(select(MoleculeState).where(
        MoleculeState.molecule_id == molecule.id, MoleculeState.description == "S0")).one()


def test_a_header_resolves_to_the_row_of_its_kind(engine, tmp_path, monkeypatch):
    with Session(engine) as session:
        _row(session, SP, "optimization")
        sp = _row(session, SP, "singlepoint")
        _queue(session)
        _expand(session, tmp_path, monkeypatch)
        assert _s0(session, "O=CC=O").singlepoint_header_id == sp


def test_get_or_create_header_prefers_its_kind_then_a_live_row(session):
    opt = _row(session, SP, "optimization")
    sp = _row(session, SP, "singlepoint")
    assert entrypoint_processor.get_or_create_header(session, SP, kind="singlepoint").id == sp
    assert entrypoint_processor.get_or_create_header(session, SP, kind="optimization").id == opt
    assert entrypoint_processor.get_or_create_header(session, SP, kind="confsearch").id == opt
    session.get(ComputationHeader, sp).deleted = True
    session.commit()
    assert entrypoint_processor.get_or_create_header(session, SP, kind="singlepoint", live_first=True).id == opt


def test_a_project_keeps_the_ids_its_states_already_use(engine, tmp_path, monkeypatch):
    with Session(engine) as session:
        opt = _row(session, SP, "optimization")
        _queue(session)  # resolved before the singlepoint row existed, as older rows were
        _expand(session, tmp_path, monkeypatch)
        old = _s0(session, "O=CC=O")
        assert old.singlepoint_header_id == opt
        sp = _row(session, SP, "singlepoint")
        _queue(session, smiles="CC=O")
        _queue(session, smiles="CC=O", project_name="other")
        _expand(session, tmp_path, monkeypatch)
        _expand(session, tmp_path, monkeypatch)
        new = session.exec(select(MoleculeState).join(Molecule).where(
            Molecule.smiles == "CC=O", MoleculeState.description == "S0")).all()
        by_project = {session.get(Molecule, s.molecule_id).project_name: s.singlepoint_header_id for s in new}
        assert by_project == {"t": opt, "other": sp}


def test_extend_finds_an_s0_stored_under_the_other_kind(engine, tmp_path, monkeypatch):
    with Session(engine) as session:
        opt = _row(session, SP, "optimization")
        _queue(session)
        _expand(session, tmp_path, monkeypatch)
        s0, _ = _finish_s0(session, tmp_path)
        _row(session, SP, "singlepoint")
        entry = _queue(session, extend=True, **{categories.UVVIS: True})
        _expand(session, tmp_path, monkeypatch)
        assert _error(session, entry) is None
        session.refresh(s0)
        assert json.loads(s0.metadata_json)[categories.UVVIS] and s0.singlepoint_header_id == opt


def test_a_conflict_is_found_at_the_same_texts_under_other_ids(session):
    opt = _row(session, SP, "optimization")
    _row(session, SP, "singlepoint")
    cs = _row(session, HEADERS["header_confsearch"], "confsearch")
    svp = _row(session, HEADERS["header_optimization"], "optimization")
    molecule = Molecule(smiles="O=CC=O", project_name="t")
    session.add(molecule)
    session.commit()
    session.add(MoleculeState(molecule_id=molecule.id, description="S0", multiplicity=1, charge=0,
                              metadata_json=json.dumps({"advanced": {"singlepoint": {"grid": "DEFGRID2"}}}),
                              confsearch_header_id=cs, optimization_header_id=svp, singlepoint_header_id=opt))
    session.commit()
    texts = (HEADERS["header_confsearch"], HEADERS["header_optimization"], SP)
    reason = categories.existing_conflict(session, "t", "O=CC=O", set(), advanced=None, headers=texts)
    assert reason is not None and "at these headers" in reason


@pytest.mark.parametrize("deleted", ["kind", "project"])
def test_a_users_extend_checks_the_projects_own_header_rows(engine, tmp_path, monkeypatch, deleted):
    from autodft import accounts
    from autodft.engine.entrypoint_processor import EXTEND_DELETED_HEADER

    with Session(engine) as session:
        accounts.create_user(session, "alice")
        opt = _row(session, SP, "optimization")
        _queue(session, project_author="alice")
        _expand(session, tmp_path, monkeypatch)
        _finish_s0(session, tmp_path)
        sp = _row(session, SP, "singlepoint")
        session.get(ComputationHeader, sp if deleted == "kind" else opt).deleted = True
        session.commit()
        entry = _queue(session, extend=True, project_author="alice", **{categories.UVVIS: True})
        _expand(session, tmp_path, monkeypatch)
        error = _error(session, entry)
        if deleted == "kind":
            assert error is None  # the project runs on the live row 5; the deleted 6 is not its header
        else:
            assert EXTEND_DELETED_HEADER in error
