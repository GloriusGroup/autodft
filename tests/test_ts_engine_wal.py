"""Step 4d on a file-backed WAL database: slow work before the write lock, waiting for another writer."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time

import pytest
from sqlalchemy import create_engine, event
from sqlmodel import SQLModel

from autodft.analysis import transition_states as tsr
from autodft.engine import transition_states as ts
from autodft.ts import endpoints
from tests.test_ts_engine import _create, _fail_task, _sn2, _tasks, _tick, project  # noqa: F401


@pytest.fixture()
def engine(tmp_path):
    """A file-backed SQLite database with the controller's pragmas (db.get_engine)."""
    eng = create_engine(f"sqlite:///{tmp_path}/autodft.db", connect_args={"check_same_thread": False})

    @event.listens_for(eng, "connect")
    def _pragmas(dbapi_conn, _record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.close()

    SQLModel.metadata.create_all(eng)
    eng.path = f"{tmp_path}/autodft.db"
    yield eng
    eng.dispose()


def _api_write(path: str) -> sqlite3.Connection:
    api = sqlite3.connect(path, timeout=5, check_same_thread=False)
    api.execute("create table if not exists api_touch(x)")
    api.execute("insert into api_touch values (1)")
    return api


def test_a_commit_by_another_connection_mid_tick_does_not_fail_the_step(session, project, engine, monkeypatch):
    reaction = _create(session, [project("hcn")], [project("hnc")])
    prepare = ts._prepare

    def prepare_then_api_commits(*args):
        out = prepare(*args)
        api = _api_write(engine.path)
        api.commit()
        api.close()
        return out

    monkeypatch.setattr(ts, "_prepare", prepare_then_api_commits)
    _tick(session)
    assert reaction.stage == "neb" and len(_tasks(session, reaction, "neb")) == 1


def test_the_step_waits_for_another_writer(session, project, engine, monkeypatch):
    reaction = _create(session, [project("hcn")], [project("hnc")])
    begin = ts._begin_immediate

    def api_holds_the_lock(session_):
        api = _api_write(engine.path)  # holds the write lock until it commits
        threading.Timer(0.3, lambda: (api.commit(), api.close())).start()
        start = time.perf_counter()
        begin(session_)
        assert time.perf_counter() - start >= 0.25

    monkeypatch.setattr(ts, "_begin_immediate", api_holds_the_lock)
    _tick(session)
    assert reaction.stage == "neb"


def test_endpoint_builds_run_before_the_write_lock_and_the_lock_is_short(session, project, engine, monkeypatch,
                                                                        caplog, tmp_path):
    build, collect = endpoints.build, tsr.collect
    under_lock, collected = [], []

    def watched(*args, **kwargs):
        under_lock.append(session.connection().connection.dbapi_connection.in_transaction)
        return build(*args, **kwargs)

    def watched_collect(*args, **kwargs):
        collected.append(session.connection().connection.dbapi_connection.in_transaction)
        return collect(*args, **kwargs)

    monkeypatch.setattr(endpoints, "build", watched)
    monkeypatch.setattr(tsr, "collect", watched_collect)
    reaction = _sn2(session, project)
    held = []
    with caplog.at_level(logging.DEBUG, logger=ts.__name__):
        _tick(session)  # map, build and place the 2->2 pair, create the rc task
        [rc] = _tasks(session, reaction, "endpoints")
        _fail_task(session, rc, tmp_path)
        _tick(session)  # gate, rebuild at 3.5 Å, create the retry
        held = [float(r.getMessage().split()[7]) for r in caplog.records if "held the write lock" in r.getMessage()]
    assert len(_tasks(session, reaction, "endpoints")) == 2
    assert under_lock and not any(under_lock)
    assert collected and not any(collected)
    assert len(held) == 2 and max(held) < 0.5, held


def test_a_reaction_deleted_between_the_passes_is_skipped(session, project, engine, monkeypatch):
    hcn, hnc = project("hcn"), project("hnc")
    gone, kept = _create(session, [hcn], [hnc]), _create(session, [hnc], [hcn])
    gone_id, prepare = gone.id, ts._prepare

    def prepare_then_api_deletes(session_, reaction):
        out = prepare(session_, reaction)
        if reaction.id == gone_id:
            api = sqlite3.connect(engine.path, timeout=5)
            api.execute("delete from ts_reactions where id = ?", (gone_id,))
            api.commit()
            api.close()
        return out

    monkeypatch.setattr(ts, "_prepare", prepare_then_api_deletes)
    _tick(session)
    assert kept.stage == "neb" and len(_tasks(session, kept, "neb")) == 1
    assert session.get(ts.TsReaction, gone_id) is None
