"""Each tick logs its duration and each step's, once, at INFO."""

from __future__ import annotations

import logging

from tests.fakes import fake_cluster


def test_a_tick_logs_its_step_times_once(tmp_path, caplog):
    with fake_cluster(tmp_path) as (worker, _, _):
        with caplog.at_level(logging.INFO, logger="autodft.engine.pipeline"):
            worker.tick()
    lines = [r.getMessage() for r in caplog.records if r.name == "autodft.engine.pipeline"]
    assert len(lines) == 1 and lines[0].startswith("Tick ")
    assert [part.split()[0] for part in lines[0].split(": ", 1)[1].split(", ")] == [
        "1", "2", "3", "4", "4b", "4c", "4d", "5", "6a", "6b", "7"]
