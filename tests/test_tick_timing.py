"""Each tick logs its duration and each step's once: at INFO when slow against the loop interval, else DEBUG."""

from __future__ import annotations

import logging

import pytest

from tests.fakes import fake_cluster


@pytest.mark.parametrize("interval,level", [(0, logging.INFO), (10**6, logging.DEBUG)])
def test_a_tick_logs_its_step_times_once(tmp_path, caplog, interval, level):
    with fake_cluster(tmp_path) as (worker, _, settings):
        settings.pipeline.loop_interval_seconds = interval
        with caplog.at_level(logging.DEBUG, logger="autodft.engine.pipeline"):
            worker.tick()
    [record] = [r for r in caplog.records if r.name == "autodft.engine.pipeline" and r.getMessage().startswith("Tick ")]
    assert record.levelno == level
    assert [part.split()[0] for part in record.getMessage().split(": ", 1)[1].split(", ")] == [
        "1", "2", "3", "4", "4b", "4c", "4d", "5", "6a", "6b", "7"]
