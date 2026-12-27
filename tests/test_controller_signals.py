"""autodft run stops on the first SIGINT or SIGTERM, even after RDKit replaced the SIGINT handler."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

# A controller whose tick only embeds with RDKit (which takes over SIGINT), so it cannot submit anything.
_CONTROLLER = """
import sys
from rdkit import Chem
from rdkit.Chem import AllChem
from autodft.engine import pipeline

def tick(self):
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, AllChem.ETKDG())
    mol.HasSubstructMatch(Chem.MolFromSmarts("[OX2H]"))
    print("ticked", flush=True)

pipeline.PipelineWorker.tick = tick
from autodft.cli.main import app
app(["run", "--config", sys.argv[1], "--scheduler", "local"])
"""


@pytest.fixture()
def controller(tmp_path):
    data = tmp_path / "data"
    config = tmp_path / "site.toml"
    config.write_text(
        f'[storage]\ndata_path = "{data}"\n[pipeline]\nloop_interval_seconds = 60\n[api]\nenabled = false\n'
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("AUTODFT_")}
    env.update(PYTHONPATH=str(REPO), AUTODFT_DATA_PATH=str(data))
    proc = subprocess.Popen(
        [sys.executable, "-c", _CONTROLLER, str(config)], cwd=tmp_path, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    yield proc, data
    if proc.poll() is None:
        proc.kill()
        proc.wait()


def _wait_for_tick(proc) -> None:
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if "ticked" in line:
            return
        if not line and proc.poll() is not None:
            break
    pytest.fail(f"controller never ticked (exit {proc.poll()})")


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_one_signal_during_the_sleep_stops_the_controller_and_removes_its_lock(controller, sig):
    proc, data = controller
    _wait_for_tick(proc)
    assert (data / "controller.lock").exists()
    proc.send_signal(sig)
    try:
        out, _ = proc.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        pytest.fail(f"still running 20 s after {sig.name}")
    assert proc.returncode == 0, out
    assert "Shutting down" in out
    assert not (data / "controller.lock").exists()
