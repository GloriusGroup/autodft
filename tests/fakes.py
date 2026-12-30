"""FakeCluster: PipelineWorker.tick() with a stub scheduler and a fake ``orca`` that plays back fixture outputs.

No SLURM and no ORCA: ``submit`` runs the rendered submit.cmd to the end under bash, with the
configured ORCA binary pointing at a script that copies one ``tests/fixtures/orca7`` case
into the working directory and prints its output.out, its energies shifted per state and task type.

Limits: every job has finished before the tick that submitted it ends, so PENDING/RUNNING polling,
batched status queries, throttling and adoption are never exercised (the stub-scheduler tests in
test_engine.py and test_sbatch_idempotence.py cover those); the fake never checks the input's charge,
multiplicity or method against the fixture's; and callers stub the RDKit embedding.
"""

from __future__ import annotations

import shlex
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Union

from autodft.engine.scheduler import LocalScheduler, SubmitResult

ORCA7 = Path(__file__).parent / "fixtures" / "orca7"

# The fixture each task type plays back; all are 2-butanone, CCC(C)=O.
DEFAULT_FIXTURES = {
    "confsearch": "goat_gxtb",
    "optimization": "opt_freq",
    "singlepoint": "sp_reactivity",
    "singlepoint_vert_ox": "vert_ox_stability",
    "singlepoint_vert_red": "vert_ox_stability",
    "singlepoint_vert_spin_change": "vert_ox_stability",
    "singlepoint_uvvis": "uvvis",
    "singlepoint_nmr": "nmr",
    "singlepoint_soc": "soc",
}
# The optimised geometry of opt_freq, as the embedder would give it.
BUTANONE_XYZ = """13

C 1.961680 -0.131341 0.379109
C 0.637472 -0.379133 -0.300363
O 0.540231 -1.121013 -1.256578
C -0.563206 0.345150 0.271356
C -1.866786 0.048809 -0.450578
H 1.900534 -0.423213 1.438788
H 2.202527 0.942523 0.353064
H 2.755391 -0.702455 -0.118715
H -0.329421 1.424230 0.257269
H -0.624434 0.082407 1.341976
H -2.699890 0.602107 0.006410
H -1.806937 0.335911 -1.510832
H -2.107159 -1.023982 -0.410908
"""

_FAKE_ORCA = """#!/bin/bash
# Fake ORCA: the fixture's files but the inputs, a stub of each %plots cube, and its output.out
# on stdout with every FINAL SINGLE POINT ENERGY shifted by $FAKE_ORCA_SHIFT.
for f in "$FAKE_ORCA_FIXTURE"/*; do
    case "$(basename "$f")" in input.inp|input.xyz|output.out) ;; *) cp "$f" . ;; esac
done
grep -o '"[^"]*\\.cube"' input.inp | tr -d '"' | while read -r cube; do echo "fake cube" > "$cube"; done
awk -v d="$FAKE_ORCA_SHIFT" 'd != 0 && /FINAL SINGLE POINT ENERGY/ {
    printf "FINAL SINGLE POINT ENERGY %21.12f\\n", $NF + d; next} {print}' "$FAKE_ORCA_FIXTURE"/output.out
"""


_STATES = ("S0", "T1", "ox", "red")


def energy_shift(state: str, task_type: str) -> float:
    """A job's energy shift (Eh), so no two states or task types read alike: 0.1 per state, 0.001 per type."""
    states = _STATES.index(state) if state in _STATES else len(_STATES)
    types = list(DEFAULT_FIXTURES).index(task_type) if task_type in DEFAULT_FIXTURES else len(DEFAULT_FIXTURES)
    return round(0.1 * states + 0.001 * types, 6)


Fixture = Union[str, Path]


class FakeCluster(LocalScheduler):
    """A LocalScheduler whose jobs have finished by the time ``submit`` returns.

    The fixture of a job is the next one queued with :meth:`play` for its task type (and
    state description), else :data:`DEFAULT_FIXTURES`'s.
    """

    def __init__(self, root: Path) -> None:
        super().__init__()
        self.root = Path(root)
        self.orca = self.root / "fake_bin" / "orca"
        self.orca.parent.mkdir(parents=True, exist_ok=True)
        self.orca.write_text(_FAKE_ORCA)
        self.orca.chmod(0o755)
        self._queued: dict[tuple, list[Fixture]] = defaultdict(list)
        # (job id, task type, state description, fixture name) of every submission, in order.
        self.submitted: list[tuple[str, str, str, str]] = []

    def configure(self, settings) -> None:
        """Point *settings*' ORCA versions at the fake binary, with node scratch under the root."""
        settings.orca.versions = {version: str(self.orca) for version in settings.orca.versions}
        settings.orca.tmp_dir = str(self.root / "scratch")
        (self.root / "scratch").mkdir(exist_ok=True)

    def play(self, task_type: str, *fixtures: Fixture, state: Optional[str] = None) -> None:
        """Queue *fixtures* for the next jobs of *task_type* (of the *state* description only, if given)."""
        self._queued[(task_type, state)].extend(fixtures)

    def _pick(self, task_type: str, state: str) -> Path:
        for key in ((task_type, state), (task_type, None)):
            if self._queued.get(key):
                fixture = self._queued[key].pop(0)
                break
        else:
            fixture = DEFAULT_FIXTURES[task_type]
        path = Path(fixture)
        return path if path.is_absolute() else ORCA7 / fixture

    def submit(self, script_path: Path) -> SubmitResult:
        job_dir = Path(script_path).parent
        # .../state_<id>_<description>/tasks/<task id>_<task type>/job_<job id>
        task_type = job_dir.parent.name.split("_", 1)[1]
        state = job_dir.parent.parent.parent.name.split("_", 2)[2]
        fixture = self._pick(task_type, state)
        # A wrapper outside the job folder hands the fake orca its fixture and shift.
        wrapper = self.root / "fake_jobs" / f"{len(self.submitted) + 1}.sh"
        wrapper.parent.mkdir(exist_ok=True)
        wrapper.write_text(f"export FAKE_ORCA_FIXTURE={shlex.quote(str(fixture))}\n"
                           f"export FAKE_ORCA_SHIFT={energy_shift(state, task_type)}\n"
                           f"cd {shlex.quote(str(job_dir))} && exec bash submit.cmd\n")
        result = super().submit(wrapper)
        if result.success:
            while self.get_status(result.job_id) == "RUNNING":
                time.sleep(0.005)
            self.submitted.append((result.job_id, task_type, state, fixture.name))
        return result


@contextmanager
def fake_cluster(tmp_path: Path):
    """``(worker, cluster, settings)`` on a fresh database in *tmp_path*; the engine is reset on exit."""
    import autodft.config as config
    from autodft.config import Settings, set_active_settings
    from autodft.db import reset_engine
    from autodft.engine import state_machine
    from autodft.engine.pipeline import PipelineWorker
    from autodft.qm.orca.parser import OrcaParser
    from tests.conftest import init_test_db

    settings = Settings()
    settings.storage.data_path = str(tmp_path)
    cluster = FakeCluster(tmp_path)
    cluster.configure(settings)
    previous, grace = config._active_settings, state_machine.OUTPUT_GRACE_SECONDS
    # A fixture's output is complete once copied; ticks take no time, so no NFS grace.
    state_machine.OUTPUT_GRACE_SECONDS = 0
    reset_engine()
    init_test_db(settings)
    set_active_settings(settings)
    try:
        yield PipelineWorker(settings=settings, scheduler=cluster, qm_engine=OrcaParser()), cluster, settings
    finally:
        state_machine.OUTPUT_GRACE_SECONDS = grace
        set_active_settings(previous)
        reset_engine()


def run_until_idle(worker, max_ticks: int = 40) -> int:
    """Tick until a tick changes no task status and no job verdict; the number of ticks run."""
    from sqlmodel import select

    from autodft.db import get_session
    from autodft.models import ComputationJob, ComputationTask

    def snapshot():
        with get_session() as session:
            tasks = session.exec(select(ComputationTask.id, ComputationTask.status)).all()
            jobs = session.exec(select(ComputationJob.id, ComputationJob.success)).all()
            return sorted(tasks), sorted(jobs, key=lambda r: r[0])

    before = snapshot()
    for n in range(1, max_ticks + 1):
        worker.tick()
        after = snapshot()
        if after == before:
            return n
        before = after
    raise AssertionError(f"still changing after {max_ticks} ticks")
