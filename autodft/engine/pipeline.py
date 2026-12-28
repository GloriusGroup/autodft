"""Main pipeline worker -- the forever loop that drives the DFT pipeline.

Instantiate :class:`PipelineWorker` with a :class:`Settings` and a
:class:`Scheduler`, then call :meth:`run_forever` (or :meth:`tick` for
a single cycle, useful in tests).
"""

from __future__ import annotations

import logging
import signal
import threading
import time
from typing import Collection

from autodft.config import Settings
from autodft.db import get_session
from autodft.engine.entrypoint_processor import process_next_entrypoint
from autodft.engine.photophysics import advance_photophysics
from autodft.engine.s0_seed import advance_s0_seeds
from autodft.engine.scheduler import Scheduler
from autodft.engine.state_machine import (
    UNSENT,
    create_retry_jobs,
    process_finished_jobs,
    start_followup_tasks,
    start_new_tasks,
    submit_pending_jobs,
    update_running_jobs,
    update_task_statuses,
)
from autodft.engine.transition_states import advance_transition_states
from autodft.engine import circuit_breaker
from autodft.qm.orca.parser import OrcaParser

logger = logging.getLogger(__name__)

_STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)


class PipelineWorker:
    """Orchestrates the eight-step pipeline cycle.

    Args:
        settings: Application configuration.
        scheduler: Job scheduler implementation (SLURM or Local).
        qm_engine: Quantum-mechanics engine that checks job outputs.
    """

    def __init__(
        self,
        settings: Settings,
        scheduler: Scheduler,
        qm_engine: OrcaParser,
    ) -> None:
        self.settings = settings
        self.scheduler = scheduler
        self.qm_engine = qm_engine
        # Set by the first SIGINT/SIGTERM under run_forever.
        self.stop = threading.Event()
        self._signals_armed = False
        # Seconds per step label of the current tick, logged once at its end.
        self._timings: dict[str, float] = {}

    def run_forever(self) -> None:
        """Tick, then wait the configured interval, until a SIGINT/SIGTERM or ``KeyboardInterrupt``."""
        logger.info(
            "Pipeline worker starting (interval=%ds)",
            self.settings.pipeline.loop_interval_seconds,
        )
        previous = {sig: signal.getsignal(sig) for sig in _STOP_SIGNALS}
        self._signals_armed = True
        try:
            while not self.stop.is_set():
                try:
                    self.tick()
                except KeyboardInterrupt:
                    logger.info("Pipeline worker interrupted -- shutting down")
                    break
                except Exception:
                    logger.exception("Error in pipeline tick")
                self._wait(self.settings.pipeline.loop_interval_seconds)
        finally:
            self._signals_armed = False
            for sig, handler in previous.items():
                signal.signal(sig, handler)

    def _arm_stop_signals(self) -> None:
        """(Re)install the SIGINT/SIGTERM handlers; RDKit embedding or matching leaves its own SIGINT handler."""
        if self._signals_armed:
            for sig in _STOP_SIGNALS:
                signal.signal(sig, self._on_stop_signal)

    def _on_stop_signal(self, signum, frame) -> None:  # noqa: ANN001
        """The first signal stops after the current step, a second one at once."""
        if self.stop.is_set():
            raise KeyboardInterrupt
        logger.info("%s received; stopping after the current step", signal.Signals(signum).name)
        self.stop.set()

    def _wait(self, seconds: float) -> None:
        """Sleep *seconds* in slices of at most one, re-arming the handlers, until a stop."""
        deadline = time.monotonic() + seconds
        while not self.stop.is_set():
            self._arm_stop_signals()
            left = deadline - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(left, 1.0))

    def _run_step(self, session, label: str, fn):
        """Run one pipeline step, commit it, and contain its failures; *fn*'s result, or False if it raised or stopped.

        Each step commits on its own so that one raising job cannot discard the rest of the tick's progress.
        """
        self._arm_stop_signals()
        if self.stop.is_set():
            return False
        logger.debug("Step: %s", label)
        start = time.perf_counter()
        try:
            result = fn()
            session.commit()
            return result
        except Exception:  # noqa: BLE001 - one bad step must not stop the rest
            logger.exception("Pipeline step %r failed; rolling it back and continuing", label)
            session.rollback()
            return False
        finally:
            step = label.split(":")[0]
            self._timings[step] = self._timings.get(step, 0.0) + time.perf_counter() - start

    def tick(self) -> None:
        """Execute one complete pipeline cycle.

        Steps are committed individually and are isolated from each other:
        a failure in one step is logged and rolled back, and the remaining
        steps still run.
        """
        logger.debug("--- Pipeline tick start ---")
        self._timings = {}
        start = time.perf_counter()

        with get_session() as session:
            self._run_step(session, "1: update running job statuses",
                           lambda: update_running_jobs(session, self.scheduler))

            self._run_step(session, "2: process finished jobs",
                           lambda: process_finished_jobs(
                               session, self.qm_engine, self.settings.pipeline.max_attempts))

            self._run_step(session, "3: update task statuses",
                           lambda: update_task_statuses(
                               session, max_attempts=self.settings.pipeline.max_attempts))

            self._run_step(session, "4: start follow-up tasks",
                           lambda: start_followup_tasks(session, self.settings))

            self._run_step(session, "4b: advance photophysics",
                           lambda: advance_photophysics(session, self.settings))

            self._run_step(session, "4c: start work from S0*",
                           lambda: advance_s0_seeds(session))

            self._run_step(session, "4d: advance transition states",
                           lambda: advance_transition_states(session, self.settings))

            # An owner whose campaign is failing systematically gets no new
            # jobs and no expansion. Their submitted work keeps running; other
            # owners carry on.
            blocked = set(circuit_breaker.check(session, self.settings))
            for owner in sorted(blocked):
                logger.critical(
                    "Circuit breaker active for %s -- not creating or submitting their jobs", owner,
                )

            # Step 5: expand queued entrypoints. Each entrypoint commits
            # separately -- process_next_entrypoint() rolls the session back
            # when a SMILES can't be expanded, and without a commit per item
            # that rollback also discarded every entrypoint expanded before it
            # in the same tick (including their time_started marks, so they
            # were re-processed indefinitely).
            # Expansion is gated on the database, not on squeue. The REST API
            # accepts every submission the moment it arrives and parks it in
            # calculation_entrypoints; that table is the buffer, so a campaign
            # of any size can be handed over in one go without the submitting
            # script blocking. What we bound here is how much of that buffer
            # gets materialised into jobs and ORCA input directories ahead of
            # the queue, so the on-disk tree grows with what SLURM can
            # actually absorb.
            max_backlog = self.settings.pipeline.max_unsubmitted_jobs
            for _ in range(self.settings.pipeline.max_simultaneous_entrypoints):
                # Re-counted per entrypoint: one expansion adds a task per
                # requested state, so a single tick can cross the ceiling.
                backlog = self._unsubmitted_job_count(session, blocked)
                if max_backlog and backlog >= max_backlog:
                    logger.debug(
                        "%d job(s) awaiting submission (max %d); pausing entrypoint expansion",
                        backlog,
                        max_backlog,
                    )
                    break
                # False once the queue is drained, or when the step raised.
                if not self._run_step(session, "5: process next entrypoint",
                                      lambda: process_next_entrypoint(session, self.settings, blocked)):
                    break

            self._run_step(session, "6a: create retry jobs",
                           lambda: create_retry_jobs(session, self.settings, True, blocked))
            self._run_step(session, "6b: start new tasks",
                           lambda: start_new_tasks(session, self.settings, True, blocked))

            self._run_step(session, "7: submit pending jobs",
                           lambda: submit_pending_jobs(session, self.scheduler, self.settings, blocked))

        logger.debug("--- Pipeline tick complete ---")
        elapsed = time.perf_counter() - start
        # INFO only for a tick that takes a tenth of the loop interval or more.
        level = logging.INFO if elapsed >= 0.1 * self.settings.pipeline.loop_interval_seconds else logging.DEBUG
        logger.log(level, "Tick %.2f s: %s", elapsed,
                   ", ".join(f"{step} {seconds:.2f}" for step, seconds in self._timings.items()))

    @staticmethod
    def _unsubmitted_job_count(session, blocked_owners: Collection[str] = ()) -> int:
        """Work that exists in the database but has not reached SLURM.

        Counts jobs created but not yet submitted, plus tasks that have not
        been turned into a job yet -- both become queue pressure within a
        tick or two, so both have to hold expansion back. An owner whose
        breaker tripped is left out, so their stalled backlog cannot hold
        back everyone else's expansion.
        """
        from sqlalchemy import func
        from sqlmodel import col, select

        from autodft.models.enums import TaskStatus
        from autodft.models.job import ComputationJob
        from autodft.models.molecule import Molecule
        from autodft.models.state import MoleculeState
        from autodft.models.task import ComputationTask

        unblocked = [circuit_breaker.not_owned_by(session, blocked_owners)] if blocked_owners else []
        # Archived molecules' leftovers never run, so they hold nothing back.
        jobs = session.exec(
            select(func.count()).select_from(ComputationJob)
            .join(ComputationTask, col(ComputationTask.id) == col(ComputationJob.task_id))
            .join(MoleculeState, col(MoleculeState.id) == col(ComputationTask.state_id))
            .join(Molecule, col(Molecule.id) == col(MoleculeState.molecule_id))
            .where(
                *UNSENT,
                col(Molecule.archived).is_(False),
                *unblocked,
            )
        ).one()
        tasks = session.exec(
            select(func.count()).select_from(ComputationTask)
            .join(MoleculeState, col(MoleculeState.id) == col(ComputationTask.state_id))
            .join(Molecule, col(Molecule.id) == col(MoleculeState.molecule_id))
            .where(
                ComputationTask.status == TaskStatus.created,
                col(Molecule.archived).is_(False),
                *unblocked,
            )
        ).one()
        return int(jobs) + int(tasks)
