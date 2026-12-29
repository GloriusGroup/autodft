"""Retry strategies for failed ORCA jobs.

Implements a chain-of-responsibility pattern: each :class:`RetryStrategy`
knows when it applies and how to modify the input / submit file contents
to work around a specific failure mode.

The top-level function :func:`apply_retry_strategies` wires the strategies
together for a given task type and failure.
"""

import difflib
import logging
import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from autodft.config import Settings
from autodft.qm.orca import blocks, resources
from autodft.qm.orca.parser import (
    ELECTRON_COUNT, MP2_RESPONSE_MEMORY, NBO_RESULTS, OrcaParser, failed_checks, mp2_response_memory_short,
)
from autodft.qm.orca.resources import MAX_JOB_MEM_MB, slurm_mem
from autodft.qm.orca.ts_parser import (
    NEB_CONVERGENCE, NEB_FLAT, NEB_INTERMEDIATE, TS_MODE, TS_MODE_SOFT, read_ts_json,
)

__all__ = [
    "FailureInfo",
    "RetryStrategy",
    "IncreaseResources",
    "IncreaseMaxIter",
    "TightenConvergence",
    "PerturbImaginaryMode",
    "NebLadder",
    "OptTsLadder",
    "TightenTsOpt",
    "RecoverSinglepointSCF",
    "IncreaseNBOMemory",
    "apply_retry_strategies",
]

logger = logging.getLogger(__name__)

# Fallbacks for [pipeline.retry] / [pipeline.optimization]; build_strategies passes the config's.
DEFAULT_MAX_ITER: int = 1000
DEFAULT_DISPLACEMENT: float = 0.1
INCREASED_TIME: str = "4-00:00:00"

# Ceiling on the %maxcore (MB) an OOM retry escalates to from mem_per_core;
# a job's own higher value is kept, and raised x1.5 on an OOM instead
# (within max_mem_per_job_mb, else MAX_JOB_MEM_MB, per job).
MAX_MAXCORE_MB: int = 2500
# An NMR MP2 response retry: ORCA leaves the response ~83 % of %maxcore, so a
# shortfall of N MB needs N / 0.8 more; capped per rank and per job.
MP2_RESPONSE_USABLE: float = 0.8
MP2_RESPONSE_MAX_MAXCORE_MB: int = 16000
# A SLURM OUT_OF_MEMORY retry grows --mem's share above slurm_mem(ranks, %maxcore) by this, compounding.
OOM_MEM_MARGIN: float = 1.25
# A memory retry whose %maxcore is already at the target, or that knows no shortfall, multiplies it by this.
MEMORY_GROWTH: float = 1.5
# NBO7 runs in its own 1024 MB unless the keylist says otherwise; 6 GB fixed a 107-atom def2-QZVPD job.
NBO_RETRY_MEMORY_GB: int = 6

# Substrings (lower-cased) that identify an explicit ORCA out-of-memory
# failure in output.out. A SLURM OUT_OF_MEMORY kill is detected separately,
# via the fail_reason the state machine records.
_ORCA_MEMORY_SIGNATURES: tuple[str, ...] = (
    "insufficient memory",
    "not enough memory",
    "out of memory",
    "cannot allocate memory",
    "please increase maxcore",
    "increase the maxcore",
    "std::bad_alloc",
)
# Lines at the end of output.out where a fatal memory error is looked for; earlier ones are warnings.
MEMORY_TAIL_LINES = 200


def _previous_output(failure: "FailureInfo") -> Optional[str]:
    """The lower-cased ``output.out`` of the failed attempt; None when it cannot be read."""
    if not failure.previous_job_path:
        return None
    try:
        return (Path(failure.previous_job_path) / "output.out").read_text(
            encoding="utf-8", errors="replace",
        ).lower()
    except OSError:
        return None


# ---------------------------------------------------------------------------
# Data transfer object
# ---------------------------------------------------------------------------

@dataclass
class FailureInfo:
    """Describes why the previous attempt failed.

    Attributes:
        fail_reason: Stringified list of failing checks, e.g.
                     ``"['Termination']"``, as stored in the database.
        previous_job_path: Filesystem path to the directory of the failed
                           attempt (needed to read its output / XYZ files).
        attempt: The **current** (new) attempt number.
        charge: Molecular charge (needed for geometry perturbation).
        multiplicity: Spin multiplicity (needed for geometry perturbation).
        default_maxcore: The stage's %maxcore (MB), which sized --mem for an input without one.
    """

    fail_reason: str
    previous_job_path: str
    attempt: int
    charge: int = 0
    multiplicity: int = 1
    default_maxcore: int = 1000

    @property
    def checks(self) -> frozenset[str]:
        """The failed checks *fail_reason* lists (a free-text reason is one of its own)."""
        return failed_checks(self.fail_reason)


# ---------------------------------------------------------------------------
# Abstract strategy
# ---------------------------------------------------------------------------


class RetryStrategy(ABC):
    """Base class for a single retry modification."""

    @abstractmethod
    def applies(self, failure: FailureInfo, task_type: str) -> bool:
        """Return ``True`` if this strategy should be activated."""
        ...

    @abstractmethod
    def modify(
        self,
        input_content: str,
        submit_content: str,
        failure: FailureInfo,
    ) -> tuple[str, str]:
        """Return modified *(input_content, submit_content)*.

        Implementations must be idempotent -- applying the same strategy
        twice should not break the files.
        """
        ...

    @abstractmethod
    def describe(self) -> str:
        """When this strategy applies and what it changes, for the Methods page."""
        ...


# ---------------------------------------------------------------------------
# Concrete strategies
# ---------------------------------------------------------------------------


def _fc_rate_job(job_path: str) -> bool:
    """An FC-only ESD input (``! ESD(ISC) NOITER``, no TDDFT job); unreadable counts as FC."""
    try:
        text = (Path(job_path) / "input.inp").read_text(encoding="utf-8", errors="replace")
    except (OSError, TypeError):
        return True
    # HT inputs carry FC diagnostics too; their TDDFT jobs decide.
    return re.search(r"^\s*!\s*ESD\(ISC\)\s+NOITER\b", text, re.IGNORECASE | re.MULTILINE) is not None \
        and re.search(r"%tddft\b", text, re.IGNORECASE) is None


def _mem_margin(submit_content: str, maxcore: int, nprocs: int, failure: FailureInfo) -> float:
    """The previous job's --mem over slurm_mem(ranks, %maxcore), grown by OOM_MEM_MARGIN after a SLURM OOM kill."""
    base = slurm_mem(resources.ntasks(submit_content) or nprocs, maxcore)
    mem = resources.mem(submit_content)
    margin = max(1.0, mem / base) if mem else 1.0
    if "OUT_OF_MEMORY" in failure.checks:
        return margin * OOM_MEM_MARGIN
    if margin > 1.0:
        logger.debug("Keeping the previous job's --mem margin %.4f over %d MB", margin, base)
    return margin


class IncreaseResources(RetryStrategy):
    """More cores and time after an abnormal termination; more %maxcore only after a memory failure."""

    def __init__(
        self,
        nprocs: int = 24,
        mem_per_core: int = MAX_MAXCORE_MB,
        time_limit: str = INCREASED_TIME,
        # 0 = MAX_JOB_MEM_MB. Set from [pipeline.retry] in the config.
        max_mem_per_job_mb: int = 0,
    ):
        self.nprocs = nprocs
        self.mem_per_core = mem_per_core
        self.time_limit = time_limit
        self.max_mem_per_job_mb = max_mem_per_job_mb

    @staticmethod
    def is_memory_failure(failure: FailureInfo) -> bool:
        """True if the previous attempt failed for lack of memory.

        Either SLURM killed it (``OUT_OF_MEMORY`` in ``fail_reason``; it often
        leaves no ORCA message) or ORCA's output ends on an out-of-memory error.
        """
        if "OUT_OF_MEMORY" in failure.checks:
            return True
        out = _previous_output(failure)
        if out is None:
            return False
        tail = "\n".join(out.splitlines()[-MEMORY_TAIL_LINES:])
        return any(sig in tail for sig in _ORCA_MEMORY_SIGNATURES)

    def applies(self, failure: FailureInfo, task_type: str) -> bool:
        """An abnormal termination or a memory failure, unless more resources cannot help."""
        if task_type.startswith("esd_") and _fc_rate_job(failure.previous_job_path):
            # An FC rate job takes seconds; it fails on its inputs, not on resources.
            return False
        if MP2_RESPONSE_MEMORY in failure.checks:
            # Memory per rank, not more ranks: IncreaseMP2ResponseMemory's case.
            return False
        return "Termination" in failure.checks or self.is_memory_failure(failure)

    def describe(self) -> str:
        return (
            f"abnormal termination or timeout: at least {self.nprocs} cores and {self.time_limit}; a memory failure "
            f"instead keeps the job's cores and time, %maxcore up to {min(self.mem_per_core, MAX_MAXCORE_MB)} MB, "
            f"or {MEMORY_GROWTH}x its own if already as high; never fewer cores or less memory; each SLURM OOM adds "
            f"{round((OOM_MEM_MARGIN - 1) * 100)} % to --mem, compounding; --mem capped at "
            f"{self.max_mem_per_job_mb or MAX_JOB_MEM_MB} MB")

    def _targets(self, base_maxcore: int, original_nprocs: int, memory_failure: bool) -> tuple[int, int]:
        """(%maxcore, ranks) of the retry within the job ceiling, never below the job's own."""
        ceiling = self.max_mem_per_job_mb or MAX_JOB_MEM_MB
        target_maxcore = base_maxcore
        if memory_failure:
            # To mem_per_core (bounded by MAX_MAXCORE_MB) if that is more, else x1.5.
            escalated = min(self.mem_per_core, MAX_MAXCORE_MB)
            if escalated <= base_maxcore:
                escalated = math.ceil(base_maxcore * MEMORY_GROWTH / 500) * 500
            escalated = min(escalated, ceiling // original_nprocs - resources.MEM_OVERHEAD_MB_PER_RANK)
            target_maxcore = max(base_maxcore, escalated)
        # More ranks don't relieve a per-rank shortage; past the ceiling fewer ranks, not less memory each.
        target_nprocs = original_nprocs if memory_failure else max(self.nprocs, original_nprocs)
        affordable = max(1, ceiling // slurm_mem(1, target_maxcore))
        if affordable < target_nprocs:
            logger.warning(
                "Escalation to %d ranks x %d MB exceeds the %d MB job ceiling; using %d ranks instead",
                target_nprocs, target_maxcore, ceiling, max(affordable, original_nprocs),
            )
            target_nprocs = max(affordable, original_nprocs)
        return target_maxcore, target_nprocs

    def modify(
        self,
        input_content: str,
        submit_content: str,
        failure: FailureInfo,
    ) -> tuple[str, str]:
        """Rewrite %maxcore/%pal and --mem/--ntasks-per-node/--time to the escalated targets."""
        memory_failure = self.is_memory_failure(failure)
        logger.debug("IncreaseResources: nprocs=%d, memory_failure=%s", self.nprocs, memory_failure)

        current_maxcore = resources.maxcore(input_content)
        base_maxcore = current_maxcore if current_maxcore is not None else failure.default_maxcore
        # No %pal token: the cores SLURM gave the job.
        original_nprocs = resources.pal_nprocs(input_content) or resources.ntasks(submit_content) or 1
        ceiling = self.max_mem_per_job_mb or MAX_JOB_MEM_MB
        target_maxcore, target_nprocs = self._targets(base_maxcore, original_nprocs, memory_failure)

        # Only a %maxcore token the escalation raised is rewritten.
        if current_maxcore is not None and target_maxcore != base_maxcore:
            input_content = resources.set_maxcore(input_content, target_maxcore)
        input_content = resources.set_pal_nprocs(input_content, target_nprocs)

        # --mem from the %maxcore and ranks ORCA actually gets, so the two never contradict.
        total_mem = slurm_mem(target_nprocs, target_maxcore)
        margin = _mem_margin(submit_content, base_maxcore, original_nprocs, failure)
        if total_mem > ceiling:
            # Only the header's own request can exceed it; honouring it beats starving the job.
            logger.warning(
                "Header requests %d MB, above the %d MB job ceiling; honouring "
                "the header -- check that a node this large exists",
                total_mem, ceiling,
            )
        total_mem = max(total_mem, min(math.ceil(total_mem * margin), ceiling))
        if memory_failure and target_maxcore == base_maxcore:
            previous = resources.mem(submit_content)
            grown = f"keeping %maxcore {base_maxcore}, --mem {previous} -> {total_mem} MB" \
                if previous and total_mem > previous else "retrying unchanged"
            logger.warning(
                "Memory failure at %%maxcore %d x %d ranks: the %d MB job ceiling "
                "leaves no room to raise it; %s",
                base_maxcore, original_nprocs, ceiling, grown,
            )
        submit_content = resources.set_mem(resources.set_ntasks(submit_content, target_nprocs), total_mem)
        # Never shorten a stage whose own limit is already longer; a memory failure keeps it.
        current = re.search(r"#SBATCH --time=(\S+)", submit_content)
        if not memory_failure and (
                current is None or _slurm_seconds(self.time_limit) > _slurm_seconds(current.group(1))):
            submit_content = re.sub(r"#SBATCH --time=\S+", f"#SBATCH --time={self.time_limit}", submit_content)

        return input_content, submit_content


class IncreaseMaxIter(RetryStrategy):
    """Raise ``MaxIter`` in ``%geom`` to at least the configured value after an unconverged optimisation."""

    def __init__(self, max_iter: int = DEFAULT_MAX_ITER):
        self.max_iter = max_iter

    def applies(self, failure: FailureInfo, task_type: str) -> bool:
        """The optimisation ran out of cycles."""
        return "Optimization Convergence" in failure.checks

    def describe(self) -> str:
        return f"optimisation not converged: %geom MaxIter raised to at least {self.max_iter}, never lowered"

    def modify(
        self,
        input_content: str,
        submit_content: str,
        failure: FailureInfo,
    ) -> tuple[str, str]:
        """Set ``%geom MaxIter``, never lowering the job's own."""
        logger.debug("IncreaseMaxIter: setting MaxIter to %d", self.max_iter)
        return blocks.set_block_key(
            input_content, "geom", "MaxIter", str(self.max_iter),
            lambda old: str(max(int(old), self.max_iter)) if old.isdigit() else str(self.max_iter),
        ), submit_content


# Convergence level ranks (Medium = Normal).
_RANK = {"sloppy": 0, "loose": 1, "medium": 2, "normal": 2, "strong": 3,
         "tight": 4, "verytight": 5, "extreme": 6}
_VERYTIGHT_OPT = re.compile(r"^\s*!.*\bVeryTightOpt\b", re.IGNORECASE | re.MULTILINE)
_STRONG_SCF = re.compile(r"\b(?:Tight|VeryTight|Extreme)SCF\b", re.IGNORECASE)


def _at_least_tight(level: str) -> str:
    """A Convergence *level* raised to Tight, never lowered; keeps its casing."""
    if _RANK.get(level.lower(), -1) >= _RANK["tight"]:
        return level
    return "Tight" if level[0].isupper() else "tight"


class TightenConvergence(RetryStrategy):
    """Tighter SCF and geometry convergence, which can remove spurious imaginary modes."""

    def applies(self, failure: FailureInfo, task_type: str) -> bool:
        """A mode below the state's imaginary-frequency tolerance; never a transition-state job."""
        return "Imaginary Frequencies" in failure.checks and not task_type.startswith("ts_")

    def describe(self) -> str:
        return "imaginary frequencies: TightSCF and %geom Convergence Tight, never loosened"

    def modify(
        self,
        input_content: str,
        submit_content: str,
        failure: FailureInfo,
    ) -> tuple[str, str]:
        """Raise the SCF and geometry convergence to Tight."""
        logger.debug("TightenConvergence: ensuring TightSCF and Convergence tight")

        # A %scf Convergence line replaces the TightSCF keyword; otherwise the
        # keyword is added when absent. The %geom part below runs either way.
        if blocks.block_values(input_content, "scf", "Convergence"):
            input_content = blocks.edit_block_key(input_content, "scf", "Convergence", _at_least_tight)
        elif not _STRONG_SCF.search(re.sub(r"#.*", "", input_content)):
            input_content = blocks.with_keyword(input_content, "TightSCF")

        # A %geom Convergence would override (loosen) a VeryTightOpt keyword.
        if _VERYTIGHT_OPT.search(input_content):
            return input_content, submit_content
        return blocks.set_block_key(input_content, "geom", "Convergence", "tight", _at_least_tight), submit_content


class PerturbImaginaryMode(RetryStrategy):
    """Embed the failed geometry displaced along its most negative imaginary mode."""

    FROM_ATTEMPT = 3

    def __init__(self, displacement: float = DEFAULT_DISPLACEMENT, from_attempt: int = FROM_ATTEMPT):
        self.displacement = displacement
        self.from_attempt = from_attempt

    def applies(self, failure: FailureInfo, task_type: str) -> bool:
        """From *from_attempt* on after imaginary modes; never a transition-state job."""
        return (failure.attempt >= self.from_attempt and "Imaginary Frequencies" in failure.checks
                and not task_type.startswith("ts_"))

    def describe(self) -> str:
        return (f"imaginary frequencies from attempt {self.FROM_ATTEMPT} on, or at once when the retry would rerun "
                f"the failed input unchanged: the last attempt's final geometry displaced {self.displacement} A "
                f"along its lowest mode")

    def modify(
        self,
        input_content: str,
        submit_content: str,
        failure: FailureInfo,
    ) -> tuple[str, str]:
        """Replace ``*xyzfile`` with the failed geometry displaced along the softest mode."""
        prev_path = Path(failure.previous_job_path)
        output_content = (prev_path / "output.out").read_text(encoding="utf-8", errors="replace")
        modes = OrcaParser.extract_imaginary_modes(output_content)
        if not modes:
            logger.warning("No imaginary modes found -- skipping perturbation.")
            return input_content, submit_content

        mode = modes[0]  # Most negative frequency (assumes sorted)

        xyz_lines = (prev_path / "input.xyz").read_text(encoding="utf-8").splitlines()
        n_atoms = int(xyz_lines[0])
        symbols = [line.split()[0] for line in xyz_lines[2 : 2 + n_atoms]]
        coords = np.array(
            [[float(x) for x in line.split()[1:4]] for line in xyz_lines[2 : 2 + n_atoms]]
        )
        if coords.shape != mode.shape:
            raise ValueError(f"Shape mismatch: coords {coords.shape}, mode {mode.shape}")

        perturbed = coords + self.displacement * mode
        atom_lines = [
            f"{symbols[i]}  {x:.6f}  {y:.6f}  {z:.6f}"
            for i, (x, y, z) in enumerate(perturbed)
        ]
        xyz_block = f"*xyz {failure.charge} {failure.multiplicity}\n" + "\n".join(atom_lines) + "\n*"

        pattern = r"\*xyzfile\s+-?\d+\s+-?\d+.*\n"
        if re.search(pattern, input_content):
            input_content = re.sub(pattern, xyz_block + "\n", input_content)
            logger.debug("Geometry perturbed along imaginary mode successfully.")
        else:
            logger.warning("Could not find *xyzfile line to replace.")

        return input_content, submit_content


class NebLadder(RetryStrategy):
    """A failed NEB-TS: more images with reparametrisation, then more images still."""

    NIMAGES = 16
    NIMAGES_LAST = 24
    LAST_FROM_ATTEMPT = 3
    REPARAM = 3

    def applies(self, failure: FailureInfo, task_type: str) -> bool:
        """A ts_neb whose NEB or TS mode failed; a found intermediate or a flat path is deterministic."""
        checks = failure.checks
        return (task_type == "ts_neb" and bool({NEB_CONVERGENCE, TS_MODE} & checks)
                and not {NEB_INTERMEDIATE, NEB_FLAT} & checks)

    def describe(self) -> str:
        return (f"NEB-TS not converged or no TS mode: %neb NImages {self.NIMAGES} (never fewer) and Reparam "
                f"{self.REPARAM}; from attempt {self.LAST_FROM_ATTEMPT} NImages {self.NIMAGES_LAST}")

    def modify(
        self,
        input_content: str,
        submit_content: str,
        failure: FailureInfo,
    ) -> tuple[str, str]:
        """Set the ``%neb`` keys of the current rung."""
        # An XTB2TS path at an xTB NEB ran downhill from the reactant and aborted on 6.1 and 7.0.
        n = self.NIMAGES_LAST if failure.attempt >= self.LAST_FROM_ATTEMPT else self.NIMAGES
        text = blocks.set_block_key(input_content, "neb", "NImages", str(n),
                                    lambda old: str(max(int(old), n)) if old.isdigit() else str(n))
        return blocks.set_block_key(text, "neb", "Reparam", str(self.REPARAM)), submit_content


def _mode_bond(job_path: str) -> Optional[tuple[int, int]]:
    """The failed job's ``ts.json`` mode bond; None when missing or malformed."""
    gate = read_ts_json(Path(job_path)) if job_path else None
    bond = gate.get("mode_bond") if isinstance(gate, dict) else None
    if isinstance(bond, list) and len(bond) == 2 and all(isinstance(i, int) for i in bond):
        return bond[0], bond[1]
    return None


class OptTsLadder(RetryStrategy):
    """A failed OptTS: the exact Hessian every 5 cycles, then also following the active bond's mode."""

    RECALC_HESS = 5
    TS_MODE_FROM_ATTEMPT = 3

    def applies(self, failure: FailureInfo, task_type: str) -> bool:
        """A ts_opt without the TS mode or not converged."""
        return task_type == "ts_opt" and bool({TS_MODE, "Optimization Convergence"} & failure.checks)

    def describe(self) -> str:
        return (f"OptTS without the TS mode or not converged: %geom Recalc_Hess {self.RECALC_HESS} (a more frequent "
                f"one kept); from attempt {self.TS_MODE_FROM_ATTEMPT} also TS_Mode on the active bond changing most "
                f"between the endpoints")

    def modify(
        self,
        input_content: str,
        submit_content: str,
        failure: FailureInfo,
    ) -> tuple[str, str]:
        """Set ``Recalc_Hess``; add ``TS_Mode {B i j} end`` once from the third attempt."""
        n = self.RECALC_HESS
        text = blocks.set_block_key(input_content, "geom", "Recalc_Hess", str(n),
                                    lambda old: old if old.isdigit() and 0 < int(old) < n else str(n))
        if failure.attempt < self.TS_MODE_FROM_ATTEMPT or blocks.block_values(text, "geom", "TS_Mode"):
            return text, submit_content
        bond = _mode_bond(failure.previous_job_path)
        if bond is None:
            logger.warning("OptTsLadder: no mode bond in %s's ts.json; TS_Mode not set", failure.previous_job_path)
            return text, submit_content
        return blocks.set_block_key(text, "geom", "TS_Mode", f"{{B {bond[0]} {bond[1]}}} end"), submit_content


class TightenTsOpt(RetryStrategy):
    """A too soft TS mode: Tight geometry convergence, never loosened."""

    def applies(self, failure: FailureInfo, task_type: str) -> bool:
        """A ts_opt whose TS mode is above the floor."""
        return task_type == "ts_opt" and TS_MODE_SOFT in failure.checks

    def describe(self) -> str:
        return "OptTS mode too soft: %geom Convergence Tight, never loosened (VeryTightOpt kept)"

    def modify(
        self,
        input_content: str,
        submit_content: str,
        failure: FailureInfo,
    ) -> tuple[str, str]:
        """Raise ``%geom Convergence`` to Tight unless VeryTightOpt sets it."""
        # A %geom Convergence would override (loosen) a VeryTightOpt keyword.
        if _VERYTIGHT_OPT.search(input_content):
            return input_content, submit_content
        return blocks.set_block_key(input_content, "geom", "Convergence", "Tight", _at_least_tight), submit_content


def _slurm_seconds(limit: str) -> float:
    """A SLURM time limit in seconds; ``UNLIMITED``/``infinite`` is infinite.

    SLURM reads ``MM``, ``MM:SS``, ``HH:MM:SS``, ``D-HH``, ``D-HH:MM`` and ``D-HH:MM:SS``.
    """
    if limit.lower() in ("unlimited", "infinite"):
        return float("inf")
    days, dash, clock = limit.partition("-")
    if not dash:
        clock, days = days, "0"
    parts = [int(p) for p in clock.split(":")]
    if dash:
        hours, minutes, seconds = (parts + [0, 0])[:3]
    elif len(parts) == 3:
        hours, minutes, seconds = parts
    else:
        hours, (minutes, seconds) = 0, (parts + [0])[:2]
    return ((int(days) * 24 + hours) * 60 + minutes) * 60 + seconds


class RecoverSinglepointSCF(RetryStrategy):
    """Recover a singlepoint SCF that crashed or stalled (ORCA 6.1 LEANSCF, diffuse anions converged to uEh).

    Optimisations keep TightSCF: their geometry and frequencies need it.
    """

    # Lower-cased output.out signatures of an SCF/solver failure.
    _SCF_SIGNATURES: tuple[str, ...] = (
        "error termination in leanscf",
        "error termination in scf",
        "scf not converged",
        "scf convergence failed",
        "the scf has diverged",
        "the scf has not converged",
        "not fully converged",
    )

    _MARKER = "# autodft: SCF recovery"
    _MAX_ITER = 500
    _RELAX_FROM_ATTEMPT = 3

    def _is_scf_failure(self, failure: FailureInfo) -> bool:
        if "SCF Convergence" in failure.checks:
            return True
        out = _previous_output(failure)
        return out is not None and any(sig in out for sig in self._SCF_SIGNATURES)

    def applies(self, failure: FailureInfo, task_type: str) -> bool:
        """A singlepoint (TS conformers' included) whose SCF failed."""
        return task_type.removeprefix("ts_").startswith("singlepoint") and self._is_scf_failure(failure)

    def describe(self) -> str:
        return (f"singlepoint SCF failure: MaxIter of at least {self._MAX_ITER} (the header's own if larger) and a "
                f"level shift; from attempt {self._RELAX_FROM_ATTEMPT} also Normal SCF and SlowConv")

    def modify(
        self,
        input_content: str,
        submit_content: str,
        failure: FailureInfo,
    ) -> tuple[str, str]:
        """Add the recovery %scf block once; relax the SCF criteria from the third attempt."""
        # The retry builder replays strategies over every prior failure.
        if self._MARKER in input_content:
            return input_content, submit_content

        relax = failure.attempt >= self._RELAX_FROM_ATTEMPT
        shift = 0.3 if relax else 0.2
        # Never below the header's own MaxIter: the recovery block comes after it.
        own = [int(v) for v in blocks.block_values(input_content, "scf", "MaxIter") if v.isdigit()]
        scf_block = (
            f"{self._MARKER}\n"
            "%scf\n"
            f"  MaxIter {max([self._MAX_ITER, *own])}\n"
            f"  Shift Shift {shift} ErrOff 0.1 end\n"
            "end\n"
        )
        logger.debug("RecoverSinglepointSCF: relax=%s shift=%.1f", relax, shift)
        input_content = blocks.insert_before_geometry(input_content, scf_block)

        if relax:
            # The energy is already at uEh; only TightSCF's density criterion fails.
            input_content = re.sub(r"\bTightSCF\b", "NormalSCF", input_content, flags=re.IGNORECASE)
            input_content = blocks.edit_block_key(
                input_content, "scf", "Convergence",
                lambda level: "Medium" if level.lower() in ("tight", "verytight", "extreme") else level,
            )
            if not re.search(r"\bSlowConv\b", input_content, re.IGNORECASE):
                input_content = blocks.with_keyword(input_content, "SlowConv")

        return input_content, submit_content


class RaiseOverlapThreshold(RetryStrategy):
    """Drop near-dependent basis functions, which let a diffuse-basis SCF collapse far too low."""

    _MARKER = "# autodft: overlap threshold"
    _STHRESH = "1e-6"

    def applies(self, failure: FailureInfo, task_type: str) -> bool:
        """The grid-integrated electron count was off an integer."""
        return ELECTRON_COUNT in failure.checks

    def describe(self) -> str:
        return f"electron count off an integer (opt-in per state): %scf Sthresh {self._STHRESH}"

    def modify(
        self,
        input_content: str,
        submit_content: str,
        failure: FailureInfo,
    ) -> tuple[str, str]:
        """Add the ``Sthresh`` block once."""
        if self._MARKER in input_content:
            return input_content, submit_content
        block = f"{self._MARKER}\n%scf\n  Sthresh {self._STHRESH}\nend\n"
        return blocks.insert_before_geometry(input_content, block), submit_content


class IncreaseMP2ResponseMemory(RetryStrategy):
    """Raise %maxcore by what an NMR job's MP2 response log said it lacked ("need N MB more")."""

    def __init__(self, max_mem_per_job_mb: int = 0):
        # 0 = MAX_JOB_MEM_MB, as in IncreaseResources.
        self.max_mem_per_job_mb = max_mem_per_job_mb

    def applies(self, failure: FailureInfo, task_type: str) -> bool:
        """The MP2 response lacked memory per rank."""
        return MP2_RESPONSE_MEMORY in failure.checks

    def describe(self) -> str:
        return (f"NMR MP2 response short of memory: %maxcore raised by what it lacked ({MEMORY_GROWTH}x without "
                f"a number); --mem keeps the previous job's margin, {round((OOM_MEM_MARGIN - 1) * 100)} % more "
                f"after a SLURM OOM")

    def modify(
        self,
        input_content: str,
        submit_content: str,
        failure: FailureInfo,
    ) -> tuple[str, str]:
        """Raise %maxcore (added after the ``!`` line if absent) and --mem."""
        current = resources.maxcore(input_content)
        base = current if current is not None else failure.default_maxcore
        short = mp2_response_memory_short(Path(failure.previous_job_path)) if failure.previous_job_path else None
        wanted = base + short / MP2_RESPONSE_USABLE if short is not None else base * MEMORY_GROWTH
        nprocs = resources.ntasks(submit_content) or 1
        margin = _mem_margin(submit_content, base, nprocs, failure)
        ceiling = self.max_mem_per_job_mb or MAX_JOB_MEM_MB
        cap = min(MP2_RESPONSE_MAX_MAXCORE_MB, ceiling // nprocs - resources.MEM_OVERHEAD_MB_PER_RANK)
        # Never below what the job already had.
        target = max(base, min(math.ceil(wanted / 500) * 500, cap))
        if current is not None:
            input_content = resources.set_maxcore(input_content, target)
        else:
            input_content = re.sub(r"^(!.*\n)", rf"\g<1>%maxcore {target}\n", input_content,
                                   count=1, flags=re.MULTILINE)
        total_mem = slurm_mem(nprocs, target)
        total_mem = max(total_mem, min(math.ceil(total_mem * margin), ceiling))
        submit_content = resources.set_mem(submit_content, total_mem)
        logger.info("IncreaseMP2ResponseMemory: %%maxcore %d -> %d (short by %s MB)", base, target, short)
        return input_content, submit_content


_NBO_KEYLIST_RE = re.compile(r'(NBOKEYLIST\s*=\s*"\$NBO\b)([^"]*?)(\$END\s*")', re.IGNORECASE)
# NBO7 reads a bare number as 8-byte words; b/kb/mb/gb are bytes, w/kw/mw/gw words.
_NBO_MEMORY_RE = re.compile(r"\bMEMORY\s*=\s*(\d+)\s*([kmg]?[bw])?\b", re.IGNORECASE)
_NBO_UNIT_MB = {"b": 2 ** -20, "kb": 2 ** -10, "mb": 1, "gb": 1024}
_NBO_DEFAULT_MB = 1024


def _nbo_memory_mb(match: re.Match) -> float:
    """Size of one ``MEMORY=`` token in MB."""
    unit = (match.group(2) or "w").lower()
    if unit.endswith("w"):
        return int(match.group(1)) * 8 * _NBO_UNIT_MB[unit[:-1] + "b"]
    return int(match.group(1)) * _NBO_UNIT_MB[unit]


class IncreaseNBOMemory(RetryStrategy):
    """Raise NBO7's own keylist MEMORY= (not %maxcore) after it printed no results."""

    def applies(self, failure: FailureInfo, task_type: str) -> bool:
        """NBO printed no NPA summary (or no Wiberg indices it was asked for)."""
        return NBO_RESULTS in failure.checks

    def describe(self) -> str:
        return (f"NBO printed no NPA summary (or no Wiberg indices it asked for): MEMORY={NBO_RETRY_MEMORY_GB}gb "
                f"in the %nbo keylist, then twice the last, within half the job's --mem")

    def modify(
        self,
        input_content: str,
        submit_content: str,
        failure: FailureInfo,
    ) -> tuple[str, str]:
        """Set ``MEMORY=<n>gb`` in the ``%nbo`` keylist, adding the block when there is none."""
        keylist = _NBO_KEYLIST_RE.search(input_content)
        if keylist is None and blocks.has_block(input_content, "nbo"):
            logger.warning("IncreaseNBOMemory: a %%nbo block without NBOKEYLIST; left unchanged")
            return input_content, submit_content
        # NBO takes the last MEMORY= of the keylist.
        tokens = list(_NBO_MEMORY_RE.finditer(keylist.group(2))) if keylist else []
        current = _nbo_memory_mb(tokens[-1]) if tokens else None
        if current is None or current < _NBO_DEFAULT_MB:
            target = NBO_RETRY_MEMORY_GB
        else:
            target = 2 * math.ceil(current / 1024)
        mem = resources.mem(submit_content)
        if mem:
            target = min(target, mem // 2048)
        if target * 1024 <= (current if current is not None else _NBO_DEFAULT_MB):
            return input_content, submit_content
        logger.info("IncreaseNBOMemory: NBO memory %s -> %d GB",
                    tokens[-1].group(0) if tokens else "default", target)
        if keylist is None:
            return blocks.insert_before_geometry(input_content, blocks.nbo_block(f"MEMORY={target}gb")), submit_content
        words = _NBO_MEMORY_RE.sub("", keylist.group(2)).split()
        body = " ".join([f"MEMORY={target}gb", *words])
        start, end = keylist.span(2)
        return input_content[:start] + f" {body} " + input_content[end:], submit_content


# ---------------------------------------------------------------------------
# Top-level dispatch
# ---------------------------------------------------------------------------

def build_strategies(settings=None) -> list[RetryStrategy]:
    """The strategy chain, in order, with ``[pipeline.retry]`` / ``[pipeline.optimization]`` from the config."""
    settings = settings or Settings()
    retry_cfg = settings.pipeline.retry
    opt_cfg = settings.pipeline.optimization
    return [
        IncreaseResources(
            nprocs=retry_cfg.increased_nprocs,
            mem_per_core=retry_cfg.increased_mem_per_core,
            time_limit=retry_cfg.increased_time_limit,
            max_mem_per_job_mb=retry_cfg.max_mem_per_job_mb,
        ),
        IncreaseMaxIter(max_iter=opt_cfg.max_iter),
        TightenConvergence(),
        PerturbImaginaryMode(displacement=opt_cfg.displacement),
        NebLadder(),
        OptTsLadder(),
        TightenTsOpt(),
        RecoverSinglepointSCF(),
        RaiseOverlapThreshold(),
        IncreaseMP2ResponseMemory(max_mem_per_job_mb=retry_cfg.max_mem_per_job_mb),
        IncreaseNBOMemory(),
    ]


# A changed run of more lines than this is recorded by its first line and a count.
_CHANGE_LINES = 6
# Past these, a record is cut: per change string, changes per strategy, and changed lines diffed line by line.
_CHANGE_CHARS = 200
_CHANGES = 20
_DIFF_LINES = 200


def _hunks(old: list[str], new: list[str]) -> list[tuple[list[str], list[str]]]:
    """(removed, added) runs; linear outside the span between the first and last changed line."""
    head = 0
    while head < min(len(old), len(new)) and old[head] == new[head]:
        head += 1
    tail = 0
    while tail < min(len(old), len(new)) - head and old[-1 - tail] == new[-1 - tail]:
        tail += 1
    old, new = old[head:len(old) - tail], new[head:len(new) - tail]
    if max(len(old), len(new)) > _DIFF_LINES:
        return [(old, new)]
    return [(old[i1:i2], new[j1:j2]) for tag, i1, i2, j1, j2
            in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes() if tag != "equal"]


def _changed_lines(before: str, after: str) -> list[str]:
    """The lines *after* changed against *before*: ``old → new``, ``+ new`` or ``- old``."""
    out = []
    for hunk in _hunks(before.splitlines(), after.splitlines()):
        removed, added = ([line.strip() for line in lines if line.strip() and not line.startswith("# autodft:")]
                          for lines in hunk)
        if len(removed) == len(added) <= _CHANGE_LINES:
            out += [f"{a} → {b}" for a, b in zip(removed, added)]
            continue
        for sign, lines in (("-", removed), ("+", added)):
            if len(lines) > _CHANGE_LINES:
                lines = [lines[0], f"… {len(lines) - 1} more lines"]
            out += [f"{sign} {line}" for line in lines]
    return out


def _record(strategy: RetryStrategy, files: tuple[str, str], changed: tuple[str, str]) -> dict:
    """What *strategy* changed from *files* to *changed*, capped; never raises."""
    name = type(strategy).__name__
    try:
        changes = _changed_lines(files[0], changed[0])
        changes += [f"submit.cmd: {c}" for c in _changed_lines(files[1], changed[1])]
    except Exception:  # noqa: BLE001 - the record must never fail a retry
        logger.exception("Could not record what %s changed", name)
        return {"strategy": name, "changes": []}
    changes = [c if len(c) <= _CHANGE_CHARS else c[:_CHANGE_CHARS - 1] + "…" for c in changes]
    if len(changes) > _CHANGES:
        changes = changes[:_CHANGES - 1] + [f"… {len(changes) - _CHANGES + 1} more"]
    return {"strategy": name, "changes": changes}


def apply_retry_strategies(
    task_type: str,
    failure: FailureInfo,
    input_content: str,
    submit_content: str,
    strategies: Optional[list[RetryStrategy]] = None,
    actions: Optional[list[dict]] = None,
) -> tuple[str, str]:
    """Apply all matching retry strategies to the input / submit content.

    Strategies are evaluated in order.  Every strategy whose
    :meth:`~RetryStrategy.applies` returns ``True`` will be executed
    (they are **not** mutually exclusive).

    Args:
        task_type: E.g. ``"optimization"``, ``"singlepoint"``.
        failure: Description of the previous failure.
        input_content: Current text of ``input.inp``.
        submit_content: Current text of ``submit.cmd``.
        strategies: Custom strategy list; defaults to the built-in chain.
        actions: Gets ``{"strategy", "changes"}`` appended for each strategy that changed a file.

    Returns:
        Tuple of ``(modified_input_content, modified_submit_content)``.
    """
    if strategies is None:
        strategies = build_strategies()

    for strategy in strategies:
        if strategy.applies(failure, task_type):
            logger.info(
                "Applying retry strategy: %s", strategy.__class__.__name__
            )
            new_input, new_submit = strategy.modify(
                input_content, submit_content, failure
            )
            if actions is not None and (new_input, new_submit) != (input_content, submit_content):
                actions.append(_record(strategy, (input_content, submit_content), (new_input, new_submit)))
            input_content, submit_content = new_input, new_submit

    return input_content, submit_content
