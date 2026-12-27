"""The cores and memory of an ORCA input and of its SLURM script: read and rewrite."""

from __future__ import annotations

import re
from typing import Optional

# SLURM --mem per rank on top of %maxcore: ORCA's own use beyond what %maxcore governs.
MEM_OVERHEAD_MB_PER_RANK = 50
# A job's --mem ceiling: it must fit the smallest CPU node (~470 GB).
MAX_JOB_MEM_MB = 400000

_MAXCORE_RE = re.compile(r"%maxcore\s+(\d+)", re.IGNORECASE)
_PAL_RE = re.compile(r"%pal\b(.*?)\bend\b", re.IGNORECASE | re.DOTALL)
_NPROCS_RE = re.compile(r"(nprocs\s+)(\d+)", re.IGNORECASE)
_BARE_PAL_RE = re.compile(r"\s*nprocs\s+\d+\s*", re.IGNORECASE)
_PAL_SHORT_RE = re.compile(r"\bPAL(\d+)\b", re.IGNORECASE)
_NTASKS_RE = re.compile(r"(#SBATCH --ntasks-per-node=)(\d+)")
_MEM_RE = re.compile(r"(#SBATCH --mem=)(\d+)")


def slurm_mem(nprocs: int, maxcore: int) -> int:
    """The ``--mem`` (MB) of *nprocs* ranks at *maxcore* MB each."""
    return nprocs * (maxcore + MEM_OVERHEAD_MB_PER_RANK)


def _first(pattern: re.Pattern, text: str, group: int = 1) -> Optional[int]:
    match = pattern.search(text)
    return int(match.group(group)) if match else None


def maxcore(text: str) -> Optional[int]:
    """``%maxcore`` (MB) of an input or header."""
    return _first(_MAXCORE_RE, text)


def set_maxcore(text: str, mb: int) -> str:
    """*text* with each ``%maxcore`` set to *mb*."""
    return _MAXCORE_RE.sub(f"%maxcore {mb}", text)


def pal_nprocs(text: str) -> Optional[int]:
    """``nprocs`` of the ``%pal`` block."""
    block = _PAL_RE.search(text)
    return _first(_NPROCS_RE, block.group(1), 2) if block else None


def set_pal_nprocs(text: str, nprocs: int) -> str:
    """*text* with the ``%pal`` block's ``nprocs`` set to *nprocs*; a bare one is written ``%pal nprocs N end``."""
    def _set(m: re.Match) -> str:
        if _BARE_PAL_RE.fullmatch(m.group(1)):
            return f"%pal nprocs {nprocs} end"
        return _NPROCS_RE.sub(rf"\g<1>{nprocs}", m.group(0))
    return _PAL_RE.sub(_set, text)


def header_nprocs(text: str) -> Optional[int]:
    """Cores a header asks for: ``%pal nprocs N end``, else ``! ... PALN``."""
    nprocs = pal_nprocs(text)
    if nprocs is not None:
        return nprocs
    for line in text.splitlines():
        if line.lstrip().startswith("!"):
            found = _first(_PAL_SHORT_RE, line)
            if found is not None:
                return found
    return None


def ntasks(submit: str) -> Optional[int]:
    """``--ntasks-per-node`` of a submit script."""
    return _first(_NTASKS_RE, submit, 2)


def set_ntasks(submit: str, nprocs: int) -> str:
    return _NTASKS_RE.sub(rf"\g<1>{nprocs}", submit)


def mem(submit: str) -> Optional[int]:
    """``--mem`` (MB) of a submit script."""
    return _first(_MEM_RE, submit, 2)


def set_mem(submit: str, mb: int) -> str:
    return _MEM_RE.sub(rf"\g<1>{mb}", submit)
