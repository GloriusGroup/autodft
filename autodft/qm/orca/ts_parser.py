"""NEB-TS, OptTS and IRC results in ORCA 6.1 and 7.0 outputs (the same wording), and the TS mode gate."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, NamedTuple, Optional, Sequence

import numpy as np

TS_JSON = "ts.json"
NEB_TS_XYZ = "input_NEB-TS_converged.xyz"
IRC_FILES = ("input_IRC_F.xyz", "input_IRC_B.xyz")
MIN_CHARACTER = 0.4  # active-bond character a TS mode needs (design 1.9)
NEB_CONVERGENCE = "NEB Convergence"
NEB_INTERMEDIATE = "NEB Intermediate"
NEB_FLAT = "NEB Flat Path"
MIN_NEB_BARRIER = 1.0  # kcal/mol the climbing image needs above the higher path end
TS_MODE = "TS Mode"
TS_MODE_SOFT = "TS Mode Too Soft"
IRC_ENDPOINTS = "IRC Endpoints"

_NEB_CONVERGED = "THE NEB OPTIMIZATION HAS CONVERGED"
_TS_CONVERGED = "THE TS OPTIMIZATION HAS CONVERGED"
# ORCA's NEB warning (6.1.1 and 7.0.0 binaries); no fixture prints it.
_INTERMEDIATE = "Possible intermediate minimum found at image(s)"
_NEB_TS_SUMMARY = "PATH SUMMARY FOR NEB-TS"
# An image row: index (or TS), E(Eh), dE(kcal/mol), max(|Fp|), RMS(Fp), marker.
_PATH_ROW = re.compile(r"^\s*(\d+|TS)\s+-?\d+\.\d+\s+(-?\d+\.\d+)\s+\S+\s+\S+\s*(<= CI)?")


class NebSummary(NamedTuple):
    neb_converged: bool
    ts_converged: bool
    intermediate_found: bool


class Profile(NamedTuple):
    """Rows (path fraction, distance Bohr, energy Eh relative to the first image)."""

    images: list
    interp: list


def neb_summary(content: str) -> NebSummary:
    """The NEB-TS run's convergence and intermediate markers."""
    return NebSummary(_NEB_CONVERGED in content, _TS_CONVERGED in content, intermediate_found(content))


def intermediate_found(content: str) -> bool:
    return _INTERMEDIATE in content


def neb_barrier(content: str) -> Optional[float]:
    """The climbing image's dE above the higher path end in the NEB-TS path summary (kcal/mol); None without."""
    at = content.rfind(_NEB_TS_SUMMARY)
    if at < 0:
        return None
    images: list[float] = []
    ci = None
    for line in content[at:].splitlines()[1:]:
        row = _PATH_ROW.match(line)
        if row is None:
            if images:
                break
            continue
        if row.group(1) != "TS":
            images.append(float(row.group(2)))
        if row.group(3):
            ci = float(row.group(2))
    return ci - max(images[0], images[-1]) if ci is not None and images else None


def read_interp(path: Path) -> Optional[Profile]:
    """The last iteration's profile in an ORCA ``.interp`` file; None when unreadable or empty."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    images: list = []
    interp: list = []
    rows = None
    for line in text.splitlines():
        if line.startswith("Iteration:"):
            images, interp, rows = [], [], None
        elif line.startswith("Images:"):
            rows = images
        elif line.startswith("Interp.:"):
            rows = interp
        elif rows is not None:
            parts = line.split()
            if len(parts) == 3:
                rows.append(tuple(float(p) for p in parts))
    return Profile(images, interp) if images else None


def read_xyz(path: Path) -> Optional[np.ndarray]:
    """Coordinates (n, 3) of the first block of an XYZ file; None when unreadable."""
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
        n = int(lines[0])
        coords = np.array([[float(v) for v in row.split()[1:4]] for row in lines[2:2 + n]])
    except (OSError, ValueError, IndexError):
        return None
    return coords if coords.shape == (n, 3) else None


def irc_ends(job_path: Path) -> tuple[Optional[str], Optional[str]]:
    """The forward and backward IRC end geometries (XYZ text); None for a missing or empty file."""
    ends = []
    for name in IRC_FILES:
        try:
            text = (Path(job_path) / name).read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        ends.append(text if text.strip() else None)
    return ends[0], ends[1]


def read_ts_json(job_path: Path) -> Optional[dict]:
    """The job folder's ``ts.json`` (qm/orca/ts_inputs.ts_json); None when missing or broken."""
    try:
        return json.loads((Path(job_path) / TS_JSON).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _stretches(xyz: np.ndarray, mode: np.ndarray, bonds: Iterable[Sequence[int]]) -> list[float]:
    out = []
    for i, j in bonds:
        e = xyz[j] - xyz[i]
        out.append(float((mode[j] - mode[i]) @ (e / np.linalg.norm(e))))
    return out


def active_bond_character(xyz: np.ndarray, mode: np.ndarray, active: Iterable[Sequence[int]],
                          union: Iterable[Sequence[int]]) -> float:
    """Norm of the mode's active-bond stretches over that of every union bond (design 1.9); 0 without stretch."""
    xyz, mode = np.asarray(xyz, dtype=float), np.asarray(mode, dtype=float)
    total = np.linalg.norm(_stretches(xyz, mode, union))
    return float(np.linalg.norm(_stretches(xyz, mode, active)) / total) if total > 0 else 0.0


def ts_mode_verdict(freqs: Sequence[float], modes: Sequence[np.ndarray], xyz: Optional[np.ndarray],
                    ts_json: dict) -> dict[str, bool]:
    """TS Mode: one imaginary mode, no other below the tolerance, character ≥ 0.4; Too Soft: that mode above the floor.

    *modes* are the imaginary modes' displacements, most negative first (``extract_imaginary_modes``).
    """
    imaginary = sorted(f for f in freqs if f < 0)
    floor, tolerance = ts_json["floor"], ts_json["tolerance"]
    if not imaginary or not modes or xyz is None or np.shape(xyz) != np.shape(modes[0]):
        return {TS_MODE: False, TS_MODE_SOFT: True}
    character = active_bond_character(xyz, modes[0], ts_json["active_bonds"], ts_json["union_bonds"])
    others_ok = all(f >= tolerance and f >= floor for f in imaginary[1:])
    return {TS_MODE: others_ok and character >= MIN_CHARACTER, TS_MODE_SOFT: imaginary[0] < floor}
