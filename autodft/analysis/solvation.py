"""Implicit solvation as written in an ORCA header: one parser for every analysis."""

from __future__ import annotations

import re
from typing import Optional

# A ``!`` keyword token: CPCM, CPCMC or SMD, with the solvent in parentheses if given.
MODEL_TOKEN_RE = re.compile(r"(CPCMC?|SMD)(?:\((.*)\))?", re.IGNORECASE)
# The solvent in any header form: "! CPCM(MeCN)", "! CPCMC(MeCN)", "! SMD(CH3CN)",
# '%cpcm smd true SMDsolvent "acetonitrile" end' or 'solvent = "MeCN"'.
_SOLVENT_RE = re.compile(
    r"(?:CPCMC?|SMD)\s*\(\s*[\"']?\s*([^)\"']+?)\s*[\"']?\s*\)"
    r"|SMDsolvent\s*[=\s]*[\"']?\s*([^\"'\s]+)"
    r"|\bsolvent\s*[=\s]+[\"']?\s*([^\"'\s]+)",
    re.IGNORECASE,
)
MECN_NAMES = frozenset({"acetonitrile", "acetonitril", "mecn", "ch3cn"})


def solvents(header: Optional[str]) -> list[str]:
    """Every solvent name *header* gives, lower case, in order."""
    return [next(g for g in m.groups() if g).strip().lower() for m in _SOLVENT_RE.finditer(header or "")]


def is_mecn(header: Optional[str]) -> bool:
    """Whether *header* solvates in acetonitrile."""
    return any(name in MECN_NAMES for name in solvents(header))
