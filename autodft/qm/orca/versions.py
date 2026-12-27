"""Which ORCA a state runs on: its stored ``orca_version``, run by that version's ``[orca.versions]`` install."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from autodft.config import Settings

# State metadata key; every new submission stores it, so all states of a molecule run one version.
METADATA_KEY = "orca_version"
# The version of states stored before the key existed.
LEGACY_VERSION = "6.1"
_VERSION_RE = re.compile(r"\d+\.\d+")


@dataclass(frozen=True)
class Dialect:
    """What an ORCA major version needs differently; every job input is the same for all of them."""

    # orca_plot's interactive menu: plot type, grid intervals, generate, exit (7 adds "grid boundaries" as 5).
    plot_menu: tuple[int, int, int, int]


DIALECTS = {6: Dialect(plot_menu=(1, 4, 11, 12)), 7: Dialect(plot_menu=(1, 4, 12, 13))}


def dialect(version: str) -> Dialect:
    """The :class:`Dialect` of ORCA *version* (``"7.0"``)."""
    return DIALECTS[int(version.split(".")[0])]


def of(metadata: dict) -> str:
    """The ORCA version *metadata* (a state's or a request's) runs on."""
    return metadata.get(METADATA_KEY) or LEGACY_VERSION


def binary(settings: Settings, version: str) -> str:
    """The ORCA binary of *version*; ValueError when the config has none."""
    path = settings.orca.versions.get(version)
    if path is None:
        raise ValueError(f"ORCA {version} is not configured: add it to [orca.versions].")
    return path


def requested_error(version, settings: Settings) -> Optional[str]:
    """Why a submission cannot ask for ORCA *version*, or None."""
    if version in settings.orca.versions:
        return None
    return f"orca_version: {version!r} is not one of {', '.join(sorted(settings.orca.versions))}"


def check_config(settings: Settings) -> None:
    """Raise ValueError naming the first bad ``[orca]`` version setting."""
    orca = settings.orca
    if not orca.versions:
        raise ValueError("config orca.versions: needs at least one version, e.g. \"7.0\" = \"/path/to/orca\"")
    for version, path in orca.versions.items():
        if not _VERSION_RE.fullmatch(version):
            raise ValueError(f"config orca.versions: {version!r} is no major.minor version such as \"7.0\"")
        if not path:
            raise ValueError(f"config orca.versions.{version}: empty path")
        if int(version.split(".")[0]) not in DIALECTS:
            raise ValueError(f"config orca.versions: ORCA {version} is not supported "
                             f"(major versions {', '.join(map(str, sorted(DIALECTS)))})")
    if orca.default_version not in orca.versions:
        raise ValueError(f"config orca.default_version: {orca.default_version!r} is not in [orca.versions] "
                         f"({', '.join(sorted(orca.versions))})")

