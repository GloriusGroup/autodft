"""config/default.toml lists every key at the dataclass default, and the README names every key."""

from __future__ import annotations

import dataclasses
import tomllib
from pathlib import Path

from autodft.config import _DEFAULT_CONFIG, Settings
from autodft.qm.orca.advanced import STAGE_KEYS

README = Path(__file__).resolve().parents[1] / "README.md"
# Read from [pipeline.optimization] only.
_OPTIMIZATION_ONLY = {"max_iter", "displacement"}


def _flatten(data: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in data.items():
        if isinstance(value, dict):
            out.update(_flatten(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def _used(key: str) -> bool:
    """Whether the code reads *key* (unused dataclass fields of a shared stage type are not listed)."""
    parts = key.split(".")
    if parts[0] == "advanced":
        return parts[2] in STAGE_KEYS[parts[1]]
    if parts[0] == "pipeline" and len(parts) == 3 and parts[2] in _OPTIMIZATION_ONLY:
        return parts[1] == "optimization"
    return True


def _code_defaults() -> dict:
    """Every key the code reads, unset (None) ones left out: TOML has no null."""
    return {k: v for k, v in _flatten(dataclasses.asdict(Settings())).items() if v is not None and _used(k)}


def test_default_toml_is_every_key_at_its_code_default():
    with open(_DEFAULT_CONFIG, "rb") as fh:
        assert _flatten(tomllib.load(fh)) == _code_defaults()


def test_the_readme_names_every_key():
    text = README.read_text()
    section = text[text.index("## Configure"):text.index("## Initialise")]
    keys = {k.split(".")[-1] for k in _flatten(dataclasses.asdict(Settings()))}
    # The breaker's window and min_samples share a row as `_window`, `_min_samples`.
    missing = sorted(k for k in keys if k not in section and k.removeprefix("failure_breaker") not in section)
    assert not missing, missing
