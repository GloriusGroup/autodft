"""Open the pipeline database from an example the way the CLI does.

SQLite on NFS may be opened from one host only: like every CLI command, this
refuses when ``<data_path>/controller.lock`` names another host.
"""

from __future__ import annotations

from pathlib import Path

from autodft.config import Settings, load_cli_settings, set_active_settings
from autodft.controller_lock import describe, other_host
from autodft.db import get_engine, init_db

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "reaction.toml"


def open_database(config_path: Path = CONFIG_PATH, create: bool = False) -> Settings:
    """Settings of *config_path*, registered, with the database bound; *create* also creates missing tables."""
    settings = load_cli_settings(config_path)
    holder = other_host(settings)
    if holder is not None:
        raise SystemExit(
            f"The controller runs on {holder.get('host')} ({describe(holder)}); run this there, "
            "as the database may be opened from one host only."
        )
    set_active_settings(settings)  # the library's verbs read these
    if create:
        init_db(settings)
    else:
        get_engine(settings)
    return settings
