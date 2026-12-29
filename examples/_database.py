"""Open the pipeline database from an example the way the CLI does.

The config is never guessed: pass ``config_path``, or set ``AUTODFT_CONFIG``
to the TOML you give the CLI as ``--config`` (read by the examples only).

SQLite on NFS may be opened from one host only: like every CLI command, this
refuses when ``<data_path>/controller.lock`` names another host.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from autodft.config import Settings, load_cli_settings, set_active_settings
from autodft.controller_lock import describe, other_host
from autodft.db import get_engine, init_db


def open_database(config_path: Optional[Path] = None, create: bool = False) -> Settings:
    """Settings of *config_path* (else ``$AUTODFT_CONFIG``), registered, with the database bound;
    *create* also creates missing tables."""
    config_path = config_path or os.environ.get("AUTODFT_CONFIG")
    if not config_path:
        raise SystemExit("Set AUTODFT_CONFIG to your config TOML (the one you pass the CLI as --config), "
                         "or pass config_path.")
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
