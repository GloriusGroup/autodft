"""Options shared by the CLI commands."""

from __future__ import annotations

from typing import Optional

import typer
from rich.console import Console

console = Console()


def config_option():
    """--config for the read-only commands; None loads config.REPO_CONFIG."""
    return typer.Option(
        None, "--config",
        help="Path to config TOML file (default: config/reaction.toml of this checkout, whatever the cwd)",
    )


def required_config_option():
    """--config with no default, for every command that writes or serves the database."""
    return typer.Option(..., "--config", help="Path to config TOML file (required)")


def cli_settings(config: Optional[str]):
    """Settings of *config*, registered; exit 1 when controller.lock names another host (SQLite on NFS: one host only)."""
    from autodft.config import load_cli_settings, set_active_settings
    from autodft.controller_lock import describe, other_host

    settings = load_cli_settings(config)
    holder = other_host(settings)
    if holder is not None:
        console.print(
            f"[red]The controller runs on {holder.get('host')}[/red] ({describe(holder)}); "
            "run this there, as the database may be opened from one host only."
        )
        raise typer.Exit(code=1)
    set_active_settings(settings)  # the library's verbs read these
    return settings


def project_option(required: bool = False):
    """--project, named as owner/project."""
    return typer.Option(
        ... if required else None, "--project",
        help="Project as owner/project, e.g. admin/phenols",
    )


def require_known_project(project: Optional[str]) -> None:
    """Exit 1 on a bare --project (no owner/) that names no project: it would silently match nothing."""
    if project is None or "/" in project:
        return
    from sqlmodel import select

    from autodft.db import get_session
    from autodft.models.molecule import Molecule

    with get_session() as session:
        known = session.exec(select(Molecule.id).where(Molecule.project_name == project).limit(1)).first()
    if known is None:
        console.print(f"[red]No project {project!r}.[/red] Name it as owner/project, e.g. admin/{project}.")
        raise typer.Exit(code=1)
