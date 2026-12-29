"""Options shared by the CLI commands."""

from __future__ import annotations

import json
from typing import Annotated, Optional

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


def loaded_settings(config: Optional[str]):
    """``load_cli_settings(config)``; a bad or missing config is printed and exits 1."""
    from rich.markup import escape

    from autodft.config import load_cli_settings

    try:
        return load_cli_settings(config)
    except (ValueError, OSError) as exc:  # TOMLDecodeError is a ValueError
        console.print(f"[red]{escape(str(exc))}[/red]", soft_wrap=True)
        raise typer.Exit(code=1)


def cli_settings(config: Optional[str]):
    """Settings of *config*, registered; exit 1 when controller.lock names another host (SQLite on NFS: one host only)."""
    from autodft.config import set_active_settings
    from autodft.controller_lock import describe, other_host

    settings = loaded_settings(config)
    holder = other_host(settings)
    if holder is not None:
        console.print(
            f"[red]The controller runs on {holder.get('host')}[/red] ({describe(holder)}); "
            "run this there, as the database may be opened from one host only."
        )
        raise typer.Exit(code=1)
    set_active_settings(settings)  # the library's verbs read these
    return settings


def cli_database(config: Optional[str]):
    """:func:`cli_settings` with the database bound to them, for the library's verbs."""
    from autodft.db import get_engine

    settings = cli_settings(config)
    get_engine(settings)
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


# --json prints exactly what the verb returns; Annotated, so a direct call defaults to False.
JsonFlag = Annotated[bool, typer.Option("--json", help="Print the result as JSON")]
DryRunFlag = Annotated[bool, typer.Option("--dry-run", help="Check and plan only; write nothing")]


def call(verb, *args, as_json: bool = False, refused: str = "", **kwargs):
    """``verb(*args, **kwargs)``, printed as JSON with *as_json*; a refusal is printed (its body and ``status``
    with *as_json*, else its rejected lines and *refused* + detail) and exits 1."""
    from rich.markup import escape

    from autodft.refusals import Refused, id_overflow

    try:
        try:
            result = verb(*args, **kwargs)
        except OverflowError as exc:
            raise id_overflow(exc) or exc
    except Refused as exc:
        if as_json:
            typer.echo(json.dumps({**exc.body(), "status": exc.status}))
        else:
            for line in exc.extra.get("rejected", []):
                console.print(f"[red]{escape(line['detail'] + ' — ' + line['smiles'])}[/red]")
            console.print(f"[red]{escape(refused + exc.detail)}[/red]")
        raise typer.Exit(code=1)
    if as_json:
        typer.echo(json.dumps(result))
    return result
