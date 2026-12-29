"""autodft admin: the controller and the operator's commands, outside the verbs."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

import typer
from rich.console import Console
from sqlmodel import col, select

from autodft.cli.options import cli_settings, project_option, require_known_project, required_config_option
from autodft.cli.run import run
from autodft.db import get_session, init_db
from autodft.models.entrypoint import CalculationEntrypoint

logger = logging.getLogger(__name__)
console = Console()

app = typer.Typer(name="admin", help="The controller and the operator's commands, on the controller host.")
app.command("run")(run)


@app.command("init-db")
def init_database(
    config: str = required_config_option(),
) -> None:
    """Initialize database tables."""
    settings = cli_settings(config)
    init_db(settings)
    console.print(f"[green]Database initialized.[/green] ({settings.database_url})")
    console.print(f"  data_path   = {settings.data_path}")
    console.print(f"  comp_data   = {settings.comp_data_path}")
    console.print(f"  export_data = {settings.export_data_path}")
    logger.info("Database initialized: %s", settings.database_url)


@app.command("list-users")
def list_users(
    config: str = required_config_option(),
) -> None:
    """List the accounts, their role, and the prefix of their API key."""
    from autodft.models.user import User

    init_db(cli_settings(config))
    with get_session() as session:
        users = session.exec(select(User).order_by(col(User.username))).all()
        if not users:
            console.print("[yellow]No accounts.[/yellow]")
            return
        for user in users:
            seen = user.last_seen_at.strftime("%Y-%m-%d %H:%M") if user.last_seen_at else "never"
            flags = "admin" if user.is_admin else "user"
            if not user.active:
                flags += ", disabled"
            console.print(
                f"  {user.username:<16} {flags:<18} key {user.api_key_prefix}...  "
                f"last seen {seen}"
            )


@app.command("rotate-key")
def rotate_key(
    username: str = typer.Argument(..., help="Account whose key to replace"),
    config: str = required_config_option(),
) -> None:
    """Issue a new API key for an account, printing it once.

    This is the recovery path when a key is lost — the admin key included.
    It is deliberately local: it needs a shell on the controller and write
    access to the database, rather than a shared secret that would be a
    second, weaker way into every account.

    The old key, and every browser session signed in with it, stops
    working immediately.
    """
    from autodft import accounts

    init_db(cli_settings(config))
    with get_session() as session:
        user = accounts.get_user_by_username(session, username)
        if user is None:
            console.print(f"[red]No account named {username!r}.[/red]")
            raise typer.Exit(code=1)
        key = accounts.rotate_api_key(session, user)

    console.print(f"[green]New API key for {user.username}:[/green] {key}")
    console.print("[yellow]Shown once. The previous key is now invalid.[/yellow]")


@app.command("backfill-results")
def backfill_results(
    project: Optional[str] = project_option(),
    config: str = required_config_option(),
) -> None:
    """Store parsed results for successful jobs that have none, or an older parser's.

    Reads and parses each chunk before writing it, in one short transaction,
    so it is safe to run on the controller host while the controller keeps
    going. The database is SQLite on NFS, so only processes on the controller
    host may open it. Safe to repeat.
    """
    from autodft.extraction import results

    init_db(cli_settings(config))
    require_known_project(project)

    def _report(counts: dict) -> None:
        console.print(
            f"  stored {counts['stored']}, current {counts['current']}, "
            f"missing {counts['missing_output']}, unreadable {counts['unreadable']}"
        )

    counts = results.backfill(project=project, progress=_report)
    console.print(
        f"[green]Done.[/green] Stored {counts['stored']}, "
        f"[dim]{counts['current']} already current, "
        f"{counts['missing_output']} missing output, "
        f"{counts['unreadable']} unreadable.[/dim]"
    )
    logger.info("backfill-results: %s", counts)


@app.command()
def cleanup(
    days: int = typer.Option(30, "--days", help="Remove completed entries older than N days"),
    config: str = required_config_option(),
) -> None:
    """Clean up old completed entrypoints from the queue."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)

    with get_session(cli_settings(config)) as session:
        stmt = select(CalculationEntrypoint).where(
            col(CalculationEntrypoint.time_started).is_not(None),
            CalculationEntrypoint.time_created < cutoff,
        )
        old_entries = session.exec(stmt).all()

        if not old_entries:
            console.print(f"[yellow]No completed entries older than {days} days.[/yellow]")
            return

        count = len(old_entries)
        for entry in old_entries:
            session.delete(entry)
        session.commit()

    console.print(f"[green]Cleaned up {count} completed entrypoint(s) older than {days} days.[/green]")
    logger.info("Cleaned up %d completed entrypoints older than %d days", count, days)
