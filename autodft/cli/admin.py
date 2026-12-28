"""Admin operations for the AutoDFT pipeline."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from sqlmodel import col, select

from autodft import service
from autodft.api.identity import local_admin
from autodft.cli.options import (
    DryRunFlag, JsonFlag, call, cli_database, cli_settings, config_option, project_option, require_known_project,
    required_config_option,
)
from autodft.db import get_session, init_db
from autodft.models.entrypoint import CalculationEntrypoint

logger = logging.getLogger(__name__)
console = Console()

app = typer.Typer(name="admin", help="Admin operations for the pipeline.")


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


@app.command("reset-task")
def reset_task(
    task_id: int = typer.Argument(..., help="ID of the task to reset"),
    force: bool = typer.Option(
        False, "--force",
        help="Any status: delete the task's jobs and every task built on its results, then re-run it",
    ),
    config: str = required_config_option(),
    dry_run: DryRunFlag = False,
    as_json: JsonFlag = False,
) -> None:
    """Reset a failed task to 'created' (service.rerun). Refused while one of its jobs is in SLURM, or
    its project is archived or has an archive/export job running."""
    cli_database(config)
    found = call(service.rerun, local_admin(), task_id=task_id, force=force, dry_run=dry_run, as_json=as_json,
                 refused=f"Task #{task_id} not reset: ")
    if as_json:
        return
    deleted = found["deleted"]
    if force:
        console.print(f"  {'would delete' if dry_run else 'deleted'} {deleted['tasks']} dependent task(s), "
                      f"{deleted['jobs']} job(s), {deleted['geometries']} geometries, "
                      f"{deleted.get('folders_removed', deleted.get('folders'))} folder(s)")
    for folder in deleted.get("orphaned_dirs", []):
        console.print(f"  [yellow]could not delete {folder}[/yellow]")
    console.print(f"[green]Task #{task_id} {'would be reset' if dry_run else 'reset'}[/green] to created.")


@app.command("requeue-failed")
def requeue_failed(
    project: Optional[str] = project_option(),
    config: str = required_config_option(),
    dry_run: DryRunFlag = False,
    as_json: JsonFlag = False,
) -> None:
    """Requeue all failed tasks back to 'created' status (service.rerun), except those with a job in SLURM
    or not yet judged, or of an archived project or one with an archive/export job running.
    Transition-state tasks are left to their reaction's retry."""
    cli_database(config)
    require_known_project(project)
    found = call(service.rerun, local_admin(), project=project, all_projects=project is None, dry_run=dry_run,
                 as_json=as_json)
    if as_json:
        return
    skipped = found["skipped"]
    project_msg = f" (project={project})" if project else ""
    console.print(f"[green]{'Would requeue' if dry_run else 'Requeued'} {len(found['reset'])} failed task(s)"
                  f"{project_msg}.[/green]")
    if skipped["in_slurm"]:
        console.print(f"[yellow]Skipped {skipped['in_slurm']} with a job in SLURM or not yet judged.[/yellow]")
    if skipped["blocked"]:
        console.print(f"[yellow]Skipped {skipped['blocked']} of an archived project or one with an "
                      "archive/export job running.[/yellow]")
    if skipped["ts"]:
        console.print(f"[yellow]Skipped {skipped['ts']} transition-state task(s); use the reaction's retry.[/yellow]")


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


def _export(project: str, format: str, output: Optional[Path], config: str, as_json: bool, **options) -> None:
    """service.export in this process (wait), for *project* as owner/project."""
    cli_database(config)
    require_known_project(project)
    job = call(service.export, local_admin(), project, format, wait=True,
               output=str(output) if output is not None else None, as_json=as_json, **options)
    result = job["result"] or {}
    if as_json:
        pass
    elif job["error"]:
        console.print(f"[red]{escape(job['error'])}[/red]")
    elif result.get("message"):
        console.print(f"[yellow]{escape(result['message'])}[/yellow]")
    elif format == "files":
        console.print(f"[green]Exported {result['files_copied']} files of {result['molecules']} molecules "
                      f"to {result['root']}[/green]")
    else:
        console.print(f"[green]Exported to {result['path']}[/green]")
    if job["error"]:
        raise typer.Exit(code=1)


@app.command()
def export(
    project: str = project_option(required=True),
    format: str = typer.Option("csv", "--format", help="csv, json, xlsx, photophysics or reactivity"),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o",
        help="Output file of csv or json (default: <export_data>/<owner>/<project>/<project>.<format>)",
    ),
    config: str = required_config_option(),
    all_conformers: bool = typer.Option(False, "--all-conformers", help="Include all conformers (not just primary)"),
    as_json: JsonFlag = False,
) -> None:
    """Export a project's results in this process (service.export, reads ORCA output files)."""
    _export(project, format, output, config, as_json, all_conformers=all_conformers)


@app.command("export-files")
def export_files(
    project: str = project_option(required=True),
    output_dir: Optional[Path] = typer.Option(
        None, "--output-dir", "-o",
        help="Export root; the tree goes into <root>/<owner>/<project>/ (default: <export_data>)",
    ),
    config: str = required_config_option(),
    all_conformers: bool = typer.Option(
        False, "--all-conformers", help="Every conformer, not only the reported one per state",
    ),
    keep_gbw: bool = typer.Option(False, "--keep-gbw", help="Copy singlepoint .gbw files"),
    as_json: JsonFlag = False,
) -> None:
    """Write the export tree ("Export Project"): summary files and molecules/<id>/, replacing a previous one."""
    _export(project, "files", output_dir, config, as_json, all_conformers=all_conformers, keep_gbw=keep_gbw)


@app.command("progress")
def progress(
    project: str = project_option(required=True),
    config: Optional[str] = config_option(),
    as_json: JsonFlag = False,
) -> None:
    """Show submission progress and success rate for a project (service.status)."""
    from rich.table import Table

    cli_database(config)
    require_known_project(project)
    found = call(service.status, local_admin(), project=project, as_json=as_json)
    if as_json:
        return

    table = Table(title=f"Project: {project}")
    table.add_column("Metric", style="bold")
    table.add_column("Value")

    total, started = found["submission_progress"]["total"], found["submission_progress"]["started"]
    pct = f"{started/total*100:.1f}%" if total > 0 else "N/A"
    table.add_row("Entrypoints submitted", f"{started}/{total} ({pct})")

    total_mol, succ_mol = found["success_rate"]["total_molecules"], found["success_rate"]["successful_molecules"]
    spct = f"{succ_mol/total_mol*100:.1f}%" if total_mol > 0 else "N/A"
    table.add_row("Molecules fully successful", f"{succ_mol}/{total_mol} ({spct})")

    ts = found.get("transition_states")
    if ts:  # a live reaction with an archived host is archived
        table.add_row("Transition-state reactions",
                      f"{ts['in_flight']} running, {ts['successful']} successful, {ts['failed']} failed of {ts['total']}")

    console.print(table)
