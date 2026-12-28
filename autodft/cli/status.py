"""Query pipeline status with Rich tables: presenters over autodft.service status and search."""

from __future__ import annotations

from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from autodft import service
from autodft.api.identity import local_admin
from autodft.cli.options import JsonFlag, call, cli_database, config_option, project_option, require_known_project
from autodft.models.enums import TaskStatus

console = Console()

app = typer.Typer(name="status", help="Query pipeline status.")


_TASK_STYLES = {
    TaskStatus.created.value: "dim",
    TaskStatus.pending.value: "cyan",
    TaskStatus.successful.value: "green",
    TaskStatus.failed.value: "red",
}
_SLURM_STYLES = {
    "RUNNING": "cyan",
    "PENDING": "yellow",
    "COMPLETED": "green",
    "FAILED": "red",
    "TIMEOUT": "red",
    "CANCELLED": "red",
}


def _styled(value: str, style: str) -> str:
    """*value* escaped for Rich markup, wrapped in *style* when there is one."""
    return f"[{style}]{escape(value)}[/{style}]" if style else escape(value)


def _minute(iso: Optional[str]) -> str:
    """An ISO timestamp as ``YYYY-MM-DD HH:MM``."""
    return iso[:16].replace("T", " ") if iso else ""


def _table(title: str, columns: list[str], rows: list[list[str]], right: tuple[str, ...] = ()) -> None:
    table = Table(title=title)
    for column in columns:
        table.add_column(column, justify="right" if column in right else "left")
    for row in rows:
        table.add_row(*row)
    console.print(table)


def _search(as_json: bool, kind: str, empty: str, **filters) -> list[dict]:
    items = call(service.search, local_admin(), kind, as_json=as_json, **filters)["items"]
    if not items and not as_json:
        console.print(f"[yellow]{empty}[/yellow]")
    return [] if as_json else items


@app.command()
def overview(
    config: Optional[str] = config_option(),
    as_json: JsonFlag = False,
) -> None:
    """Show an overall summary of the pipeline (service.status)."""
    cli_database(config)
    found = call(service.status, local_admin(), as_json=as_json)
    if as_json:
        return
    tasks, groups = found["tasks"], found["job_groups"]
    _table("Pipeline Overview", ["Metric", "Count"], [
        ["Molecules", str(found["molecules"])],
        ["Active tasks", str(tasks["created"] + tasks["pending"])],
        ["Running jobs", str(groups["running"])],
        ["Pending jobs", str(groups["pending"])],
        ["Failed tasks", str(tasks["failed"])],
        ["Queue length", str(found["queue_length"])],
    ], right=("Count",))


@app.command()
def molecules(
    project: Optional[str] = project_option(),
    limit: int = typer.Option(20, "--limit", help="Maximum number of rows to show"),
    config: Optional[str] = config_option(),
    as_json: JsonFlag = False,
) -> None:
    """List molecules in the database (service.search molecules)."""
    cli_database(config)
    require_known_project(project)
    rows = _search(as_json, "molecules", "No molecules found.", project=project, limit=limit)
    if rows:
        _table("Molecules", ["ID", "SMILES", "Project", "Created"], [
            [str(m["id"]), escape(m["smiles"]), escape(m["project_name"]), _minute(m["created_at"])] for m in rows
        ], right=("ID",))


@app.command()
def tasks(
    status: Optional[str] = typer.Option(None, "--status", help="Filter by task status"),
    task_type: Optional[str] = typer.Option(None, "--type", help="Filter by task type"),
    limit: int = typer.Option(20, "--limit", help="Maximum number of rows to show"),
    config: Optional[str] = config_option(),
    as_json: JsonFlag = False,
) -> None:
    """List computation tasks (service.search tasks)."""
    cli_database(config)
    rows = _search(as_json, "tasks", "No tasks found.", status=status, type=task_type, limit=limit)
    if rows:
        _table("Computation Tasks", ["ID", "Type", "Status", "State ID", "Updated"], [
            [str(t["id"]), t["task_type"], _styled(t["status"], _TASK_STYLES.get(t["status"], "")),
             str(t["state_id"]), _minute(t["updated_at"])] for t in rows
        ], right=("ID", "State ID"))


@app.command()
def jobs(
    status: Optional[str] = typer.Option(None, "--status", help="Filter by SLURM status"),
    task_id: Optional[int] = typer.Option(None, "--task-id", help="Filter by task ID"),
    limit: int = typer.Option(20, "--limit", help="Maximum number of rows to show"),
    config: Optional[str] = config_option(),
    as_json: JsonFlag = False,
) -> None:
    """List SLURM jobs (service.search jobs)."""
    cli_database(config)
    rows = _search(as_json, "jobs", "No jobs found.", status=status.upper() if status else None,
                   task_id=task_id, limit=limit)
    if rows:
        _table("Computation Jobs", ["ID", "Task ID", "Attempt", "SLURM ID", "SLURM Status", "Success", "Fail Reason"], [
            [str(j["id"]), str(j["task_id"]), str(j["attempt"]), str(j["slurm_jobid"]) if j["slurm_jobid"] else "-",
             _styled(j["slurm_status"] or "-", _SLURM_STYLES.get(j["slurm_status"] or "", "")),
             {True: "[green]yes[/green]", False: "[red]no[/red]"}.get(j["success"], ""),
             escape((j["fail_reason"] or "-")[:40])] for j in rows
        ], right=("ID", "Task ID", "Attempt", "SLURM ID"))


@app.command()
def molecule(
    molecule_id: int = typer.Argument(..., help="Molecule ID to inspect"),
    config: Optional[str] = config_option(),
    as_json: JsonFlag = False,
) -> None:
    """Show details for a specific molecule (service.status of the molecule)."""
    cli_database(config)
    found = call(service.status, local_admin(), molecule_id=molecule_id, as_json=as_json)
    if as_json:
        return
    mol = found["molecule"]
    console.print(f"\n[bold]Molecule #{mol['id']}[/bold]")
    console.print(f"  SMILES:   {escape(mol['smiles'])}")
    console.print(f"  Project:  {escape(mol['project'])}")
    console.print(f"  Created:  {mol['created_at']}")
    if not mol["states"]:
        console.print("  [dim]No states found.[/dim]")
        return
    _table("States", ["ID", "Description", "Multiplicity", "Charge"], [
        [str(s["id"]), escape(s["label"]), str(s["multiplicity"]), str(s["charge"])] for s in mol["states"]
    ], right=("ID", "Multiplicity", "Charge"))
    if found["tasks"]:
        _table("Tasks", ["ID", "Type", "Status", "State ID"], [
            [str(t["id"]), t["type"], _styled(t["status"], _TASK_STYLES.get(t["status"], "")), str(t["state_id"])]
            for t in found["tasks"]
        ], right=("ID", "State ID"))


@app.command()
def queue(
    limit: int = typer.Option(20, "--limit", help="Maximum number of rows to show"),
    config: Optional[str] = config_option(),
    as_json: JsonFlag = False,
) -> None:
    """Show the waiting entrypoints, most urgent first (service.search queue)."""
    cli_database(config)
    rows = _search(as_json, "queue", "Queue is empty.", limit=limit)
    if rows:
        _table("Entrypoint Queue", ["ID", "SMILES", "Priority", "Created"], [
            [str(e["id"]), escape(e["smiles"][:40] + ("..." if len(e["smiles"]) > 40 else "")), str(e["priority"]),
             _minute(e["time_created"])] for e in rows
        ], right=("ID", "Priority"))
