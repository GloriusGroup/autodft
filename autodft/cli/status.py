"""The read verbs status, search and results: Rich presenters over autodft.service."""

from __future__ import annotations

import functools
import json
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from autodft import service
from autodft.api.identity import local_admin
from autodft.cli.options import JsonFlag, call, cli_database, config_option, project_option, require_known_project
from autodft.models.enums import TaskStatus
from autodft.service import ResultView, SearchKind

console = Console()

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


def _json(found) -> None:
    """*found* as indented JSON, for the payloads without a table."""
    console.print_json(json.dumps(found))


def _overview(found: dict) -> None:
    tasks, groups = found["tasks"], found["job_groups"]
    _table("Pipeline Overview", ["Metric", "Count"], [
        ["Molecules", str(found["molecules"])],
        ["Active tasks", str(tasks["created"] + tasks["pending"])],
        ["Running jobs", str(groups["running"])],
        ["Pending jobs", str(groups["pending"])],
        ["Failed tasks", str(tasks["failed"])],
        ["Queue length", str(found["queue_length"])],
    ], right=("Count",))


def _progress(project: str, found: dict) -> None:
    total, started = found["submission_progress"]["total"], found["submission_progress"]["started"]
    total_mol, succ_mol = found["success_rate"]["total_molecules"], found["success_rate"]["successful_molecules"]
    rows = [["Entrypoints submitted", f"{started}/{total} ({f'{started/total*100:.1f}%' if total else 'N/A'})"],
            ["Molecules fully successful",
             f"{succ_mol}/{total_mol} ({f'{succ_mol/total_mol*100:.1f}%' if total_mol else 'N/A'})"]]
    ts = found.get("transition_states")
    if ts:  # a live reaction with an archived host is archived
        rows.append(["Transition-state reactions",
                     f"{ts['in_flight']} running, {ts['successful']} successful, "
                     f"{ts['failed']} failed of {ts['total']}"])
    _table(f"Project: {escape(project)}", ["Metric", "Value"], rows)


def _molecule(found: dict) -> None:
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


def status(
    project: Optional[str] = project_option(),
    molecule: Optional[int] = typer.Option(None, "--molecule", help="A molecule with its states and tasks"),
    reaction: Optional[int] = typer.Option(None, "--reaction", help="A TS reaction (of --project if given)"),
    operation: Optional[int] = typer.Option(None, "--operation", help="A background export or archive"),
    view: str = typer.Option("summary", "--view", help="With --project: summary, molecules or extend"),
    config: Optional[str] = config_option(),
    as_json: JsonFlag = False,
) -> None:
    """The pipeline overview, or a project's progress, a molecule, a reaction or an operation (service.status)."""
    cli_database(config)
    if reaction is None:
        require_known_project(project)
    found = call(service.status, local_admin(), project=project, molecule_id=molecule, reaction_id=reaction,
                 operation_id=operation, view=view, as_json=as_json)
    if as_json:
        return
    if reaction is not None or operation is not None or view != "summary":
        _json(found)
    elif molecule is not None:
        _molecule(found)
    elif project is not None:
        _progress(project, found)
    else:
        _overview(found)


def _molecules(rows: list[dict]) -> None:
    _table("Molecules", ["ID", "SMILES", "Project", "Created"], [
        [str(m["id"]), escape(m["smiles"]), escape(m["project_name"]), _minute(m["created_at"])] for m in rows
    ], right=("ID",))


def _tasks(rows: list[dict]) -> None:
    _table("Computation Tasks", ["ID", "Type", "Status", "State ID", "Updated"], [
        [str(t["id"]), t["task_type"], _styled(t["status"], _TASK_STYLES.get(t["status"], "")),
         str(t["state_id"]), _minute(t["updated_at"])] for t in rows
    ], right=("ID", "State ID"))


def _jobs(rows: list[dict]) -> None:
    _table("Computation Jobs", ["ID", "Task ID", "Attempt", "SLURM ID", "SLURM Status", "Success", "Fail Reason"], [
        [str(j["id"]), str(j["task_id"]), str(j["attempt"]), str(j["slurm_jobid"]) if j["slurm_jobid"] else "-",
         _styled(j["slurm_status"] or "-", _SLURM_STYLES.get(j["slurm_status"] or "", "")),
         {True: "[green]yes[/green]", False: "[red]no[/red]"}.get(j["success"], ""),
         escape((j["fail_reason"] or "-")[:40])] for j in rows
    ], right=("ID", "Task ID", "Attempt", "SLURM ID"))


def _queue(rows: list[dict]) -> None:
    _table("Entrypoint Queue", ["ID", "SMILES", "Priority", "Created"], [
        [str(e["id"]), escape(e["smiles"][:40] + ("..." if len(e["smiles"]) > 40 else "")), str(e["priority"]),
         _minute(e["time_created"])] for e in rows
    ], right=("ID", "Priority"))


def _reactions(rows: list[dict]) -> None:
    _table("Transition states", ["#", "Reaction", "M", "Stage", "Status", "NEB", "ΔG‡ fwd", "ΔG‡ rev", "Note"], [
        [str(r["id"]), escape(r["reaction"] or ""), str(r["multiplicity"]), r["stage"], r["status"], r["neb_level"],
         *[f"{v:.1f}" if v is not None else "-" for v in (r["summary"]["dG_fwd_kcal"], r["summary"]["dG_rev_kcal"])],
         escape(r["error"] or r["flag"] or "")] for r in rows
    ])


def _scalars(kind: str, rows: list[dict]) -> None:
    """A table of the scalar fields, for the kinds without their own."""
    columns = [k for k, v in rows[0].items() if v is None or isinstance(v, (str, int, float))]
    _table(kind.replace("_", " ").capitalize(), columns, [[escape(str(r.get(c, ""))) for c in columns] for r in rows])


_TABLES = {"molecules": _molecules, "tasks": _tasks, "jobs": _jobs, "queue": _queue, "reactions": _reactions}


def search(
    kind: str = typer.Argument(..., help=f"One of: {', '.join(SearchKind.__args__)}"),
    project: Optional[str] = project_option(),
    status: Optional[str] = typer.Option(None, "--status", help="Task status, SLURM status of jobs, or all (headers)"),
    type: Optional[str] = typer.Option(None, "--type", help="Task type, or header kind"),
    task: Optional[int] = typer.Option(None, "--task", help="Jobs of this task"),
    limit: int = typer.Option(20, "--limit", help="Maximum number of rows to show"),
    offset: int = typer.Option(0, "--offset", help="Rows to skip"),
    config: Optional[str] = config_option(),
    as_json: JsonFlag = False,
) -> None:
    """List the rows of one kind (service.search)."""
    cli_database(config)
    require_known_project(project)
    if kind == "jobs" and status:
        status = status.upper()
    found = call(service.search, local_admin(), kind, project=project, status=status, type=type, task_id=task,
                 limit=limit, offset=offset, as_json=as_json)
    if as_json:
        return
    rows = found["items"]
    if not rows:
        console.print("[yellow]Queue is empty.[/yellow]" if kind == "queue" else
                      f"[yellow]No {kind.replace('_', ' ')} found.[/yellow]")
        return
    _TABLES.get(kind, functools.partial(_scalars, kind))(rows)
    if found["total"] > offset + len(rows):
        console.print(f"[dim]{len(rows)} of {found['total']} shown; see --limit and --offset.[/dim]")


def results(
    project: str = project_option(required=True),
    view: str = typer.Option(..., "--view", help=f"One of: {', '.join(ResultView.__args__)}"),
    molecule: Optional[int] = typer.Option(None, "--molecule", help="conformers, photophysics: of this molecule"),
    task: Optional[int] = typer.Option(None, "--task", help="conformers, file: of this task"),
    file: Optional[str] = typer.Option(None, "--file", help="With --view file: out, xyz, eldens or spindens "
                                       "(of --task); out, mep, irc or interp (of --reaction)"),
    reaction: Optional[int] = typer.Option(None, "--reaction",
                                           help="file: of this reaction (of its host --task if given)"),
    operation: Optional[int] = typer.Option(None, "--operation", help="file: the file of this finished export"),
    config: Optional[str] = config_option(),
    as_json: JsonFlag = False,
) -> None:
    """A project's results, or a task's, reaction's or export's file (service.results)."""
    cli_database(config)
    require_known_project(project)
    found = call(service.results, local_admin(), project, view, molecule_id=molecule, task_id=task, file=file,
                 reaction_id=reaction, operation_id=operation, as_json=as_json)
    if as_json:
        return
    if view == "file":
        console.print(f"{found['path']} ({found['bytes']} bytes)")
    else:
        _json(found)
