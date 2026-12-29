"""The write verbs export, rerun and cancel: presenters over autodft.service."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape

from autodft import service
from autodft.api.identity import local_admin
from autodft.cli.options import (
    DryRunFlag, JsonFlag, call, cli_database, project_option, require_known_project, required_config_option,
)

console = Console()


def export(
    project: str = project_option(required=True),
    format: str = typer.Option("csv", "--format", help="csv, json, files, xlsx, photophysics or reactivity"),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o",
        help="csv/json: the output file (default: <export_data>/<owner>/<project>/<project>.<format>, "
             "<project>_all_conformers.<format> with --all-conformers); "
             "files: the export root, the tree going into <root>/<owner>/<project>/ (default: <export_data>)",
    ),
    all_conformers: bool = typer.Option(
        False, "--all-conformers", help="Every conformer, not only the reported one per state",
    ),
    keep_gbw: bool = typer.Option(False, "--keep-gbw", help="files: also copy singlepoint .gbw files"),
    config: str = required_config_option(),
    as_json: JsonFlag = False,
) -> None:
    """Export a project in this process (service.export); files replaces its export tree ("Export Project")."""
    if keep_gbw and format != "files":
        raise typer.BadParameter("--keep-gbw is for --format files")
    cli_database(config)
    require_known_project(project)
    job = call(service.export, local_admin(), project, format, wait=True, all_conformers=all_conformers,
               keep_gbw=keep_gbw, output=str(output) if output is not None else None, as_json=as_json)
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


def rerun(
    task: Optional[int] = typer.Option(None, "--task", help="A failed task back to created"),
    force: bool = typer.Option(
        False, "--force", help="With --task: any status; delete its jobs and every task built on its results",
    ),
    project: Optional[str] = project_option(),
    reaction: Optional[int] = typer.Option(
        None, "--reaction", help="A failed TS reaction, restarted at its failed stage",
    ),
    all_projects: bool = typer.Option(False, "--all", help="Every project's failed tasks"),
    config: str = required_config_option(),
    dry_run: DryRunFlag = False,
    as_json: JsonFlag = False,
) -> None:
    """Rerun a task, a TS reaction, or the failed tasks of --project or --all (service.rerun).

    A task is refused, and skipped in bulk, while one of its jobs is in SLURM or its project is archived or has an
    archive/export job running; transition-state tasks are left to their reaction's rerun."""
    if (task is not None) + (reaction is not None) + (project is not None and reaction is None) + all_projects != 1:
        raise typer.BadParameter("give one of --task, --project, --reaction (of --project if given) or --all")
    if force and task is None:
        raise typer.BadParameter("--force is for --task")
    cli_database(config)
    if reaction is None:
        require_known_project(project)
    found = call(service.rerun, local_admin(), task_id=task, project=project, reaction_id=reaction,
                 all_projects=all_projects, force=force, dry_run=dry_run, as_json=as_json,
                 refused=f"Task #{task} not reset: " if task is not None else "")
    if as_json:
        return
    if task is not None:
        deleted = found["deleted"]
        if force:
            console.print(f"  {'would delete' if dry_run else 'deleted'} {deleted['tasks']} dependent task(s), "
                          f"{deleted['jobs']} job(s), {deleted['geometries']} geometries, "
                          f"{deleted.get('folders_removed', deleted.get('folders'))} folder(s)")
        for folder in deleted.get("orphaned_dirs", []):
            console.print(f"  [yellow]could not delete {folder}[/yellow]")
        console.print(f"[green]Task #{task} {'would be reset' if dry_run else 'reset'}[/green] to created.")
        return
    if reaction is not None:
        console.print(f"[green]Reaction #{reaction} {'would be restarted' if dry_run else 'restarted'}.[/green]")
        return
    skipped = found["skipped"]
    console.print(f"[green]{'Would requeue' if dry_run else 'Requeued'} {len(found['reset'])} failed task(s)"
                  f"{f' (project={project})' if project else ''}.[/green]")
    if skipped["in_slurm"]:
        console.print(f"[yellow]Skipped {skipped['in_slurm']} with a job in SLURM or not yet judged.[/yellow]")
    if skipped["blocked"]:
        console.print(f"[yellow]Skipped {skipped['blocked']} of an archived project or one with an "
                      "archive/export job running.[/yellow]")
    if skipped["ts"]:
        console.print(f"[yellow]Skipped {skipped['ts']} transition-state task(s); rerun their --reaction.[/yellow]")


def cancel(
    molecule: Optional[int] = typer.Option(None, "--molecule", help="A molecule"),
    project: Optional[str] = project_option(),
    reaction: Optional[int] = typer.Option(
        None, "--reaction", help="A TS reaction with its host (of --project if given)",
    ),
    confirm: Optional[str] = typer.Option(
        None, "--confirm", help="Delete: the molecule's SMILES, the project's owner/project or the reaction SMILES",
    ),
    delete_exports: bool = typer.Option(False, "--delete-exports", help="A project's export folder too"),
    config: str = required_config_option(),
    as_json: JsonFlag = False,
) -> None:
    """Delete a molecule, a project or a TS reaction (service.cancel); without --confirm, show what would go.

    Rows, SLURM jobs and files; irreversible."""
    if (molecule is not None) + (reaction is not None) + (project is not None and reaction is None) != 1:
        raise typer.BadParameter("give one of --molecule, --project or --reaction (of --project if given)")
    if delete_exports and (molecule is not None or reaction is not None):
        raise typer.BadParameter("--delete-exports is for --project")
    cli_database(config)
    if reaction is None:
        require_known_project(project)
    found = call(service.cancel, local_admin(), molecule_id=molecule, project=project, reaction_id=reaction,
                 confirm=confirm, dry_run=confirm is None, delete_exports=delete_exports, as_json=as_json)
    if as_json:
        return
    rows = ", ".join(f"{n} {table}" for table, n in found["rows"].items())
    if confirm is None:
        files = found["files"]
        console.print(f"Would delete {rows}; files {files.get('total_human', files.get('human'))}.")
        console.print(f"Delete with --confirm {escape(repr(found['confirmation_required']))}.")
        return
    console.print(f"[green]Deleted[/green] {rows}; freed {found['freed_human']}, "
                  f"{found['jobs_cancelled']} SLURM job(s) cancelled.")
    if found.get("scancel_warning"):
        console.print(f"[yellow]{escape(found['scancel_warning'])}[/yellow]")
