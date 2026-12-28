"""Create and list transition-state reactions (D20: lists go through the CLI or the API)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from autodft import service
from autodft.api.identity import local_admin
from autodft.cli.options import (
    DryRunFlag, JsonFlag, call, cli_database, cli_settings, config_option, project_option, require_known_project,
    required_config_option,
)
from autodft.db import init_db
from autodft.schemas import Submission

console = Console()

app = typer.Typer(name="ts", help="Transition-state reactions between a project's species.")

CSV_COLUMNS = ("reactants", "products", "multiplicity", "mapped_smiles")


def _ids(text: str, what: str) -> list[int]:
    """State ids separated by commas, semicolons or spaces."""
    try:
        ids = [int(part) for part in text.replace(";", ",").replace(" ", ",").split(",") if part]
    except ValueError:
        raise typer.BadParameter(f"{what} must be state ids, e.g. 12,15") from None
    if not 1 <= len(ids) <= 2:
        raise typer.BadParameter(f"{what}: one or two state ids")
    return ids


def _read_csv(path: Path) -> list[dict]:
    """One reaction per row; columns reactants, products and optionally multiplicity, mapped_smiles."""
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"reactants", "products"} - set(reader.fieldnames or [])
        if missing:
            raise typer.BadParameter(f"{path} lacks the column(s) {', '.join(sorted(missing))}")
        specs = []
        for n, row in enumerate(reader, 2):
            mult = (row.get("multiplicity") or "").strip()
            try:
                specs.append({"reactants": _ids(row["reactants"] or "", f"line {n} reactants"),
                              "products": _ids(row["products"] or "", f"line {n} products"),
                              "multiplicity": int(mult) if mult else None,
                              "mapped_smiles": (row.get("mapped_smiles") or "").strip() or None})
            except ValueError:
                raise typer.BadParameter(f"line {n}: multiplicity must be an integer") from None
    if not specs:
        raise typer.BadParameter(f"{path} holds no reaction")
    return specs


def _qualified(project: str, user: str) -> str:
    return project if "/" in project else f"{user}/{project}"


@app.command("create")
def create(
    project: str = typer.Option(..., "--project", help="Project as owner/project (bare: --user's)"),
    reactants: Optional[str] = typer.Option(None, "--reactants", help="Reactant state ids, e.g. 12,15"),
    products: Optional[str] = typer.Option(None, "--products", help="Product state ids, e.g. 31"),
    mult: Optional[int] = typer.Option(None, "--mult", help="TS multiplicity (default: the lowest allowed)"),
    mapped_smiles: Optional[str] = typer.Option(None, "--mapped-smiles", help="Atom-mapped reaction SMILES"),
    csv_file: Optional[Path] = typer.Option(
        None, "--csv", help=f"One reaction per row, columns {', '.join(CSV_COLUMNS)} (reactants/products quoted)",
    ),
    user: str = typer.Option("admin", "--user", help="Owner of a bare --project"),
    config: str = required_config_option(),
    dry_run: DryRunFlag = False,
    as_json: JsonFlag = False,
) -> None:
    """Create one reaction, or every reaction of --csv; all or none, checked as POST /api/projects/{name}/ts."""
    if csv_file is not None and (reactants or products or mult or mapped_smiles):
        raise typer.BadParameter("--csv takes no --reactants, --products, --mult or --mapped-smiles")
    if csv_file is None and not (reactants and products):
        raise typer.BadParameter("give --reactants and --products, or --csv")
    specs = _read_csv(csv_file) if csv_file is not None else [
        {"reactants": _ids(reactants, "--reactants"), "products": _ids(products, "--products"),
         "multiplicity": mult, "mapped_smiles": mapped_smiles}]
    init_db(cli_settings(config))
    qualified = _qualified(project, user)
    try:
        spec = Submission(project=qualified, reactions=specs)
    except ValidationError as exc:
        raise typer.BadParameter(str(exc)) from None
    ids = call(service.submit, local_admin(), spec, dry_run=dry_run, as_json=as_json,
               refused="Nothing created: ")["reactions"]
    if as_json:
        return
    if dry_run:
        console.print(f"[green]Dry run:[/green] {len(specs)} reaction(s) would be created in {escape(qualified)}.")
        return
    console.print(f"[green]Created[/green] {len(ids)} reaction(s) in {escape(qualified)}: "
                  f"{', '.join(f'#{i}' for i in ids)}")


@app.command("list")
def list_reactions(
    project: str = project_option(required=True),
    config: Optional[str] = config_option(),
    as_json: JsonFlag = False,
) -> None:
    """List a project's reactions with stage, status and ΔG‡ (kcal/mol) (service.search reactions)."""
    cli_database(config)
    require_known_project(project)
    rows = call(service.search, local_admin(), "reactions", project=project, limit=None, as_json=as_json)["items"]
    if as_json:
        return
    if not rows:
        console.print(f"No transition-state reactions in {escape(project)}.")
        return
    table = Table(title=f"Transition states: {project}")
    for column in ("#", "Reaction", "M", "Stage", "Status", "NEB", "ΔG‡ fwd", "ΔG‡ rev", "Note"):
        table.add_column(column)
    for r in rows:
        barriers = [f"{v:.1f}" if v is not None else "-" for v in (r["summary"]["dG_fwd_kcal"],
                                                                   r["summary"]["dG_rev_kcal"])]
        table.add_row(str(r["id"]), escape(r["reaction"] or ""), str(r["multiplicity"]), r["stage"], r["status"],
                      r["neb_level"], *barriers, escape(r["error"] or r["flag"] or ""))
    console.print(table)
