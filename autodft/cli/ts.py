"""Create and list transition-state reactions (D20: lists go through the CLI or the API)."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from sqlmodel import col, select

from autodft.api.ts_ops import create_reactions
from autodft.cli.options import (
    cli_settings, config_option, project_option, require_known_project, required_config_option,
)
from autodft.config import set_active_settings
from autodft.db import get_engine, get_session, init_db
from autodft.engine.transition_states import ReactionRefused
from autodft.models.molecule import Molecule
from autodft.models.ts_reaction import TsReaction

logger = logging.getLogger(__name__)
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
) -> None:
    """Create one reaction, or every reaction of --csv; all or none, checked as POST /api/projects/{name}/ts."""
    if csv_file is not None and (reactants or products or mult or mapped_smiles):
        raise typer.BadParameter("--csv takes no --reactants, --products, --mult or --mapped-smiles")
    if csv_file is None and not (reactants and products):
        raise typer.BadParameter("give --reactants and --products, or --csv")
    specs = _read_csv(csv_file) if csv_file is not None else [
        {"reactants": _ids(reactants, "--reactants"), "products": _ids(products, "--products"),
         "multiplicity": mult, "mapped_smiles": mapped_smiles}]
    settings = cli_settings(config)
    init_db(settings)
    set_active_settings(settings)
    qualified = _qualified(project, user)
    with get_session() as session:
        try:
            ids = create_reactions(session, settings, qualified, specs)
        except ReactionRefused as exc:
            console.print(f"[red]{escape(exc.reason)}[/red]")
            console.print("[red]Nothing created.[/red]")
            raise typer.Exit(code=1)
    console.print(f"[green]Created[/green] {len(ids)} reaction(s) in {escape(qualified)}: "
                  f"{', '.join(f'#{i}' for i in ids)}")
    logger.info("Created TS reactions %s in %s", ids, qualified)


def _barrier(reaction: TsReaction, side: str) -> str:
    payload = json.loads(reaction.results_json) if reaction.results_json else {}
    value = ((payload.get("barriers") or {}).get(side) or {}).get("dG_kcal")
    return f"{value:.1f}" if value is not None else "-"


@app.command("list")
def list_reactions(
    project: str = project_option(required=True),
    config: Optional[str] = config_option(),
) -> None:
    """List a project's reactions with stage, status and ΔG‡ (kcal/mol)."""
    get_engine(cli_settings(config))  # bind the session to --config before the first query
    require_known_project(project)
    table = Table(title=f"Transition states: {project}")
    for column in ("#", "Reaction", "M", "Stage", "Status", "NEB", "ΔG‡ fwd", "ΔG‡ rev", "Note"):
        table.add_column(column)
    with get_session() as session:
        rows = session.exec(select(TsReaction, Molecule)
                            .join(Molecule, col(TsReaction.host_molecule_id) == Molecule.id)
                            .where(TsReaction.project_name == project).order_by(col(TsReaction.id))).all()
        for reaction, host in rows:
            status = "archived" if host.archived and reaction.status in ("created", "running") else reaction.status
            table.add_row(str(reaction.id), escape(host.smiles), str(reaction.multiplicity), reaction.stage,
                          status, reaction.neb_level, _barrier(reaction, "forward"), _barrier(reaction, "reverse"),
                          escape(reaction.error or reaction.flag or ""))
    if not rows:
        console.print(f"No transition-state reactions in {escape(project)}.")
        return
    console.print(table)
