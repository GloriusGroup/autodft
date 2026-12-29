"""Main Typer app: the seven verbs, and admin."""

from __future__ import annotations

import logging

import typer

from autodft.cli import admin, status, submit, write

# Configure root logger for the CLI
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

app = typer.Typer(
    name="autodft",
    help="AutoDFT -- Automated DFT calculation pipeline.",
    no_args_is_help=True,
)

for verb in (submit.submit, status.status, status.search, status.results, write.export, write.rerun, write.cancel):
    app.command()(verb)
app.add_typer(admin.app, name="admin")


@app.callback()
def main(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging"),
) -> None:
    """AutoDFT -- Automated DFT calculation pipeline."""
    if verbose:
        logging.getLogger("autodft").setLevel(logging.DEBUG)
