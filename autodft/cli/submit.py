"""Submit molecules to the AutoDFT pipeline."""

from __future__ import annotations

import csv
import functools
import inspect
import logging
from pathlib import Path
from typing import Optional

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape

from autodft import accounts
from autodft.api.submission import (
    SubmissionRefused,
    SubmitRequest,
    check_molecule,
    check_nbo,
    check_options,
    new_entrypoint,
    queue_entries,
    resolved_headers,
    submission_advanced,
    target_project,
)
from autodft.cli.options import cli_settings, required_config_option
from autodft.config import set_active_settings
from autodft.db import get_session, init_db
from autodft.qm.orca.parser import IMAG_FREQ_TOLERANCE_MIN

logger = logging.getLogger(__name__)
console = Console()

app = typer.Typer(name="submit", help="Submit molecules for DFT calculations.")


def _default(name: str):
    """The API's default for *name*, so the CLI and the API cannot drift."""
    return SubmitRequest.model_fields[name].get_default(call_default_factory=True)


_CONFIG_DEFAULT = "(default: config [advanced])"


def _shared_options(
    user: str = typer.Option("admin", "--user", help="Account to submit as; the project lands in their namespace"),
    priority: int = typer.Option(_default("priority"), "--priority", help="Queue priority 1-1000 (higher = more urgent)"),
    request_t1: bool = typer.Option(False, "--request-t1", help="Request T1 state calculations"),
    request_ox: bool = typer.Option(False, "--request-ox", help="Request oxidation state calculations"),
    request_red: bool = typer.Option(False, "--request-red", help="Request reduction state calculations"),
    skip_confsearch: bool = typer.Option(
        False, "--skip-confsearch", help="Skip conformer search; use RDKit geometry directly for optimization",
    ),
    seed_from_s0: bool = typer.Option(
        False, "--seed-from-s0",
        help="T1/ox/red start from S0's lowest conformer once S0 is finished, without their own conformer search",
    ),
    verticals_lowest_s0: bool = typer.Option(
        False, "--verticals-lowest-s0",
        help="S0's vertical singlepoints run on its lowest conformer only, once S0 is finished",
    ),
    conformer_diversity_window: Optional[float] = typer.Option(
        None, "--conformer-diversity-window", metavar="<kcal/mol>",
        help="Keep the lowest conformer plus the N-1 most diverse (heavy-atom RMSD) within this window of it, "
             "instead of the N lowest",
    ),
    no_vert_ex: bool = typer.Option(
        False, "--no-vert-ex", help="Disable singlepoint vertical excitations (ox/red/spin-flip). On by default.",
    ),
    header_confsearch: Optional[Path] = typer.Option(
        None, "--header-confsearch", help="ORCA header file for conformer search (default: GOAT g-xTB)",
    ),
    header_opt: Optional[Path] = typer.Option(
        None, "--header-opt", help="ORCA header file for optimization, method only (default: wB97X-D3 / def2-SVP)",
    ),
    header_sp: Optional[Path] = typer.Option(
        None, "--header-sp", help="ORCA header file for singlepoint, method only (default: wB97X-D3 / def2-TZVP)",
    ),
    max_conformers_s0: int = typer.Option(_default("max_conformers_S0"), "--max-conformers-s0", help="Max conformers kept for S0"),
    max_conformers_t1: int = typer.Option(_default("max_conformers_T1"), "--max-conformers-t1", help="Max conformers kept for T1"),
    max_conformers_ox: int = typer.Option(_default("max_conformers_ox"), "--max-conformers-ox", help="Max conformers kept for ox"),
    max_conformers_red: int = typer.Option(_default("max_conformers_red"), "--max-conformers-red", help="Max conformers kept for red"),
    uvvis: bool = typer.Option(False, "--uvvis", help="UV/Vis absorption (TDDFT) on every S0 conformer"),
    ir: bool = typer.Option(False, "--ir", help="IR spectrum from the optimisation's frequencies"),
    esd: bool = typer.Option(
        False, "--esd",
        help="Excited-state dynamics: ISC/RISC/fluorescence/phosphorescence rates (IC with --esd-ic) from S1 and T1 seeded at the lowest S0",
    ),
    esd_ht: bool = typer.Option(
        False, "--esd-ht", help="Herzberg-Teller for fluorescence, phosphorescence and ISC channels with SOCME below 5 cm-1 (much more expensive: 3N-6 or more displaced TDDFT+SOC singlepoints per triplet sublevel; hours to days)",
    ),
    nmr: bool = typer.Option(False, "--nmr", help="NMR shifts of the --nmr-nuclei (default H, C, F) vs automatically computed references"),
    uvvis_nroots: int = typer.Option(_default("uvvis_nroots"), "--uvvis-nroots", help="UV/Vis excited states (1-100)"),
    uvvis_tda: bool = typer.Option(_default("uvvis_tda"), "--uvvis-tda", help="Tamm-Dancoff approximation for UV/Vis"),
    nmr_nuclei: str = typer.Option(
        ",".join(_default("nmr_nuclei")), "--nmr-nuclei",
        help="NMR nuclei to report, comma-separated (H, C, F, Si, As, N; As and N: raw shielding and EFG)",
    ),
    esd_tn_window_ev: float = typer.Option(_default("esd_tn_window_ev"), "--esd-tn-window", help="Include S1->Tn ISC for Tn up to this many eV above S1"),
    esd_temperature_k: float = typer.Option(_default("esd_temperature_k"), "--esd-temperature", help="Temperature of the ESD rates (K)"),
    esd_ic: bool = typer.Option(
        _default("esd_ic"), "--esd-ic", help="Also compute the S1->S0 internal conversion rate (harmonic, often unreliable for large gaps)",
    ),
    esd_ht_scope: str = typer.Option(_default("esd_ht_scope"), "--esd-ht-scope", help="With --esd-ht: all (every rate) or s1 (fluorescence and S1->Tn ISC only)"),
    esd_ht_method: str = typer.Option(_default("esd_ht_method"), "--esd-ht-method", help="With --esd-ht: sp (singlepoint header level) or opt (optimisation header level, cheaper)"),
    imag_freq_tolerance: float = typer.Option(
        _default("imag_freq_tolerance"), "--imag-freq-tolerance", min=IMAG_FREQ_TOLERANCE_MIN, max=0.0,
        help="Fail optimisations with an imaginary mode below this (cm-1, -300 to 0); e.g. -10 accepts noise modes",
    ),
    nmr_method: str = typer.Option(
        _default("nmr_method"), "--nmr-method",
        help="NMR method: singlepoint (the singlepoint header's) or dh (revDSD-PBEP86-D4/2021 / pcSseg-3; H-Kr only)",
    ),
    nmr_dh_nprocs: int = typer.Option(_default("nmr_dh_nprocs"), "--nmr-dh-nprocs", help="Cores of a dh NMR job (recommended 12)"),
    nmr_dh_maxcore: int = typer.Option(_default("nmr_dh_maxcore"), "--nmr-dh-maxcore", help="MB per core of a dh NMR job (recommended 6000)"),
    nmr_reference: str = typer.Option(_default("nmr_reference"), "--nmr-reference", help="1H/13C reference: chcl3 (default) or tms; 19F always CFCl3"),
    densities: bool = typer.Option(False, "--densities", help="Electron / spin density cube files from every state's energy singlepoint"),
    no_eldens: bool = typer.Option(False, "--no-eldens", help="Skip the electron density cube"),
    no_spindens: bool = typer.Option(False, "--no-spindens", help="Skip the spin density cube (open-shell jobs only)"),
    density_grid: int = typer.Option(_default("density_grid"), "--density-grid", help="Cube grid points per axis (10-300)"),
    eldens_file: str = typer.Option(_default("density_eldens_file"), "--eldens-file", help="Electron density cube file name"),
    spindens_file: str = typer.Option(_default("density_spindens_file"), "--spindens-file", help="Spin density cube file name"),
    nbo: bool = typer.Option(False, "--nbo", help="NBO 7 inside every state's energy singlepoint"),
    nbo_keywords: str = typer.Option(_default("nbo_keywords"), "--nbo-keywords", help='Extra $NBO keywords, e.g. "BNDIDX"'),
    reactivity: bool = typer.Option(False, "--reactivity", help="Hirshfeld, %elprop polarizability/quadrupole, NBO with Wiberg indices and kept .gbw in every relaxed and vertical singlepoint"),
    opt_grid: Optional[str] = typer.Option(None, "--opt-grid", help=f"Optimisation grid: DEFGRID1-3 or omit {_CONFIG_DEFAULT}"),
    sp_grid: Optional[str] = typer.Option(None, "--sp-grid", help=f"Singlepoint grid: DEFGRID1-3 or omit {_CONFIG_DEFAULT}"),
    opt_scf_convergence: Optional[str] = typer.Option(None, "--opt-scf-convergence", help=f"Optimisation SCF convergence: Normal, Strong, Tight, VeryTight, Extreme or omit {_CONFIG_DEFAULT}"),
    sp_scf_convergence: Optional[str] = typer.Option(None, "--sp-scf-convergence", help=f"Singlepoint SCF convergence: Normal, Strong, Tight, VeryTight, Extreme or omit {_CONFIG_DEFAULT}"),
    opt_geom_convergence: Optional[str] = typer.Option(None, "--opt-geom-convergence", help=f"Geometry convergence: Loose, Normal, Tight, VeryTight or omit {_CONFIG_DEFAULT}"),
    opt_ri: Optional[str] = typer.Option(None, "--opt-ri", help=f"Optimisation RI: RIJCOSX, RI-J, RIJK, NoRI or omit {_CONFIG_DEFAULT}"),
    sp_ri: Optional[str] = typer.Option(None, "--sp-ri", help=f"Singlepoint RI: RIJCOSX, RI-J, RIJK, NoRI or omit {_CONFIG_DEFAULT}"),
    opt_aux_basis: Optional[str] = typer.Option(None, "--opt-aux-basis", help=f"Optimisation auxiliary basis: def2/J, def2/JK, AutoAux or omit {_CONFIG_DEFAULT}"),
    sp_aux_basis: Optional[str] = typer.Option(None, "--sp-aux-basis", help=f"Singlepoint auxiliary basis: def2/J, def2/JK, AutoAux or omit {_CONFIG_DEFAULT}"),
    opt_solvation: Optional[str] = typer.Option(None, "--opt-solvation", help=f"Optimisation solvation: CPCM, SMD or omit {_CONFIG_DEFAULT}"),
    sp_solvation: Optional[str] = typer.Option(None, "--sp-solvation", help=f"Singlepoint solvation: CPCM, SMD or omit {_CONFIG_DEFAULT}"),
    opt_solvent: Optional[str] = typer.Option(None, "--opt-solvent", help=f"Optimisation solvent (ORCA name) {_CONFIG_DEFAULT}"),
    sp_solvent: Optional[str] = typer.Option(None, "--sp-solvent", help=f"Singlepoint solvent (ORCA name) {_CONFIG_DEFAULT}"),
    cs_nprocs: Optional[int] = typer.Option(None, "--cs-nprocs", help=f"Conformer search cores (1-64) {_CONFIG_DEFAULT}"),
    opt_nprocs: Optional[int] = typer.Option(None, "--opt-nprocs", help=f"Optimisation cores (1-64) {_CONFIG_DEFAULT}"),
    sp_nprocs: Optional[int] = typer.Option(None, "--sp-nprocs", help=f"Singlepoint cores (1-64) {_CONFIG_DEFAULT}"),
    cs_maxcore: Optional[int] = typer.Option(None, "--cs-maxcore", help=f"Conformer search MB per core (250-16000) {_CONFIG_DEFAULT}"),
    opt_maxcore: Optional[int] = typer.Option(None, "--opt-maxcore", help=f"Optimisation MB per core (250-16000) {_CONFIG_DEFAULT}"),
    sp_maxcore: Optional[int] = typer.Option(None, "--sp-maxcore", help=f"Singlepoint MB per core (250-16000) {_CONFIG_DEFAULT}"),
) -> None:
    """The options submit and submit-batch share; a template for :func:`_with_shared_options`, never called."""


_SHARED = inspect.signature(_shared_options, eval_str=True).parameters


def _with_shared_options(command):
    """Give *command* the shared options before its ``--config``; it receives them as the dict ``options``."""
    own = [p for p in inspect.signature(command, eval_str=True).parameters.values() if p.name != "options"]
    params = [p for p in own if p.name != "config"] + list(_SHARED.values()) + [p for p in own if p.name == "config"]

    @functools.wraps(command)
    def wrapper(**kwargs):
        options = {name: kwargs.pop(name) for name in _SHARED}
        return command(options=options, **kwargs)

    wrapper.__signature__ = inspect.Signature(params)
    wrapper.__annotations__ = {p.name: p.annotation for p in params}
    del wrapper.__wrapped__
    return wrapper


def default_options(**overrides) -> dict:
    """The shared options at their defaults, with *overrides*."""
    return {name: p.default.default for name, p in _SHARED.items()} | overrides


# --<cs|opt|sp>-<setting> options.
_ADVANCED_OPTIONS = (
    "opt_grid", "sp_grid", "opt_scf_convergence", "sp_scf_convergence", "opt_geom_convergence", "opt_ri",
    "sp_ri", "opt_aux_basis", "sp_aux_basis", "opt_solvation", "sp_solvation", "opt_solvent", "sp_solvent",
    "cs_nprocs", "opt_nprocs", "sp_nprocs", "cs_maxcore", "opt_maxcore", "sp_maxcore",
)
_STAGE_PREFIXES = {"cs": "confsearch", "opt": "optimization", "sp": "singlepoint"}


def _advanced_from_options(opts: dict) -> Optional[dict]:
    """``advanced`` from the Advanced options given, or None if none was."""
    advanced: dict = {}
    for name in _ADVANCED_OPTIONS:
        if opts[name] is not None:
            prefix, _, key = name.partition("_")
            advanced.setdefault(_STAGE_PREFIXES[prefix], {})[key] = opts[name]
    return advanced or None


def _read_header_file(path: Optional[Path]) -> Optional[str]:
    """Header text from *path*, or None."""
    if path is None:
        return None
    if not path.exists():
        console.print(f"[red]Header file not found:[/red] {path}")
        raise typer.Exit(code=1)
    return path.read_text(encoding="utf-8")


def submit_request(opts: dict, project: str, smiles: str = "") -> SubmitRequest:
    """The API's request for these CLI options; exit 1 on a value it refuses."""
    try:
        return SubmitRequest(
            smiles=smiles, project=project, priority=opts["priority"],
            request_t1=opts["request_t1"], request_ox=opts["request_ox"], request_red=opts["request_red"],
            skip_confsearch=opts["skip_confsearch"], seed_from_s0=opts["seed_from_s0"],
            verticals_lowest_s0=opts["verticals_lowest_s0"],
            conformer_diversity_window=opts["conformer_diversity_window"],
            request_singlepoint_vertical_excitations=not opts["no_vert_ex"],
            max_conformers_S0=opts["max_conformers_s0"], max_conformers_T1=opts["max_conformers_t1"],
            max_conformers_ox=opts["max_conformers_ox"], max_conformers_red=opts["max_conformers_red"],
            request_spec_uvvis=opts["uvvis"], request_spec_ir=opts["ir"], request_esd=opts["esd"],
            request_esd_ht=opts["esd_ht"], request_spec_nmr=opts["nmr"], request_densities=opts["densities"],
            request_singlepoint_nbo=opts["nbo"], request_sp_reactivity=opts["reactivity"],
            uvvis_nroots=opts["uvvis_nroots"], uvvis_tda=opts["uvvis_tda"],
            nmr_nuclei=[n.strip() for n in opts["nmr_nuclei"].split(",") if n.strip()],
            nmr_method=opts["nmr_method"], nmr_dh_nprocs=opts["nmr_dh_nprocs"],
            nmr_dh_maxcore=opts["nmr_dh_maxcore"], nmr_reference=opts["nmr_reference"],
            esd_tn_window_ev=opts["esd_tn_window_ev"], esd_temperature_k=opts["esd_temperature_k"],
            esd_ic=opts["esd_ic"], esd_ht_scope=opts["esd_ht_scope"], esd_ht_method=opts["esd_ht_method"],
            imag_freq_tolerance=opts["imag_freq_tolerance"], advanced=_advanced_from_options(opts),
            density_eldens=not opts["no_eldens"], density_spindens=not opts["no_spindens"],
            density_grid=opts["density_grid"], density_eldens_file=opts["eldens_file"],
            density_spindens_file=opts["spindens_file"], nbo_keywords=opts["nbo_keywords"],
            header_confsearch=_read_header_file(opts["header_confsearch"]),
            header_optimization=_read_header_file(opts["header_opt"]),
            header_singlepoint=_read_header_file(opts["header_sp"]),
        )
    except ValidationError as exc:
        for error in exc.errors():
            console.print(f"[red]{'.'.join(map(str, error['loc']))}: {escape(error['msg'])}[/red]")
        raise typer.Exit(code=1)


def _queue(settings, opts: dict, project: str, smiles_list: list[str]) -> list[int]:
    """Queue every SMILES under *opts* as ``--user`` or none of them, checked as POST /api/submit checks them.

    The project is created only once everything passed. Exits 1 on any refusal.
    """
    init_db(settings)
    set_active_settings(settings)  # the checks read nbo_exe and the [advanced] defaults from it
    body = submit_request(opts, project)
    refused: list[str] = []
    with get_session() as session:
        if accounts.get_user_by_username(session, opts["user"]) is None:
            console.print(f"[red]No user named {opts['user']!r}. Create one on the admin page, "
                          f"or pass --user with an existing name.[/red]")
            raise typer.Exit(code=1)
        try:
            # The operator on the controller may set priority and header text, as admin may.
            check_options(body, privileged=True)
            qualified = target_project(opts["user"], body)
            headers = resolved_headers(session, body)
            advanced = submission_advanced(session, body, qualified, headers)
            check_nbo(body)
            entries = []
            for smiles in smiles_list:
                try:
                    check = check_molecule(session, body, smiles, qualified, headers, advanced)
                except SubmissionRefused as exc:
                    refused.append(f"{exc.detail} — {smiles[:120]}")
                    continue
                if check.get("warning"):
                    console.print(f"[yellow]{escape(check['warning'])}[/yellow]")
                entries.append(new_entrypoint(session, body, smiles, qualified, opts["user"], headers, advanced))
            if refused:
                for line in refused:
                    console.print(f"[red]{escape(line)}[/red]")
                console.print(f"[red]Nothing queued:[/red] {len(refused)} of {len(smiles_list)} refused.")
                raise typer.Exit(code=1)
            queue_entries(session, qualified, entries, owner=opts["user"])
            return [entry.id for entry in entries]
        except SubmissionRefused as exc:
            console.print(f"[red]{escape(exc.detail)}[/red]")
            raise typer.Exit(code=1)


@app.command()
@_with_shared_options
def submit(
    options: dict,
    smiles: str = typer.Option(..., "--smiles", help="SMILES string of the molecule"),
    project: str = typer.Option(..., "--project", help="Project name, bare: it lands in --user's namespace"),
    config: str = required_config_option(),
) -> None:
    """Submit a single molecule by SMILES string."""
    [entry_id] = _queue(cli_settings(config), options, project, [smiles])
    cs = "skip" if options["skip_confsearch"] else ("custom" if options["header_confsearch"] else "default")
    console.print(f"[green]Submitted[/green] {escape(smiles)} (entry #{entry_id}, project={project}, confsearch={cs})")
    logger.info("Submitted SMILES=%s entry_id=%d project=%s", smiles, entry_id, project)


def _read_smiles(file: Path) -> list[str]:
    """The SMILES column of a CSV (header row optional), or its first column."""
    smiles_list: list[str] = []
    with open(file, newline="", encoding="utf-8") as fh:
        sample = fh.read(4096)
        fh.seek(0)
        try:
            has_header = csv.Sniffer().has_header(sample)
        except csv.Error:
            has_header = False
        reader = csv.reader(fh)
        column = 0
        if has_header:
            names = [name.strip().lower() for name in next(reader)]
            column = names.index("smiles") if "smiles" in names else 0
        for row in reader:
            if row and row[column].strip():
                smiles_list.append(row[column].strip())
    return smiles_list


@app.command("submit-batch")
@_with_shared_options
def submit_batch(
    options: dict,
    file: Path = typer.Option(..., "--file", help="CSV file with SMILES (one per line or with header)"),
    project: str = typer.Option(..., "--project", help="Project name, bare: it lands in --user's namespace"),
    config: str = required_config_option(),
) -> None:
    """Submit molecules from a CSV file: all of them, or none if any is refused."""
    settings = cli_settings(config)
    if not file.exists():
        console.print(f"[red]File not found:[/red] {file}")
        raise typer.Exit(code=1)
    smiles_list = _read_smiles(file)
    if not smiles_list:
        console.print("[yellow]No SMILES found in file.[/yellow]")
        raise typer.Exit(code=1)
    ids = _queue(settings, options, project, smiles_list)
    console.print(f"[green]Submitted {len(ids)} molecule(s)[/green] from {file} (project={project})")
    logger.info("Batch submitted %d molecules from %s project=%s", len(ids), file, project)

