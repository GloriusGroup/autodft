"""autodft submit: molecules, an Extend or TS reactions (service.submit)."""

from __future__ import annotations

import csv
import functools
import inspect
import itertools
from pathlib import Path
from typing import Optional

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape

from autodft import service
from autodft.api.identity import Identity
from autodft.api.submission import SubmitRequest
from autodft.cli.options import DryRunFlag, JsonFlag, call, cli_settings, required_config_option
from autodft.db import init_db
from autodft.qm.orca.parser import IMAG_FREQ_TOLERANCE_MIN
from autodft.schemas import Submission

console = Console()


def _default(name: str):
    """The API's default for *name*, so the CLI and the API cannot drift."""
    return SubmitRequest.model_fields[name].get_default(call_default_factory=True)


_CONFIG_DEFAULT = r"(default: the project's own, else config \[advanced])"
# Cores and memory are never inherited from the project.
_RESOURCE_DEFAULT = r"(default: config \[advanced])"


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
    singlepoint: Optional[bool] = typer.Option(
        None, "--sp/--no-sp", help="Energy singlepoints on each optimised conformer. On by default; with --extend, "
                                   "--sp adds them to molecules that ran without",
    ),
    vert_ex: Optional[bool] = typer.Option(
        None, "--vert-ex/--no-vert-ex", help="Singlepoint vertical excitations (ox/red/spin-flip). On by default; "
                                             "with --extend, the project's unless given",
    ),
    header_confsearch: Optional[Path] = typer.Option(
        None, "--header-confsearch", help="ORCA header file for conformer search (default: the project's own, else GOAT g-xTB)",
    ),
    header_opt: Optional[Path] = typer.Option(
        None, "--header-opt", help="ORCA header file for optimization, method only "
                                    "(default: the project's own method family, else r2SCAN-3c)",
    ),
    header_sp: Optional[Path] = typer.Option(
        None, "--header-sp", help="ORCA header file for singlepoint, method only "
                                   "(default: the project's own, else wB97X-D3 / def2-TZVP)",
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
    cs_nprocs: Optional[int] = typer.Option(None, "--cs-nprocs", help=f"Conformer search cores (1-64) {_RESOURCE_DEFAULT}"),
    opt_nprocs: Optional[int] = typer.Option(None, "--opt-nprocs", help=f"Optimisation cores (1-64) {_RESOURCE_DEFAULT}"),
    sp_nprocs: Optional[int] = typer.Option(None, "--sp-nprocs", help=f"Singlepoint cores (1-64) {_RESOURCE_DEFAULT}"),
    cs_maxcore: Optional[int] = typer.Option(None, "--cs-maxcore", help=f"Conformer search MB per core (250-16000) {_RESOURCE_DEFAULT}"),
    opt_maxcore: Optional[int] = typer.Option(None, "--opt-maxcore", help=f"Optimisation MB per core (250-16000) {_RESOURCE_DEFAULT}"),
    sp_maxcore: Optional[int] = typer.Option(None, "--sp-maxcore", help=f"Singlepoint MB per core (250-16000) {_RESOURCE_DEFAULT}"),
    orca_version: Optional[str] = typer.Option(
        None, "--orca-version", help=r"ORCA version, a key of \[orca.versions] (default: the project's own, else \[orca] default_version)",
    ),
) -> None:
    """The molecule options of submit; a template for :func:`_with_shared_options`, never called."""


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


def submit_request(opts: dict, project: str, **fields) -> Submission:
    """The API's request for these CLI options (and *fields*); exit 1 on a value it refuses."""
    try:
        return Submission(
            project=project, priority=opts["priority"],
            request_t1=opts["request_t1"], request_ox=opts["request_ox"], request_red=opts["request_red"],
            skip_confsearch=opts["skip_confsearch"], seed_from_s0=opts["seed_from_s0"],
            verticals_lowest_s0=opts["verticals_lowest_s0"],
            conformer_diversity_window=opts["conformer_diversity_window"],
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
            orca_version=opts["orca_version"],
            density_eldens=not opts["no_eldens"], density_spindens=not opts["no_spindens"],
            density_grid=opts["density_grid"], density_eldens_file=opts["eldens_file"],
            density_spindens_file=opts["spindens_file"], nbo_keywords=opts["nbo_keywords"],
            header_confsearch=_read_header_file(opts["header_confsearch"]),
            header_optimization=_read_header_file(opts["header_opt"]),
            header_singlepoint=_read_header_file(opts["header_sp"]),
            # Only when given: an Extend keeps the project's stages otherwise.
            **{key: value for key, value in (("request_singlepoint", opts["singlepoint"]),
                                             ("request_singlepoint_vertical_excitations", opts["vert_ex"]))
               if value is not None},
            **fields,
        )
    except ValidationError as exc:
        for error in exc.errors():
            console.print(f"[red]{'.'.join(map(str, error['loc']))}: {escape(error['msg'])}[/red]")
        raise typer.Exit(code=1)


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
        first = next(reader, [])
        names = [name.strip().lower() for name in first]
        # The sniffer cannot read a one-column file; a "smiles" cell marks the header.
        column = names.index("smiles") if "smiles" in names else 0
        if not (has_header or "smiles" in names):
            reader = itertools.chain([first], reader)
        for row in reader:
            if row and row[column].strip():
                smiles_list.append(row[column].strip())
    return smiles_list


def _smiles_of(file: Path) -> list[str]:
    """:func:`_read_smiles`; exit 1 on a missing or empty file."""
    if not file.exists():
        console.print(f"[red]File not found:[/red] {file}")
        raise typer.Exit(code=1)
    smiles_list = _read_smiles(file)
    if not smiles_list:
        console.print("[yellow]No SMILES found in file.[/yellow]")
        raise typer.Exit(code=1)
    return smiles_list


REACTION_COLUMNS = ("reactants", "products", "multiplicity", "mapped_smiles")


def _ids(text: str, what: str) -> list[int]:
    """State ids separated by commas, semicolons or spaces."""
    try:
        ids = [int(part) for part in text.replace(";", ",").replace(" ", ",").split(",") if part]
    except ValueError:
        raise typer.BadParameter(f"{what} must be state ids, e.g. 12,15") from None
    if not 1 <= len(ids) <= 2:
        raise typer.BadParameter(f"{what}: one or two state ids")
    return ids


def _read_reactions(path: Path) -> list[dict]:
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


def _submitted(username: str, spec: Submission, dry_run: bool) -> dict:
    """``service.submit`` as the operator, who may set priority and header text as admin may; an Extend or
    TS reaction reaches only *username*'s own projects."""
    if spec.extend or spec.reactions:
        _project_of_user(username, spec.project)
    return service.submit(Identity(username=username, is_admin=True), spec, dry_run=dry_run, atomic=True)


def _project_of_user(username: str, project: str) -> str:
    """*project* as account *username* may use it; Refused 404 for another user's project or no such account."""
    from autodft import accounts
    from autodft.db import get_session
    from autodft.refusals import Refused

    with get_session() as session:
        user = accounts.get_user_by_username(session, username)
    if user is None:
        raise Refused(f"No user named {username!r}.", 404)
    return service.project_name(Identity(username=user.username, is_admin=user.is_admin, user_id=user.id), project)


@_with_shared_options
def submit(
    options: dict,
    project: str = typer.Option(..., "--project", help="Project name; bare, it lands in --user's namespace"),
    smiles: Optional[str] = typer.Option(None, "--smiles", help="SMILES of one molecule"),
    file: Optional[Path] = typer.Option(None, "--file", help="CSV file with SMILES (one per line or with header)"),
    extend: bool = typer.Option(
        False, "--extend",
        help="Add the requested categories and states to the project's molecules (all, or --smiles/--file)",
    ),
    reactions: Optional[Path] = typer.Option(
        None, "--reactions", help=f"TS reactions, one per row, columns {', '.join(REACTION_COLUMNS)} (ids quoted)",
    ),
    reactants: Optional[str] = typer.Option(
        None, "--reactants", help="One TS reaction: reactant state ids, e.g. 12,15",
    ),
    products: Optional[str] = typer.Option(None, "--products", help="One TS reaction: product state ids, e.g. 31"),
    mult: Optional[int] = typer.Option(None, "--mult", help="TS multiplicity (default: the lowest allowed)"),
    mapped_smiles: Optional[str] = typer.Option(None, "--mapped-smiles", help="Atom-mapped reaction SMILES"),
    config: str = required_config_option(),
    dry_run: DryRunFlag = False,
    as_json: JsonFlag = False,
) -> None:
    """Queue molecules, an Extend or TS reactions: all, or none if any is refused (service.submit)."""
    ts = reactions is not None or any((reactants, products, mult, mapped_smiles))
    if smiles and file:
        raise typer.BadParameter("give --smiles or --file, not both")
    if ts and (smiles or file or extend):
        raise typer.BadParameter("TS reactions take no --smiles, --file or --extend")
    if reactions is not None and any((reactants, products, mult, mapped_smiles)):
        raise typer.BadParameter("--reactions takes no --reactants, --products, --mult or --mapped-smiles")
    if ts and reactions is None and not (reactants and products):
        raise typer.BadParameter("give --reactants and --products, or --reactions")
    if not (ts or extend or smiles or file):
        raise typer.BadParameter("give --smiles, --file, --extend or a TS reaction")
    settings = cli_settings(config)
    if ts:
        fields = {"reactions": _read_reactions(reactions) if reactions is not None else [
            {"reactants": _ids(reactants, "--reactants"), "products": _ids(products, "--products"),
             "multiplicity": mult, "mapped_smiles": mapped_smiles}]}
    else:
        fields = {"smiles_list": [smiles] if smiles else _smiles_of(file) if file else [], "extend": extend}
    if (ts or extend) and "/" not in project:
        project = f"{options['user']}/{project}"
    init_db(settings)
    found = call(_submitted, options["user"], submit_request(options, project, **fields), dry_run=dry_run,
                 as_json=as_json, refused="Nothing created: " if ts else "")
    if as_json:
        return
    for check in found["validation"].values():
        if check.get("warning"):
            console.print(f"[yellow]{escape(check['warning'])}[/yellow]")
    where = escape(found["project"])
    if ts:
        n = len(fields["reactions"])
        for plan in found["reactions"] if dry_run else ():
            console.print(f"would create {escape(plan['reaction'])} (M={plan['multiplicity']})")
        console.print(f"[green]Dry run:[/green] {n} reaction(s) would be created in {where}." if dry_run else
                      f"[green]Created[/green] {n} reaction(s) in {where}: "
                      f"{', '.join(f'#{i}' for i in found['reactions'])}")
        return
    queued = found["queued"]
    skipped = f", {len(found['skipped'])} skipped" if found["skipped"] else ""
    if smiles and not extend:
        what = escape(smiles) + ("" if dry_run else f" (queue entry #{queued[0]['queue_id']})")
    else:
        shown = ", ".join(escape(q["smiles"]) for q in queued[:5])
        what = f"{len(queued)} molecule(s){': ' + shown if shown else ''}{', …' if len(queued) > 5 else ''}"
    console.print(f"[green]{'Dry run:' if dry_run else 'Queued'}[/green] {what}"
                  f"{' would be queued' if dry_run else ''} in {where}{skipped}.")
    for line in found["skipped"]:
        console.print(f"[dim]skipped {escape(line['smiles'])}: {escape(line['reason'])}[/dim]")
    if found.get("method"):
        _print_method(found["method"])


def _print_method(method: dict) -> None:
    """The headers, Advanced settings and ORCA version the molecules run at, and which are the project's."""
    own = " (the project's)"
    inherited = method["inherited"]
    for slot, header in method["headers"].items():
        if header:
            first = header["text"].strip().splitlines()[0]
            console.print(f"  {slot}: {escape(first)}{own if slot in inherited['headers'] else ''}")
    stages = inherited["advanced"]
    console.print("  Advanced: " + (f"the project's for {', '.join(stages)}; " if stages else "")
                  + "config defaults and named settings elsewhere; cores, memory and time from the config")
    console.print(f"  ORCA {method['orca_version']}{own if inherited['orca_version'] else ''}")
    for warning in method["warnings"]:
        console.print(f"[yellow]{escape(warning)}[/yellow]")
