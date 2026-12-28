"""ORCA inputs of the transition-state stages, built from fixed g-xTB texts or the species' rendered headers.

Every text is the same on ORCA 6.1 and 7.0 (Task 6 fixtures). Atom indices are 0-based, in reactant order.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

from autodft.qm.orca import blocks
from autodft.qm.orca.defaults import GXTB_BLOCK

LEVELS = ("gxtb", "gfn2")
NEB_NIMAGES = 12
NEB_NPROCS = 8
NEB_MAXCORE = 1000
TS_ACTIVE_ATOMS_FACTOR = 1.5
TS_MAXITER = 150
IRC_MAXITER = 60
IRC_HESSIAN = "ts.hess"  # the stage-4 Hessian, copied in under this name
NEB_PRODUCT = "product.xyz"  # the NEB's product end, copied in under this name
GOAT_MAXEN = "3.0"  # kcal/mol (D15)
# Opt-level keywords as %geom Convergence values; VeryTight stays a keyword (ORCA 6.1 refuses it in %geom).
_GEOM_LEVELS = {"sloppy": "Loose", "loose": "Loose", "normal": "Normal", "tight": "Tight"}


def _xtb_route(level: str, job: str) -> str:
    """The ``!`` line and, for g-xTB, the ``%xtb`` block of an xtb job running *job*."""
    if level not in LEVELS:
        raise ValueError(f"xtb level {level!r} is not one of {', '.join(LEVELS)}")
    return f"! XTB {job}\n{GXTB_BLOCK}" if level == "gxtb" else f"! XTB2 {job}\n"


def _resources(nprocs: int, maxcore: int) -> str:
    return f"%pal nprocs {nprocs} end\n%maxcore {maxcore}\n"


def constraints_block(constraints: Iterable[Sequence]) -> str:
    """A ``%geom Constraints`` block fixing each ``(kind, *atoms, value)``, e.g. ``("B", 0, 5, 3.2)``."""
    rows = [f"    {{{' '.join(str(x) for x in (kind, *atoms))} {round(float(value), 4)} C}}\n"
            for kind, *atoms, value in constraints]
    return "%geom\n  Constraints\n" + "".join(rows) + "  end\nend\n"


def xtb_header(level: str, constraints: Iterable[Sequence], nprocs: int, maxcore: int) -> str:
    """Constrained endpoint optimisation (stage 2) at *level*; no ``%geom`` without constraints."""
    constraints = list(constraints)
    text = _xtb_route(level, "Opt") + _resources(nprocs, maxcore)
    return text + constraints_block(constraints) if constraints else text


def neb_header(level: str, nimages: int = NEB_NIMAGES, nprocs: int = NEB_NPROCS, maxcore: int = NEB_MAXCORE) -> str:
    """NEB-TS + Freq (stage 3) at *level* towards ``product.xyz``."""
    return (_xtb_route(level, "NEB-TS Freq") + _resources(nprocs, maxcore)
            + f'%neb\n  Product "{NEB_PRODUCT}"\n  NImages {nimages}\n  PreOpt true\n  Interpolation IDPP\nend\n')


def _to_optts(body: str, levels: list) -> str:
    """*body* (a ``!`` line) with its Opt made OptTS; non-VeryTight levels go to *levels*."""
    def level(match) -> str:
        name = match.group(0)[:-3]
        if name.lower() == "verytight":
            return f"OptTS {match.group(0)}"
        levels.append(_GEOM_LEVELS[name.lower()])
        return "OptTS"

    return blocks._OPT_RE.sub("OptTS", blocks._OPT_LEVEL_RE.sub(level, body))


def _opened(text: str, name: str) -> str:
    """*text* with each one-line ``%name ... end`` block spread over lines, so keys can join it."""
    lines = text.splitlines(keepends=True)
    for block in blocks._block_lines(text, name):
        if len(block) == 1:
            i = block[0][0]
            code, hash_, comment = lines[i].partition("#")
            words = code.split()
            inner = f"  {' '.join(words[1:-1])}\n" if len(words) > 2 else ""
            lines[i] = f"{words[0]}{(' ' + hash_ + comment.rstrip()) if hash_ else ''}\n{inner}end\n"
    return "".join(lines)


def ts_opt_header(header: str, active_atoms: Iterable[int]) -> str:
    """The rendered optimisation *header* as OptTS: exact first Hessian, active atoms, 150 cycles."""
    if not any(blocks._OPT_RE.search(line) or blocks._OPT_LEVEL_RE.search(line)
               for line in blocks.keyword_lines(header)):
        raise blocks.HeaderConflict("The optimisation header has no Opt keyword to turn into OptTS.")
    levels: list = []
    for key in ("TS_Active_Atoms", "TS_Mode"):
        if blocks.block_values(header, "geom", key):
            raise blocks.HeaderConflict(f"The optimisation header already sets %geom {key}; the job sets it itself.")
    text = _opened(blocks._on_keyword_lines(header, lambda body: _to_optts(body, levels)), "geom")
    if not any(blocks.has_keyword(text, k) for k in ("Freq", "NumFreq", "AnFreq")):
        # The TS gate and the IRC's ts.hess need the frequencies.
        text = blocks._on_keyword_lines(text, lambda body: body.rstrip() + " Freq" if "OptTS" in body else body)
    atoms = " ".join(str(i) for i in sorted(set(active_atoms)))
    # Each new key goes first in %geom, so they are set last to first.
    text = blocks.set_block_key(text, "geom", "MaxIter", str(TS_MAXITER),
                                lambda old: old if old.isdigit() and int(old) > TS_MAXITER else str(TS_MAXITER))
    text = blocks.set_block_key(text, "geom", "TS_Active_Atoms_Factor", str(TS_ACTIVE_ATOMS_FACTOR))
    text = blocks.set_block_key(text, "geom", "TS_Active_Atoms", f"{{ {atoms} }} end")
    text = blocks.set_block_key(text, "geom", "Calc_Hess", "true")
    if levels and not blocks.block_values(text, "geom", "Convergence"):
        text = blocks.set_block_key(text, "geom", "Convergence", levels[0])
    return text.rstrip("\n") + "\n"


def _without_block(text: str, name: str) -> str:
    """*text* without its ``%name`` blocks."""
    dropped = {index for block in blocks._block_lines(text, name) for index, _ in block}
    return "".join(line for i, line in enumerate(text.splitlines(keepends=True)) if i not in dropped)


def irc_header(header: str) -> str:
    """IRC (stage 5) at the rendered optimisation *header*'s method, from the stage-4 Hessian."""
    text = blocks.singlepoint_of(_without_block(header, "geom"))
    if blocks.has_keyword(text, "IRC"):
        raise blocks.HeaderConflict("The optimisation header already has the IRC keyword; the job adds it itself.")
    lines = text.splitlines(keepends=True)
    last = max((i for i, line in enumerate(lines) if line.lstrip().startswith("!")), default=None)
    if last is None:
        raise blocks.HeaderConflict("The optimisation header has no ! line.")
    # On the last ! line, where Opt Freq were.
    lines[last] = blocks._on_keyword_lines(lines[last], lambda body: body.rstrip() + " IRC")
    return blocks.append_block(
        "".join(lines), f'%irc\n  MaxIter {IRC_MAXITER}\n  InitHess read\n  Hess_Filename "{IRC_HESSIAN}"\nend\n')


def goat_header(header: str, constraints: Iterable[Sequence]) -> str:
    """The confsearch *header* as a GOAT of the constrained TS (stage 6) within ``MAXEN 3.0``."""
    if not blocks.has_keyword(header, "GOAT"):
        raise blocks.HeaderConflict("The confsearch header has no GOAT keyword.")
    constraints = list(constraints)
    if not constraints:
        raise ValueError("a TS conformer search needs the active bonds as constraints")
    return blocks.append_block(blocks.set_block_key(header, "goat", "MAXEN", GOAT_MAXEN),
                               constraints_block(constraints))


def _pair(bond: Sequence[int]) -> list:
    i, j = bond
    return sorted((int(i), int(j)))


def ts_json(active_bonds: Iterable[Sequence[int]], union_bonds: Iterable[Sequence[int]],
            mode_bond: Optional[Sequence[int]], floor: float, tolerance: float) -> dict:
    """The ``ts.json`` a ``ts_*`` job folder carries for the parser's TS gate (P3)."""
    return {
        "active_bonds": sorted(_pair(b) for b in active_bonds),
        "union_bonds": sorted(_pair(b) for b in union_bonds),
        "mode_bond": _pair(mode_bond) if mode_bond is not None else None,
        "floor": float(floor),
        "tolerance": float(tolerance),
    }
