"""Calculation-specific blocks added to a user's ORCA header.

Category tasks reuse the state's singlepoint header for the method and add
only what their calculation needs, always on lines of their own.
"""

from __future__ import annotations

import itertools
import re
from typing import Optional

from autodft import categories

# ESD TDDFT jobs: ten singlets and triplets reach past the S1 -> Tn window.
ESD_NROOTS = 10
# The S1 optimisation takes root 1; a few roots above keep it converged.
S1_NROOTS = 5
_SOLVATION_RE = re.compile(r"^\s*!.*\b(?:CPCM|SMD|CPCMC)\b|%cpcm\b", re.IGNORECASE | re.MULTILINE)
# A standalone Opt: not L-Opt, COpt or the like.
_OPT_RE = re.compile(r"(?<![\w-])Opt(?![\w-])", re.IGNORECASE)
_OPT_LEVEL_RE = re.compile(r"\b(?:Tight|VeryTight|Loose|Normal|Sloppy)Opt\b", re.IGNORECASE)
_GRID_RE = re.compile(r"\bDEFGRID\d\b", re.IGNORECASE)
_KEEPDENS_RE = re.compile(r"\s*\bKeepDens\b", re.IGNORECASE)
_JOB_TYPE_RE = re.compile(
    r"\s*(?<![\w-])(?:(?:Tight|VeryTight|Loose|Normal|Sloppy)?Opt|Freq|NumFreq|AnFreq)(?![\w-])", re.IGNORECASE,
)
_OPT_KEYWORD_RE = re.compile(r"\s*(?<![\w-])(?:Tight|VeryTight|Loose|Normal|Sloppy)?Opt(?![\w-])", re.IGNORECASE)
# High-accuracy NMR (ORCA 6.1 NMR tutorial): NoFrozenCore, as core electrons shape shieldings.
NMR_DH_ROUTE = "!revDSD-PBEP86-D4/2021 PCSSEG-3 AUTOAUX NMR NOFROZENCORE TightSCF"
_SOLVENT_TOKEN_RE = re.compile(r"(?:CPCMC?|SMD)(?:\(.*\))?", re.IGNORECASE)
_DH_KEPT_BLOCKS_RE = re.compile(r"%cpcm\b.*?\bend\b", re.IGNORECASE | re.DOTALL)
ELPROP_BLOCK = "%elprop\n  Dipole true\n  Quadrupole true\n  Polar true\nend\n"
STABILITY_BLOCK = "%scf\n  STABPerform true\nend\n"
# Wiberg bond indices.
REACTIVITY_NBO_KEYWORDS = "BNDIDX"


class HeaderConflict(ValueError):
    """The header already sets what a calculation needs to add."""


def has_block(header: str, name: str) -> bool:
    """Whether *header* has a ``%name`` block (case-insensitive)."""
    return re.search(rf"%{name}\b", header, re.IGNORECASE) is not None


def append_block(header: str, block: str) -> str:
    """*header* with *block* on new lines after it."""
    return header.rstrip("\n") + "\n" + block.rstrip("\n") + "\n"


def tddft_block(**settings) -> str:
    """A ``%tddft`` block with one ``key value`` line per setting."""
    lines = [f"  {key} {_value(value)}" for key, value in settings.items()]
    return "\n".join(["%tddft", *lines, "end"]) + "\n"


def with_tddft(header: str, **settings) -> str:
    """*header* plus a ``%tddft`` block; refuses a header that has one (or a %cis)."""
    if has_block(header, "tddft") or has_block(header, "cis"):
        raise HeaderConflict(
            "The header already has a %tddft (or %cis) block; this job adds "
            "its own."
        )
    return append_block(header, tddft_block(**settings))


def has_keyword(header: str, keyword: str) -> bool:
    """Whether a ``!`` line of *header* carries *keyword* (case-insensitive)."""
    pattern = rf"^\s*![^#\n]*\b{re.escape(keyword)}\b"
    return re.search(pattern, header, re.IGNORECASE | re.MULTILINE) is not None


def with_keyword(header: str, keyword: str) -> str:
    """*header* with *keyword* appended to its first ``!`` line."""
    if has_keyword(header, keyword):
        raise HeaderConflict(
            f"The singlepoint header already has the {keyword} keyword; the job adds it itself."
        )
    lines = header.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.lstrip().startswith("!"):
            ending = "\n" if line.endswith("\n") else ""
            body, hash_, comment = line.rstrip("\n").partition("#")
            lines[i] = body.rstrip() + f" {keyword}" + (f" {hash_}{comment}" if hash_ else "") + ending
            return "".join(lines)
    return f"! {keyword}\n" + header


def nmr_dh_header(header: str, nprocs: int, maxcore: int) -> str:
    """The double-hybrid NMR route with *header*'s solvation, on its own cores and memory."""
    solvent = [token for line in keyword_lines(header)
               for token in line.lstrip()[1:].split() if _SOLVENT_TOKEN_RE.fullmatch(token)]
    rest = "\n".join(line.partition("#")[0] for line in header.splitlines()
                     if not line.lstrip().startswith("!"))
    kept = [match.group(0) for match in _DH_KEPT_BLOCKS_RE.finditer(rest)]
    return "\n".join([" ".join([NMR_DH_ROUTE, *solvent]), *kept,
                      f"%maxcore {maxcore}", f"%pal nprocs {nprocs} end"]) + "\n"


def _on_keyword_lines(header: str, change) -> str:
    """*header* with *change* applied to each ``!`` line, comments left alone."""
    lines = header.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.lstrip().startswith("!"):
            ending = "\n" if line.endswith("\n") else ""
            body, hash_, comment = line.rstrip("\n").partition("#")
            lines[i] = change(body) + hash_ + comment + ending
    return "".join(lines)


def with_tight_opt(header: str) -> str:
    """*header* with a plain ``Opt`` made ``TightOpt``, unless it sets an opt level already."""
    if any(_OPT_LEVEL_RE.search(line) for line in keyword_lines(header)):
        return header
    return _on_keyword_lines(header, lambda body: _OPT_RE.sub("TightOpt", body))


def singlepoint_of(header: str) -> str:
    """*header* without its optimisation and frequency keywords."""
    return _on_keyword_lines(header, lambda body: _JOB_TYPE_RE.sub("", body))


def frequency_of(header: str) -> str:
    """*header* without its optimisation keywords and ``%geom`` blocks: ORCA aborts an Opt of a single atom."""
    return _on_keyword_lines(without_block(header, "geom"), lambda body: _OPT_KEYWORD_RE.sub("", body))


def without_block(text: str, name: str) -> str:
    """*text* without its ``%name`` blocks."""
    dropped = {index for block in _block_lines(text, name) for index, _ in block}
    return "".join(line for i, line in enumerate(text.splitlines(keepends=True)) if i not in dropped)


def rate_header(header: str) -> str:
    """*header* for an ESD rate job: DEFGRID2 and no KeepDens (written per displacement)."""
    header = _on_keyword_lines(header, lambda body: _KEEPDENS_RE.sub("", body))
    if any(_GRID_RE.search(line) for line in keyword_lines(header)):
        return _on_keyword_lines(header, lambda body: _GRID_RE.sub("DEFGRID2", body))
    return with_keyword(header, "DEFGRID2")


def keyword_lines(header: str) -> list[str]:
    """The ``!`` lines of *header*, without their comments."""
    return [line.partition("#")[0] for line in header.splitlines() if line.lstrip().startswith("!")]


# Sub-blocks that close with an "end" of their own: of %geom and %scf, and %basis / %method's per-element lines.
_SUBBLOCKS = frozenset({"constraints", "scan", "modify_internal", "hybrid_hess", "hess_internal", "shift",
                        "newgto", "newecp", "newauxjgto", "newauxcgto", "newauxjkgto", "newncore"})
_GEOMETRY_RE = re.compile(r"(?m)^(?=\s*\*\s*xyz)")


def _block_lines(text: str, name: str) -> list[list[tuple[int, int]]]:
    """Per ``%name`` block of *text*: (line index, sub-block depth) of its lines, ``%name`` and ``end`` included.

    A sub-block (``Constraints ... end``, ``Shift ... end``) or a braced list (``TS_Mode {B 0 1} end``) takes the
    first ``end`` after it; any further ``end`` on the line, or one ending a key line (``MaxIter 100 end``), closes
    the block. A line starting with ``%`` at the top level is the next block. Comments are ignored.
    """
    lines = text.splitlines()
    opener = re.compile(rf"^\s*%{name}\b", re.IGNORECASE)
    blocks: list[list[tuple[int, int]]] = []
    i = 0
    while i < len(lines):
        code = lines[i].partition("#")[0]
        if not opener.match(code):
            i += 1
            continue
        block = [(i, 0)]
        if code.split()[-1].lower() != "end":
            depth = 0
            for j in range(i + 1, len(lines)):
                code = lines[j].partition("#")[0]
                words = code.split()
                if depth == 0 and words and words[0].startswith("%"):
                    break
                block.append((j, depth))
                if not words:
                    continue
                ends = len(words) - len(list(itertools.dropwhile(lambda w: w.lower() == "end", reversed(words))))
                first = words[0].lower()
                if first in _SUBBLOCKS or re.search(r"[{}]", code):
                    if first in _SUBBLOCKS and not ends:
                        depth += 1
                    ends = max(ends - 1, 0)
                elif first != "end" and depth > 0:
                    ends = 0
                closed = False
                for _ in range(ends):
                    if depth == 0:
                        closed = True
                        break
                    depth -= 1
                if closed:
                    break
        blocks.append(block)
        i = block[-1][0] + 1
    return blocks


def _key_lines(text: str, name: str, key: str) -> list[int]:
    """Indices of the lines setting *key* at the top level of a ``%name`` block (case-insensitive)."""
    lines = text.splitlines()
    found = []
    for block in _block_lines(text, name):
        for k, (index, depth) in enumerate(block):
            words = lines[index].partition("#")[0].split()[k == 0:]  # past %name
            if depth == 0 and len(words) > 1 and words[0].lower() == key.lower():
                found.append(index)
    return found


_KEY_VALUE_RE = "(?i)(\\b{key}[ \t]+)([^\\s#]+)"


def block_values(text: str, name: str, key: str) -> list[str]:
    """The values *key* has at the top level of *text*'s ``%name`` blocks."""
    lines = text.splitlines()
    pattern = re.compile(_KEY_VALUE_RE.format(key=re.escape(key)))
    return [m.group(2) for i in _key_lines(text, name, key)
            if (m := pattern.search(lines[i].partition("#")[0]))]


def edit_block_key(text: str, name: str, key: str, change) -> str:
    """*text* with each top-level *key* of its ``%name`` blocks set to ``change(old value)``."""
    lines = text.splitlines(keepends=True)
    pattern = re.compile(_KEY_VALUE_RE.format(key=re.escape(key)))
    for i in _key_lines(text, name, key):
        code, hash_, comment = lines[i].partition("#")
        lines[i] = pattern.sub(lambda m: m.group(1) + change(m.group(2)), code, count=1) + hash_ + comment
    return "".join(lines)


def insert_before_geometry(text: str, block: str) -> str:
    """*text* with *block* right before its ``*xyz``/``*xyzfile`` line, else at its end."""
    if _GEOMETRY_RE.search(text):
        return _GEOMETRY_RE.sub(lambda _: block, text, count=1)
    return text.rstrip() + "\n" + block


def set_block_key(text: str, name: str, key: str, value: str, change=None) -> str:
    """*text* with *key* in its ``%name`` block: existing ones set by ``change(old)``
    (default: *value*), else added to the first block, else a new block before the geometry."""
    if _key_lines(text, name, key):
        return edit_block_key(text, name, key, change or (lambda _old: value))
    blocks = _block_lines(text, name)
    if not blocks:
        return insert_before_geometry(text, f"%{name}\n  {key} {value}\nend\n\n")
    lines = text.splitlines(keepends=True)
    first = blocks[0][0][0]
    if len(blocks[0]) == 1:
        # One-line block: "%geom MaxIter 100 end".
        lines[first] = re.sub(rf"(%{name}\b)", rf"\1 {key} {value}", lines[first], count=1, flags=re.IGNORECASE)
    else:
        lines[first] = lines[first] if lines[first].endswith("\n") else lines[first] + "\n"
        lines.insert(first + 1, f"  {key} {value}\n")
    return "".join(lines)


def nbo_block(keywords: str) -> str:
    """A ``%nbo`` block requesting *keywords* on top of the NPA summary, plus the archive."""
    # A keyword list replaces ORCA's default one, and with it ARCHIVE (the FILE.47).
    if not re.search(r"\bARCHIVE\b", keywords, re.IGNORECASE):
        keywords = f"{keywords} ARCHIVE"
    return f'%nbo\n  NBOKEYLIST = "$NBO {keywords} $END"\nend\n'


def with_nbo(header: str, keywords: str) -> str:
    """*header* with the NBO keyword, plus a keyword-list block when *keywords*."""
    if has_block(header, "nbo"):
        raise HeaderConflict(
            "The header already has a %nbo block; this job adds its own."
        )
    header = with_keyword(header, "NBO")
    if keywords:
        header = append_block(header, nbo_block(keywords))
    return header


def with_stability(header: str) -> str:
    """*header* with SCF stability analysis, last in its last ``%scf`` block if it has one.

    Last: ORCA 7 aborts on a ``Convergence`` that directly follows ``STABPerform true``.
    """
    masked = re.sub(r"#[^\n]*", lambda m: " " * len(m.group(0)), header)
    if re.search(r"\bSTABPerform\b", masked, re.IGNORECASE):
        raise HeaderConflict("The header already sets STABPerform; this job adds its own.")
    found = _block_lines(header, "scf")
    if not found:
        return append_block(header, STABILITY_BLOCK)
    lines = header.splitlines(keepends=True)
    last = found[-1][-1][0]
    code, hash_, comment = lines[last].partition("#")
    words = code.split()
    if len(found[-1]) == 1 or (words and words[0].lower() != "end" and words[-1].lower() == "end"):
        # One-line block "%scf MaxIter 100 end", or a last key line "  MaxIter 100 end".
        at = code.lower().rindex("end")
        lines[last] = code[:at] + "STABPerform true " + code[at:] + hash_ + comment
    elif words and words[0].lower() == "end":
        lines.insert(last, "  STABPerform true\n")
    else:
        # An unclosed block ends the header.
        lines[last] = lines[last].rstrip("\n") + "\n  STABPerform true\n"
    return "".join(lines)


def with_reactivity(header: str, task_type: str, multiplicity: int, nbo_keywords: str) -> str:
    """*header* with Hirshfeld, ``%elprop``, NBO with Wiberg indices and, on an
    open-shell vertical, stability analysis."""
    if has_block(header, "elprop"):
        raise HeaderConflict("The header already has a %elprop block; this job adds its own.")
    keywords = REACTIVITY_NBO_KEYWORDS.split()
    for keyword in nbo_keywords.split():
        if keyword.upper() not in (k.upper() for k in keywords):
            keywords.append(keyword)
    header = with_nbo(append_block(with_keyword(header, "Hirshfeld"), ELPROP_BLOCK), " ".join(keywords))
    if task_type.startswith("singlepoint_vert_") and multiplicity > 1:
        header = with_stability(header)
    return header


def densities_block(
    grid, eldens_file: str, spindens_file: str, *, eldens: bool, spindens: bool,
) -> Optional[str]:
    """A ``%plots`` block for the requested cubes, or None when neither applies."""
    if not (eldens or spindens):
        return None
    lines = [f"  dim1 {grid}", f"  dim2 {grid}", f"  dim3 {grid}", "  Format Gaussian_Cube"]
    if eldens:
        lines.append(f'  ElDens("{eldens_file}");')
    if spindens:
        lines.append(f'  SpinDens("{spindens_file}");')
    return "\n".join(["%plots", *lines, "end"]) + "\n"


def with_densities(header: str, options: dict, multiplicity: int) -> str:
    """*header* with a ``%plots`` block for the requested cubes; unchanged if none apply."""
    if has_block(header, "plots"):
        raise HeaderConflict(
            "The header already has a %plots block; this job adds its own."
        )
    # A legacy header brings KeepDens itself.
    if "advanced" in options and not has_keyword(header, "KeepDens"):
        header = with_keyword(header, "KeepDens")
    defaults = categories.OPTIONS[categories.DENSITIES]
    eldens = bool(options.get("density_eldens", defaults["density_eldens"]))
    spindens = bool(options.get("density_spindens", defaults["density_spindens"])) and multiplicity > 1
    block = densities_block(
        options.get("density_grid", defaults["density_grid"]),
        options.get("density_eldens_file", defaults["density_eldens_file"]),
        options.get("density_spindens_file", defaults["density_spindens_file"]),
        eldens=eldens, spindens=spindens,
    )
    return append_block(header, block) if block else header


def is_tight_optimization(task_type: str, options: dict) -> bool:
    """Whether a job of *task_type* is an ESD optimisation, run tight."""
    return task_type == "optimization" and (
        options.get("esd_role") in ("S1", "T1")
        or bool(options.get(categories.ESD) and not options.get("esd_added_later"))
    )


def nmr_trailer(options: Optional[dict]) -> str:
    """The %eprnmr block an NMR job puts after its geometry: the EFG of each requested As and N."""
    from autodft.categories import EFG_NUCLEI

    wanted = [n for n in EFG_NUCLEI if n in (options or {}).get("nmr_nuclei", [])]
    if not wanted:
        return ""
    # ORCA reads Nuclei only after the coordinates.
    return "%eprnmr\n" + "".join(f"  Nuclei = all {n} {{fgrad}}\n" for n in wanted) + "end\n"


def compose_header(
    task_type: str, header: str, options: Optional[dict] = None, multiplicity: int = 1,
) -> str:
    """The header a job of *task_type* runs with; other types get *header* itself.

    *options* is the task's state metadata, where per-submission settings
    such as ``uvvis_nroots`` live. *multiplicity* is the job's own, for the
    spin-density and stability-analysis rules (open shell only).
    """
    options = options or {}
    if task_type == "singlepoint_uvvis":
        defaults = categories.OPTIONS[categories.UVVIS]
        return with_tddft(
            header,
            nroots=options.get("uvvis_nroots", defaults["uvvis_nroots"]),
            tda=bool(options.get("uvvis_tda", defaults["uvvis_tda"])),
        )
    if task_type == "singlepoint_nmr":
        if options.get("nmr_method") == "dh":
            defaults = categories.OPTIONS[categories.NMR]
            return nmr_dh_header(
                header,
                nprocs=options.get("nmr_dh_nprocs", defaults["nmr_dh_nprocs"]),
                maxcore=options.get("nmr_dh_maxcore", defaults["nmr_dh_maxcore"]),
            )
        return with_keyword(header, "NMR")
    if task_type == "singlepoint_soc":
        # Equilibrium solvation, as in the S1 optimisation, keeps DELE consistent.
        solvated = {"cpcmeq": True} if _SOLVATION_RE.search(header) else {}
        return with_tddft(
            header, nroots=ESD_NROOTS, iroot=1, triplets=True, dosoc=True, tda=True, **solvated,
        )
    if task_type == "optimization" and options.get("esd_role") == "S1":
        # The lowest root (Kasha), not a followed one: root following also runs during
        # the numerical frequencies and corrupts the Hessian. ORCA solvates the excited
        # state in equilibrium only for analytic gradients, so cpcmeq is explicit.
        solvated = {"cpcmeq": True} if _SOLVATION_RE.search(header) else {}
        tight = header if "advanced" in options else with_tight_opt(header)
        return with_tddft(tight, nroots=S1_NROOTS, iroot=1, tda=True, **solvated)
    if is_tight_optimization(task_type, options):
        # ESD Hessians of T1 and of the S0 conformers (request_esd sits on S0 only).
        # Advanced settings get a %geom floor instead (rendered before composition).
        return header if "advanced" in options else with_tight_opt(header)
    if task_type in categories.REACTIVITY_TYPES and options.get(categories.REACTIVITY):
        # Reactivity's NBO takes the user's keywords when NBO is requested too.
        nbo_keywords = options.get("nbo_keywords", "") if options.get(categories.NBO) else ""
        header = with_reactivity(header, task_type, multiplicity, nbo_keywords)
        if task_type == "singlepoint" and options.get(categories.DENSITIES):
            header = with_densities(header, options, multiplicity)
        return header
    if task_type == "singlepoint":
        if options.get(categories.NBO):
            defaults = categories.OPTIONS[categories.NBO]
            header = with_nbo(header, options.get("nbo_keywords", defaults["nbo_keywords"]))
        if options.get(categories.DENSITIES):
            header = with_densities(header, options, multiplicity)
        return header
    return header


def _value(value) -> str:
    """*value* as ORCA writes it in a block."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)
