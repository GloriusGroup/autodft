"""Opt-in calculation categories beyond the S0 / T1 / ox / red states.

Each category is a ``request_metadata`` flag that only submissions made after
it existed carry. A molecule without the flag never takes its code path,
which is what keeps projects already in flight unaffected.
"""

from __future__ import annotations

import re
from typing import Optional

from sqlmodel import Session, select

ESD = "request_esd"
ESD_HT = "request_esd_ht"
UVVIS = "request_spec_uvvis"
IR = "request_spec_ir"
NMR = "request_spec_nmr"
DENSITIES = "request_densities"
NBO = "request_singlepoint_nbo"
REACTIVITY = "request_sp_reactivity"

CATEGORIES = (ESD, UVVIS, IR, NMR, DENSITIES, NBO, REACTIVITY)
LABELS = {ESD: "ESD", UVVIS: "UV/Vis", IR: "IR", NMR: "NMR", DENSITIES: "Densities", NBO: "NBO",
          REACTIVITY: "Reactivity"}
# The relaxed and vertical singlepoints Reactivity adds its blocks to.
REACTIVITY_TYPES = ("singlepoint", "singlepoint_vert_ox", "singlepoint_vert_red", "singlepoint_vert_spin_change")

# Categories whose jobs are built on the singlepoint header.
_ON_SP_HEADER = frozenset({ESD, UVVIS, NMR})

_FREQ_RE = re.compile(r"^\s*!.*\b(?:Freq|NumFreq|AnFreq)\b", re.IGNORECASE | re.MULTILINE)
_TDDFT_RE = re.compile(r"%(?:tddft|cis)\b", re.IGNORECASE)
# ORCA 6.1 has no native third derivatives for B88-exchange functionals, which
# TDDFT gradients need; their LibXC(...) versions work (CAM-B3LYP is fine).
# A route-line token of its own, so LibXC(B3LYP) and CAM-B3LYP do not match.
# A refused header is cheaper than a wave of failed S1 optimisations tripping
# the circuit breaker.
_NATIVE_B88_RE = re.compile(
    r"^\s*!(?:.*\s)?(?:RI-)?(?:B3LYP|BLYP|BP86|BP|B3P86|B3PW91|BPW91|B1LYP|BHANDHLYP|B2PLYP"
    r"|B2GP-PLYP|X3LYP)(?![\w(])",
    re.IGNORECASE | re.MULTILINE,
)
# Native wB97X-D4 (the wB97X-D3BJ exchange) has no third derivative for TDDFT
# gradients either; ORCA aborts with "Invalid or unknown value for Exchange in DFT GXC".
_NO_TDDFT_GRADIENT_RE = re.compile(
    r"^\s*!(?:.*\s)?wB97X-(?:D4|D3BJ)(?![\w(])", re.IGNORECASE | re.MULTILINE,
)
# ORCA 7 has no TDDFT gradients for the r2SCAN family ("Third derivatives of the
# current functional are not available"); ORCA 6.1 has them.
_NO_TDDFT_GRADIENT_ORCA7_RE = re.compile(
    r"^\s*!(?:[^#\n]*\s)?(r2SCAN(?:0|h|50)?(?:-3c|-D\d\w*)?)(?![\w(-])", re.IGNORECASE | re.MULTILINE,
)
# def2 puts an ECP on every element past Kr, and ORCA has no SOC integrals
# for ECPs; a scalar-relativistic all-electron header is the way around it.
ECP_MIN_Z = 37
# NMR methods: the singlepoint header's own, or a double hybrid in pcSseg-3,
# which ORCA 6.1 has for H-Kr only.
NMR_METHODS = ("singlepoint", "dh")
NMR_DH_MAX_Z = 36
_RELATIVISTIC_RE = re.compile(r"^\s*!.*\b(?:ZORA|DKH2?|X2C)\b", re.IGNORECASE | re.MULTILINE)
_OPT_TOKEN = r"\w*Opt(?:TS|H)?"
_SP_CONFLICTS = (
    (re.compile(r"%tddft\b", re.IGNORECASE), "%tddft"),
    (re.compile(r"%cis\b", re.IGNORECASE), "%cis"),
    (re.compile(r"%eprnmr\b", re.IGNORECASE), "%eprnmr"),
    (re.compile(r"%esd\b", re.IGNORECASE), "%esd"),
    (re.compile(r"^\s*!.*\bNMR\b", re.IGNORECASE | re.MULTILINE), "the NMR keyword"),
    (re.compile(r"^\s*!.*\bESD\b", re.IGNORECASE | re.MULTILINE), "the ESD keyword"),
    (_FREQ_RE, "a frequency keyword (Freq, NumFreq, AnFreq)"),
    (re.compile(rf"^\s*!.*\b{_OPT_TOKEN}\b", re.IGNORECASE | re.MULTILINE), "an optimisation keyword"),
)
# Densities and NBO add their own %plots / %nbo block to the singlepoint
# header; checked only against the category that would collide with it.
_DENSITY_CONFLICT = (re.compile(r"%plots\b", re.IGNORECASE), "%plots")
_NBO_CONFLICTS = (
    (re.compile(r"^\s*!.*\bNBO\b", re.IGNORECASE | re.MULTILINE), "the NBO keyword"),
    (re.compile(r"%nbo\b", re.IGNORECASE), "%nbo"),
)
_REACTIVITY_CONFLICTS = (
    (re.compile(r"^\s*!.*\bHirshfeld\b", re.IGNORECASE | re.MULTILINE), "the Hirshfeld keyword"),
    (re.compile(r"%elprop\b", re.IGNORECASE), "%elprop"),
    *_NBO_CONFLICTS,
    # Comments masked like blocks.with_stability.
    (re.compile(r"^[^#\n]*\bSTABPerform\b", re.IGNORECASE | re.MULTILINE), "STABPerform"),
)
# No leading "-" (submit.cmd's `cp *.cube` would read it as an option) or
# "." (a dotfile the same glob never matches).
_CUBE_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}\.cube\Z")
# No $, quotes or newlines: nbo_keywords goes inside NBOKEYLIST = "$NBO ... $END".
_NBO_KEYWORDS_RE = re.compile(r"^[A-Za-z0-9 =_.,+-]{0,200}\Z")

# Settings each category takes, with defaults. Stored -- defaults filled in --
# only when the category is requested.
OPTIONS: dict[str, dict] = {
    ESD: {"esd_tn_window_ev": 0.3, "esd_temperature_k": 298.15, "esd_ic": False,
          # With request_esd_ht: which rates get Herzberg-Teller, and at which level.
          "esd_ht_scope": "all", "esd_ht_method": "sp"},
    UVVIS: {"uvvis_nroots": 20, "uvvis_tda": False},
    # nmr_dh_*: cores and MB per core of a dh NMR job; its MP2 response needs ~6 GB per core at 30 atoms.
    # nmr_reference: the 1H/13C reference compound, chloroform or TMS (19F always CFCl3).
    NMR: {"nmr_nuclei": ["H", "C", "F"], "nmr_method": "singlepoint", "nmr_dh_nprocs": 12, "nmr_dh_maxcore": 6000,
          "nmr_reference": "chcl3"},
    DENSITIES: {
        "density_eldens": True,
        "density_spindens": True,
        "density_grid": 75,
        "density_eldens_file": "ElDens.cube",
        "density_spindens_file": "SpinDens.cube",
    },
    NBO: {"nbo_keywords": ""},
    REACTIVITY: {},
}
# "all": every rate may get HT; "s1": fluorescence and S1->Tn ISC only.
ESD_HT_SCOPES = ("all", "s1")
# "sp": HT jobs at the singlepoint level; "opt": at the optimisation level.
ESD_HT_METHODS = ("sp", "opt")
UVVIS_NROOTS_MAX = 100
# As and N (14N) have no reference compound: their shielding and EFG tensor are reported raw.
NMR_NUCLEI = ("H", "C", "F", "Si", "As", "N")
EFG_NUCLEI = ("As", "N")
NMR_DH_NPROCS_MAX = 64
NMR_DH_MAXCORE_RANGE = (1000, 16000)
NMR_REFERENCES = ("chcl3", "tms")
# Stored only with nmr_method "dh".
RESOURCE_OPTIONS = ("nmr_dh_nprocs", "nmr_dh_maxcore")
# Resources and analysis choices: a different value is no conflict with an existing molecule.
FREE_OPTIONS = (*RESOURCE_OPTIONS, "nmr_reference")

# The stage flags a row without them runs, as SubmitRequest defaults them.
REQUEST_DEFAULTS = {
    "request_confsearch": True,
    "request_optimization": True,
    "request_singlepoint": True,
    "request_singlepoint_vertical_excitations": True,
}


def request_flag(metadata: dict, key: str):
    """*metadata*'s stage flag *key*, else its REQUEST_DEFAULTS value."""
    return metadata.get(key, REQUEST_DEFAULTS[key])


def requested(metadata: dict) -> set[str]:
    """The categories *metadata* asks for."""
    return {key for key in CATEGORIES if metadata.get(key)}


def options(metadata: dict) -> dict:
    """The settings of the requested categories, defaults filled in."""
    out: dict = {}
    for key in sorted(requested(metadata)):
        for name, default in OPTIONS.get(key, {}).items():
            value = metadata.get(name, default)
            # Lists are copied so no caller can mutate a shared default.
            out[name] = list(value) if isinstance(value, list) else value
    if out.get("nmr_method") != "dh":
        for name in RESOURCE_OPTIONS:
            out.pop(name, None)
    return out


def snapshot(metadata: dict) -> dict:
    """Category keys and settings to store with a state: only for requested
    categories, so an unflagged submission's metadata stays as it was."""
    flags = {key: True for key in (*CATEGORIES, ESD_HT) if metadata.get(key)}
    return {**flags, **options(metadata)}


def every_state_snapshot(metadata: dict) -> dict:
    """Densities, NBO and Reactivity settings for every state's own energy
    singlepoint, not only S0's -- ``{}`` when none is requested.

    ``request_singlepoint_nbo`` itself already flows onto every state through
    ``_create_state``'s defaults, so only its ``nbo_keywords`` option is
    added here.
    """
    out: dict = {}
    if metadata.get(DENSITIES):
        out[DENSITIES] = True
        out.update({name: metadata.get(name, default)
                    for name, default in OPTIONS[DENSITIES].items()})
    if metadata.get(NBO):
        out.update({name: metadata.get(name, default)
                    for name, default in OPTIONS[NBO].items()})
    if metadata.get(REACTIVITY):
        out[REACTIVITY] = True
    return out


def esd_settings(metadata: dict) -> dict:
    """The HT switch and ESD options, for the S1 and T1 states whose jobs read them."""
    settings = {name: metadata.get(name, default) for name, default in OPTIONS[ESD].items()}
    return {ESD_HT: bool(metadata.get(ESD_HT)), **settings}


def on_s0(description: str, metadata: dict, key: str) -> bool:
    """Whether a state asks for the S0-only category *key*."""
    return description == "S0" and bool(metadata.get(key))


def rejection(
    check: dict,
    metadata: dict,
    header_optimization: Optional[str],
    header_singlepoint: Optional[str],
    advanced: Optional[dict] = None,
    orca_version: Optional[str] = None,
) -> Optional[str]:
    """Why the requested categories cannot run for this molecule, or None.

    *check* carries the reference's ``multiplicity`` and ``max_atomic_number``
    (and ``single_atom``). With *advanced* the optimisations always run Freq.
    *orca_version* overrides the request's own (None: the legacy 6.1).
    """
    if orca_version:
        from autodft.qm.orca import versions

        metadata = {**metadata, versions.METADATA_KEY: orca_version}
    if metadata.get(ESD_HT) and not metadata.get(ESD):
        return "request_esd_ht only applies together with request_esd."

    wanted = requested(metadata)
    if check.get("single_atom"):
        reason = _atom_rejection(check, metadata, wanted, header_optimization)
        if reason:
            return reason
    if not wanted:
        return None

    closed_shell = sorted(LABELS[key] for key in wanted & {ESD, NMR})
    if closed_shell and check.get("multiplicity") != 1:
        return (
            f"{', '.join(closed_shell)} needs a closed-shell singlet reference; "
            f"this molecule has multiplicity {check.get('multiplicity')}."
        )

    if not request_flag(metadata, "request_optimization"):
        labels = ", ".join(sorted(LABELS[key] for key in wanted))
        return f"{labels} needs the optimisation stage."

    headers = (header_optimization or "", header_singlepoint or "")
    for key, rule in _CATEGORY_RULES:
        if key in wanted:
            reason = rule(check, metadata, *headers, advanced)
            if reason:
                return reason

    if wanted & _ON_SP_HEADER:
        for pattern, label in _SP_CONFLICTS:
            if pattern.search(headers[1]):
                return (
                    f"The singlepoint header already contains {label}. UV/Vis, "
                    f"NMR and ESD add their own blocks to it; pick a plain "
                    f"singlepoint header."
                )
    return None


# A single atom has no vibrations: no IR spectrum, and no ESD rates (nor an S1 to optimise).
_NEEDS_VIBRATIONS = (ESD, IR)


# Job types ORCA aborts on one atom that the frequency job does not strip (blocks.frequency_of).
_ATOM_OPT_RE = re.compile(rf"\b(?:{_OPT_TOKEN}|ScanTS)\b", re.IGNORECASE)


def _atom_rejection(check: dict, metadata: dict, wanted: set[str],
                    header_optimization: Optional[str]) -> Optional[str]:
    """Why a single atom cannot run *metadata*'s request, or None."""
    from autodft.qm.orca.blocks import frequency_of, keyword_lines

    if not request_flag(metadata, "request_optimization"):
        return ("A single atom has no conformer search; its optimisation stage (a frequency job) "
                "is what gives it a geometry, so it cannot be turned off.")
    found = [m.group(0) for line in keyword_lines(frequency_of(header_optimization or ""))
             if (m := _ATOM_OPT_RE.search(line))]
    if found:
        return (f"The optimisation header has {found[0]}, which ORCA cannot run on a single atom; "
                f"its optimisation stage runs as Freq alone.")
    z, charge = check.get("max_atomic_number") or 0, check.get("charge") or 0
    if metadata.get("request_ox") and z - charge == 1:
        return "Oxidising a one-electron atom leaves no electrons to calculate."
    if metadata.get("request_red"):
        from autodft.engine.entrypoint_processor import full_shell

        if full_shell(z, charge):
            return "Reducing an atom with a full valence shell puts the electron into the next shell, unbound."
    refused = sorted(LABELS[key] for key in wanted if key in _NEEDS_VIBRATIONS)
    if refused:
        return f"{', '.join(refused)} needs molecular vibrations, which a single atom does not have."
    return None


def _esd_rejection(check: dict, metadata: dict, header_optimization: str, header_singlepoint: str,
                   advanced: Optional[dict]) -> Optional[str]:
    """Why ESD cannot run, or None."""
    if not request_flag(metadata, "request_singlepoint"):
        return (
            "ESD needs the energy singlepoint stage; its energies pick the "
            "lowest conformer and set the rates."
        )
    if advanced is None and not _FREQ_RE.search(header_optimization):
        return (
            "ESD needs Freq in the optimisation header; the rates are built "
            "from the S0, S1 and T1 Hessians."
        )
    if _TDDFT_RE.search(header_optimization):
        return (
            "ESD adds its own %tddft block to the optimisation header for the "
            "S1 optimisation; pick an optimisation header without one."
        )
    if _NATIVE_B88_RE.search(header_optimization):
        return (
            "ESD's S1 optimisation needs TDDFT gradients, which ORCA 6.1 cannot "
            "compute with a native B88 functional (B3LYP, BLYP, BP86, ...); use "
            "its LibXC version in the optimisation header, e.g. !LibXC(B3LYP)."
        )
    if _NO_TDDFT_GRADIENT_RE.search(header_optimization):
        return (
            "ESD's S1 optimisation needs TDDFT gradients, which ORCA 6.1 cannot "
            "compute with wB97X-D4 / wB97X-D3BJ; use an optimisation header with "
            "wB97X-D3 for ESD."
        )
    no_gradient = _NO_TDDFT_GRADIENT_ORCA7_RE.search(header_optimization)
    from autodft.qm.orca import versions

    major = int(versions.of(metadata).split(".")[0])
    if no_gradient and major >= 7:
        return (
            f"ESD needs TD-DFT excited-state gradients, which ORCA {major} does not provide for "
            f"{no_gradient.group(1)}; choose ORCA 6.1 or a hybrid optimisation header (e.g. wB97X-D3/def2-SVP)."
        )
    past_kr = (check.get("max_atomic_number") or 0) >= ECP_MIN_Z
    if past_kr and not _RELATIVISTIC_RE.search(header_singlepoint):
        return (
            "ESD needs spin-orbit coupling, which ORCA cannot compute for "
            "atoms on an effective core potential (def2 puts one on every "
            "element past Kr, e.g. I). Use a singlepoint header with a "
            "scalar-relativistic all-electron setup (ZORA/DKH/X2C) instead."
        )
    if (past_kr and metadata.get(ESD_HT) and metadata.get("esd_ht_method") == "opt"
            and not _RELATIVISTIC_RE.search(header_optimization)):
        return (
            "Herzberg-Teller at the optimisation level runs spin-orbit coupling on the "
            "optimisation header, which has no scalar-relativistic all-electron setup "
            "for the elements past Kr; use esd_ht_method sp."
        )
    window = metadata.get("esd_tn_window_ev", OPTIONS[ESD]["esd_tn_window_ev"])
    if not _number(window) or not 0 <= window <= 1:
        return "The ESD triplet window must be between 0 and 1 eV (esd_tn_window_ev)."
    temperature = metadata.get("esd_temperature_k", OPTIONS[ESD]["esd_temperature_k"])
    if not _number(temperature) or not 0 < temperature <= 1000:
        return "The ESD temperature must be above 0 and at most 1000 K (esd_temperature_k)."
    if not isinstance(metadata.get("esd_ic", False), bool):
        return "esd_ic must be true or false."
    if metadata.get("esd_ht_scope", OPTIONS[ESD]["esd_ht_scope"]) not in ESD_HT_SCOPES:
        return f"esd_ht_scope must be one of {', '.join(ESD_HT_SCOPES)}."
    if metadata.get("esd_ht_method", OPTIONS[ESD]["esd_ht_method"]) not in ESD_HT_METHODS:
        return f"esd_ht_method must be one of {', '.join(ESD_HT_METHODS)}."
    return None


def _uvvis_rejection(check: dict, metadata: dict, header_optimization: str, header_singlepoint: str,
                     advanced: Optional[dict]) -> Optional[str]:
    """Why UV/Vis cannot run, or None."""
    nroots = metadata.get("uvvis_nroots", OPTIONS[UVVIS]["uvvis_nroots"])
    if isinstance(nroots, bool) or not isinstance(nroots, int) or not 1 <= nroots <= UVVIS_NROOTS_MAX:
        return f"UV/Vis needs between 1 and {UVVIS_NROOTS_MAX} excited states (uvvis_nroots)."
    return None


def _nmr_rejection(check: dict, metadata: dict, header_optimization: str, header_singlepoint: str,
                   advanced: Optional[dict]) -> Optional[str]:
    """Why NMR cannot run, or None."""
    from autodft.qm.orca.resources import MAX_JOB_MEM_MB, slurm_mem

    nuclei = metadata.get("nmr_nuclei", OPTIONS[NMR]["nmr_nuclei"])
    if not isinstance(nuclei, list) or not nuclei or any(n not in NMR_NUCLEI for n in nuclei):
        return (
            f"NMR nuclei must be a non-empty subset of "
            f"{', '.join(NMR_NUCLEI)} (nmr_nuclei)."
        )
    method = metadata.get("nmr_method", OPTIONS[NMR]["nmr_method"])
    if method not in NMR_METHODS:
        return f"The NMR method must be one of {', '.join(NMR_METHODS)} (nmr_method)."
    if metadata.get("nmr_reference", OPTIONS[NMR]["nmr_reference"]) not in NMR_REFERENCES:
        return f"The NMR reference must be one of {', '.join(NMR_REFERENCES)} (nmr_reference)."
    if method != "dh":
        return None
    nprocs = metadata.get("nmr_dh_nprocs", OPTIONS[NMR]["nmr_dh_nprocs"])
    maxcore = metadata.get("nmr_dh_maxcore", OPTIONS[NMR]["nmr_dh_maxcore"])
    low, high = NMR_DH_MAXCORE_RANGE
    if not (_integer(nprocs) and 1 <= nprocs <= NMR_DH_NPROCS_MAX):
        return f"High-accuracy NMR cores must be an integer from 1 to {NMR_DH_NPROCS_MAX} (nmr_dh_nprocs)."
    if not (_integer(maxcore) and low <= maxcore <= high):
        return f"High-accuracy NMR memory must be {low}-{high} MB per core (nmr_dh_maxcore)."
    if slurm_mem(nprocs, maxcore) > MAX_JOB_MEM_MB:
        return (f"High-accuracy NMR asks for {nprocs} x {maxcore} MB; one job must stay within "
                f"{MAX_JOB_MEM_MB // 1000} GB (nmr_dh_nprocs x nmr_dh_maxcore).")
    if (check.get("max_atomic_number") or 0) > NMR_DH_MAX_Z:
        return (
            "High-accuracy NMR runs in the pcSseg-3 basis, which ORCA only "
            "has for H to Kr; this molecule has an element past Kr "
            f"(Z = {check.get('max_atomic_number')}). Use the singlepoint method instead."
        )
    return None


def _ir_rejection(check: dict, metadata: dict, header_optimization: str, header_singlepoint: str,
                  advanced: Optional[dict]) -> Optional[str]:
    """Why IR cannot run, or None."""
    if advanced is None and not _FREQ_RE.search(header_optimization):
        return (
            "IR needs Freq in the optimisation header; its spectrum comes from "
            "the frequency calculation."
        )
    return None


def _densities_rejection(check: dict, metadata: dict, header_optimization: str, header_singlepoint: str,
                         advanced: Optional[dict]) -> Optional[str]:
    """Why Densities cannot run, or None."""
    if not request_flag(metadata, "request_singlepoint"):
        return (
            "Densities needs the energy singlepoint stage; the cube files "
            "come from that job."
        )
    if _DENSITY_CONFLICT[0].search(header_singlepoint):
        return (
            f"The singlepoint header already contains {_DENSITY_CONFLICT[1]}. "
            f"Densities adds its own %plots block; use the tick box instead."
        )
    defaults = OPTIONS[DENSITIES]
    if not (metadata.get("density_eldens", defaults["density_eldens"])
            or metadata.get("density_spindens", defaults["density_spindens"])):
        return "Densities needs at least one of density_eldens / density_spindens."
    grid = metadata.get("density_grid", defaults["density_grid"])
    if isinstance(grid, bool) or not isinstance(grid, int) or not 10 <= grid <= 300:
        return "density_grid must be an integer between 10 and 300."
    eldens_file = metadata.get("density_eldens_file", defaults["density_eldens_file"])
    spindens_file = metadata.get("density_spindens_file", defaults["density_spindens_file"])
    if (not isinstance(eldens_file, str) or not isinstance(spindens_file, str)
            or not _CUBE_NAME_RE.match(eldens_file) or not _CUBE_NAME_RE.match(spindens_file)):
        return (
            "density_eldens_file and density_spindens_file must look like "
            "NAME.cube (letters, digits, _.- only)."
        )
    if eldens_file == spindens_file:
        return "density_eldens_file and density_spindens_file must differ."
    return None


def _nbo_rejection(check: dict, metadata: dict, header_optimization: str, header_singlepoint: str,
                   advanced: Optional[dict]) -> Optional[str]:
    """Why NBO cannot run, or None."""
    if not request_flag(metadata, "request_singlepoint"):
        return "NBO needs the energy singlepoint stage; it runs inside that job."
    for pattern, label in _NBO_CONFLICTS:
        if pattern.search(header_singlepoint):
            return (
                f"The singlepoint header already contains {label}. NBO adds "
                f"its own %nbo block; use the tick box instead."
            )
    keywords = metadata.get("nbo_keywords", OPTIONS[NBO]["nbo_keywords"])
    if not isinstance(keywords, str) or not _NBO_KEYWORDS_RE.match(keywords):
        return (
            "nbo_keywords may only contain letters, digits, spaces and "
            "=_.,+- -- no $, quotes or newlines (nbo_keywords)."
        )
    return None


def _reactivity_rejection(check: dict, metadata: dict, header_optimization: str, header_singlepoint: str,
                          advanced: Optional[dict]) -> Optional[str]:
    """Why Reactivity cannot run, or None."""
    if not request_flag(metadata, "request_singlepoint"):
        return "Reactivity needs the energy singlepoint stage; it runs inside those jobs."
    for pattern, label in _REACTIVITY_CONFLICTS:
        if pattern.search(header_singlepoint):
            return (
                f"The singlepoint header already contains {label}. Reactivity adds "
                f"Hirshfeld, %elprop, NBO and stability analysis itself; pick a header without it."
            )
    return None


# Each category's own rules, in the order its rejection is reported.
_CATEGORY_RULES = (
    (ESD, _esd_rejection),
    (UVVIS, _uvvis_rejection),
    (NMR, _nmr_rejection),
    (IR, _ir_rejection),
    (DENSITIES, _densities_rejection),
    (NBO, _nbo_rejection),
    (REACTIVITY, _reactivity_rejection),
)


def nbo_unavailable(settings) -> Optional[str]:
    """Why NBO (and so Reactivity) cannot run given *settings*, or None.

    Kept apart from ``rejection`` (which is settings-free) so the API and CLI
    can check it once, against the process's own configuration.
    """
    if not settings.orca.nbo_exe:
        return "NBO is not available: [orca].nbo_exe is not configured."
    return None


# Run inside the energy singlepoints, so a finished molecule cannot gain them.
SUBMIT_ONLY = (DENSITIES, NBO, REACTIVITY)
# Categories that need [orca].nbo_exe.
NBO_NEEDED = frozenset({NBO, REACTIVITY})


def extension(
    session: Session, project_name: str, canonical_smiles: str, wanted: set[str],
) -> tuple[Optional[str], set[str]]:
    """What extending an existing molecule with *wanted* adds, or why it cannot.

    Categories it already has stay as they are, whatever options the request
    carries; densities and NBO only come with the first submission.
    """
    added = wanted - present(session, project_name, canonical_smiles)
    late = sorted(LABELS[key] for key in added & set(SUBMIT_ONLY))
    if late:
        return (f"{', '.join(late)} run inside the energy singlepoints and can only be chosen "
                f"when the molecule is first submitted."), set()
    return None, added


def present(session: Session, project_name: str, canonical_smiles: str) -> set[str]:
    """The categories the molecule's S0 states already ask for (empty if it does not exist)."""
    from autodft.models.molecule import Molecule, species
    from autodft.models.state import MoleculeState, state_metadata

    molecule = session.exec(
        select(Molecule).where(Molecule.smiles == canonical_smiles, Molecule.project_name == project_name, species())
    ).first()
    if molecule is None:
        return set()
    have: set[str] = set()
    for state in session.exec(
        select(MoleculeState).where(MoleculeState.molecule_id == molecule.id, MoleculeState.description == "S0")
    ).all():
        have |= requested(state_metadata(state))
    return have


def existing_conflict(
    session: Session, project_name: str, canonical_smiles: str, wanted: set[str],
    requested_options: Optional[dict] = None, advanced: Optional[dict] = None,
    headers: tuple = (None, None, None), orca_version: Optional[str] = None, queued: Optional[dict] = None,
) -> Optional[str]:
    """Refuse categories for a molecule that already exists without them, or
    with different options for them, other Advanced method settings
    (*advanced* None is a legacy submission) at the same *headers* (texts),
    or another ORCA version (*orca_version* None is the legacy one) at any headers.
    *queued* (``queued_by_smiles``) also checks submissions of it still in the queue when it does not exist yet.

    Categories are only added to new molecules: finished work is never
    extended, so a molecule computed before a category existed stays as it was.
    """
    from autodft.models.header import header_texts
    from autodft.models.molecule import Molecule, species
    from autodft.models.state import MoleculeState, state_metadata

    texts = tuple(text or None for text in headers)
    molecule = session.exec(
        select(Molecule).where(
            Molecule.smiles == canonical_smiles,
            Molecule.project_name == project_name,
            species(),
        )
    ).first()
    if molecule is not None:
        # Only states at these headers would be reused (and the new settings dropped).
        rows = [(state_metadata(state), texts == header_texts(session, (
            state.confsearch_header_id, state.optimization_header_id, state.singlepoint_header_id)))
            for state in session.exec(
                select(MoleculeState).where(
                    MoleculeState.molecule_id == molecule.id,
                    MoleculeState.description == "S0",
                )
            ).all()]
        return _conflict(f"{canonical_smiles} already exists in {project_name} (molecule {molecule.id})",
                         rows, wanted, requested_options, advanced, orca_version)
    for entry, metadata in (queued or {}).get(canonical_smiles, ()):
        same_headers = texts == (
            entry.header_confsearch or None, entry.header_optimization or None, entry.header_singlepoint or None)
        reason = _conflict(f"{canonical_smiles} is already queued in {project_name} (entrypoint {entry.id})",
                           [(metadata, same_headers)], wanted, requested_options, advanced, orca_version)
        if reason:
            return reason
    return None


def queued_by_smiles(session: Session, project_name: str) -> dict[str, list]:
    """``{canonical SMILES: [(entrypoint, metadata)]}`` of *project_name*'s unprocessed new submissions;
    built once per request, as each row is canonicalized."""
    import json

    from sqlmodel import col

    from autodft.engine.entrypoint_processor import canonicalize_smiles
    from autodft.models.entrypoint import CalculationEntrypoint, entry_project_column

    found: dict[str, list] = {}
    for entry in session.exec(
        select(CalculationEntrypoint).where(
            entry_project_column() == project_name,
            col(CalculationEntrypoint.time_started).is_(None),
        ).order_by(col(CalculationEntrypoint.id))
    ).all():
        metadata = json.loads(entry.request_metadata or "{}")
        if not metadata.get("extend"):
            found.setdefault(canonicalize_smiles(entry.smiles), []).append((entry, metadata))
    return found


def _conflict(
    subject: str, rows: list, wanted: set[str], requested_options: Optional[dict],
    advanced: Optional[dict], orca_version: Optional[str],
) -> Optional[str]:
    """``existing_conflict`` against *rows*, ``(S0 metadata, at the requested headers)``, named *subject*."""
    from autodft.qm.orca import versions

    have: set[str] = set()
    stored_metadata: dict = {}
    settings_conflict = None
    wanted_version = versions.of({versions.METADATA_KEY: orca_version})
    for metadata, same_headers in rows:
        if versions.of(metadata) != wanted_version:
            # Every state of a molecule runs one ORCA version.
            return (
                f"{subject} on ORCA {versions.of(metadata)}, {wanted_version} requested; a molecule runs one "
                f"ORCA version, so submit it with orca_version {versions.of(metadata)!r} or into another project."
            )
        have |= requested(metadata)
        stored_metadata.update(metadata)
        if same_headers and not settings_conflict:
            settings_conflict = _settings_difference(metadata, advanced)
    if settings_conflict:
        return (
            f"{subject} at these headers: {settings_conflict}; its states there keep their settings, so "
            f"submit it into another project or at other headers."
        )
    if not wanted:
        return None

    missing = sorted(LABELS[key] for key in wanted - have)
    if missing:
        return (
            f"{subject} without {', '.join(missing)}. Add them with the project's Extend, or submit it "
            f"into another project."
        )

    if requested_options is not None:
        stored_options = options(stored_metadata)

        def value(name: str, source: dict, source_metadata: dict):
            if name == ESD_HT:
                return bool(source_metadata.get(ESD_HT))
            found = source.get(name)
            # Nuclei are a set; their order means nothing.
            return sorted(found) if isinstance(found, list) else found

        for key in sorted(wanted):
            names = (*(n for n in OPTIONS.get(key, {}) if n not in FREE_OPTIONS),
                     *((ESD_HT,) if key == ESD else ()))
            for name in names:
                old = value(name, stored_options, stored_metadata)
                new = value(name, requested_options, requested_options)
                if old != new:
                    return (
                        f"{subject} with {name}={old!r}; category options apply to new molecules only, "
                        f"so submit it into another project."
                    )
    return None


def _settings_difference(metadata: dict, advanced: Optional[dict]) -> Optional[str]:
    """How a stored state's Advanced method settings differ from *advanced*'s, or None."""
    from autodft.qm.orca.advanced import method_settings, stored_method_settings

    stored = stored_method_settings(metadata)
    wanted = method_settings(advanced) if advanced else None
    if stored == wanted:
        return None
    if stored is None:
        return "the existing molecule was computed with header-embedded settings, Advanced settings requested"
    if wanted is None:
        return "the existing molecule was computed with Advanced settings, header-embedded settings requested"
    for stage, values in stored.items():
        for key, old in values.items():
            new = wanted.get(stage, {}).get(key)
            if old != new:
                return f"advanced.{stage}.{key} is {old} for the existing molecule, {new} requested"
    return "the Advanced method settings differ from the existing molecule's"


def _integer(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
