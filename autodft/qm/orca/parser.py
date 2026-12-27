"""ORCA output file parser.

Reads ``output.out`` (and optionally ``input.finalensemble.xyz``) produced
by an ORCA calculation and extracts energies, frequencies, normal modes,
and conformer ensembles.
"""

import ast
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from autodft.qm.base import QMEngine, QMResult

__all__ = ["OrcaParser", "failed_checks", "format_checks"]

logger = logging.getLogger(__name__)

# Imaginary modes softer than this (cm^-1) are treated as numerical noise
# rather than a saddle point. Hindered rotors and floppy side chains
# routinely produce -20 to -50 cm^-1 modes that no amount of re-optimisation
# removes; failing on them burns the whole retry budget for nothing.
IMAGINARY_FREQ_THRESHOLD = -50.0
# A legacy ESD S1 state submitted without strict convergence: its Hessian is
# numerical and floppy aryl/tBu/CF3 rotors land at -50 to -65 cm^-1.
IMAGINARY_FREQ_THRESHOLD_S1 = -100.0
# The lowest imag_freq_tolerance a submission may set (cm^-1).
IMAG_FREQ_TOLERANCE_MIN = -300.0


# Written into output.out by submit.cmd when its watchdog kills a hung ORCA.
STALL_MARKER = "AUTODFT STALLED:"
# Written into output.out and the SLURM .err by submit.cmd when copying results back failed.
COPY_BACK_MARKER = "AUTODFT COPY-BACK FAILED:"
# fail_reason check of such a job: ORCA's result never reached the job folder.
COPY_BACK = "Copy-back"
# A rank killed by SIGSEGV/SIGBUS, as mpirun/ORCA report it on stderr.
CRASH_RE = re.compile(r"Segmentation fault|Bus error")
# An NMR job whose MP2 response lacked memory per rank; its log names the shortfall.
MP2_RESPONSE_MEMORY = "MP2 Response Memory"
# fail_reason of a job whose grid-integrated electron count is off by more than its
# state's opt-in electron_count_tolerance.
ELECTRON_COUNT = "Electron Count"
_MP2_SHORT_RE = re.compile(r"not enough memory to treat a single MO \(need ([\d.]+) MB more\)")
# The grid-integrated electron count each SCF prints.
_N_TOTAL_RE = re.compile(r"N\(Total\)\s*:\s*(\d+\.\d+)")
# A densities singlepoint's requested cubes are missing or empty.
DENSITY_CUBES = "Density Cubes"
# A singlepoint whose input runs NBO printed no NPA summary (or no Wiberg indices it asked for).
NBO_RESULTS = "NBO Results"
# The response block a Reactivity singlepoint must print, by the name its failure reports.
REACTIVITY_POLARIZABILITY = ("Reactivity: Polarizability missing", "Isotropic polarizability")
_PLOTS_RE = re.compile(r"^\s*%plots\b(.*?)^\s*end\b", re.IGNORECASE | re.MULTILINE | re.DOTALL)
_CUBE_FILE_RE = re.compile(r'\(\s*"([^"]+\.cube)"\s*\)', re.IGNORECASE)
_NBO_KEYWORD_RE = re.compile(r"^\s*![^#\n]*\bNBO\b", re.IGNORECASE | re.MULTILINE)
_BNDIDX_RE = re.compile(r'NBOKEYLIST\s*=\s*"[^"]*\bBNDIDX\b', re.IGNORECASE)
# orca_plot's own failure (e.g. a spin density of a closed shell): the job itself is fine.
_PLOT_ERROR = "orca finished by error termination in plot"
# GOAT conformers kept: those above this share (%) of the ensemble, at most this many.
MIN_CONFORMER_PERCENT = 0.1
MAX_CONFORMERS = 20


def failed_checks(fail_reason: Optional[str]) -> frozenset[str]:
    """The check names a job's ``fail_reason`` lists; a free-text reason is one entry of its own."""
    if not fail_reason:
        return frozenset()
    if fail_reason.startswith("["):
        try:
            names = ast.literal_eval(fail_reason)
        except (ValueError, SyntaxError):
            names = None
        if isinstance(names, list) and all(isinstance(n, str) for n in names):
            return frozenset(names)
    return frozenset({fail_reason})


def format_checks(names: list[str]) -> str:
    """The ``fail_reason`` of a job that failed *names*, as every stored row has it."""
    return str(list(names))


def _input_text(job_path: Path) -> Optional[str]:
    """*job_path*'s ``input.inp``, or None when it cannot be read."""
    try:
        return (Path(job_path) / "input.inp").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _esd_main_jobs(job_path: Path) -> Optional[int]:
    """ORCA jobs in *job_path*'s input before its FC diagnostics (all of them without any)."""
    from autodft.qm.orca.esd_inputs import DIAGNOSTICS_MARKER

    text = _input_text(job_path)
    if text is None:
        return None
    main, marker, _ = text.partition(DIAGNOSTICS_MARKER)
    if marker and not main.strip():
        # An HT rate's FC tail with diagnostics only: every job must print its rate.
        return text.count("$new_job") + 1
    # The $new_job right before the marker closes the last main job.
    return main.count("$new_job") + (0 if marker else 1)


def _before_diagnostics(content: str, main_jobs: Optional[int]) -> Optional[str]:
    """*content* up to where the first diagnostic job starts; None if none started."""
    if main_jobs is None:
        return None
    start = re.search(rf"^.*JOB NUMBER\s+{main_jobs + 1}\b", content, re.MULTILINE)
    return content[:start.start()] if start else None


def _after_last(lines: list[str], title: str) -> list[str]:
    """The lines after the last one containing *title*; empty when none does."""
    starts = [i for i, line in enumerate(lines) if title in line]
    return lines[starts[-1] + 1:] if starts else []


def mp2_response_memory_short(job_path: Path) -> Optional[float]:
    """MB per rank an MP2 response in *job_path* said it lacked, or None."""
    found = [float(m) for log in Path(job_path).glob("*.mp2resp_*")
             for m in _MP2_SHORT_RE.findall(log.read_text(encoding="utf-8", errors="replace"))]
    return max(found) if found else None


@dataclass
class _Output:
    """What the per-type checks read: the judged text and the checks every job gets."""

    job_path: Path
    content: str
    task_type: str
    main_jobs: Optional[int]
    checks: dict[str, bool]


def _ensemble_checks(out: _Output) -> dict[str, bool]:
    # A conformer search without an ensemble leaves the state with nothing to optimise.
    return {"Conformer Ensemble": bool(OrcaParser._parse_ensemble_table(out.content))}


def _absorption_checks(out: _Output) -> dict[str, bool]:
    # A TDDFT that died after the SCF still terminates normally.
    from autodft.qm.orca.spectra_parser import parse_absorption

    return {"Absorption Spectrum": bool(parse_absorption(out.content))}


def _cube_checks(out: _Output) -> dict[str, bool]:
    # An input without %plots asks for no cubes.
    return {DENSITY_CUBES: not OrcaParser.missing_cubes(out.job_path)}


def _reactivity_checks(out: _Output) -> dict[str, bool]:
    # The response runs after the SCF; it can die and ORCA still ends normally.
    name, marker = REACTIVITY_POLARIZABILITY
    return {name: marker in out.content}


def _shielding_checks(out: _Output) -> dict[str, bool]:
    from autodft.qm.orca.spectra_parser import parse_shieldings

    return {"Shieldings": bool(parse_shieldings(out.content))}


def _soc_checks(out: _Output) -> dict[str, bool]:
    from autodft.qm.orca import esd_parser

    # An unstable reference shows up as negative roots.
    roots = [*esd_parser.excitation_energies(out.content, "SINGLETS").values(),
             *esd_parser.excitation_energies(out.content, "TRIPLETS").values()]
    return {"Excited States": bool(roots) and min(roots) > 0,
            "SOC Matrix": bool(esd_parser.socme(out.content))}


def _libxc_checks(out: _Output) -> dict[str, bool]:
    from autodft.qm.orca import esd_parser

    # A native B88 functional fails the same way on every retry.
    return {"LibXC Needed": not esd_parser.needs_libxc(out.content)}


def _rate_checks(out: _Output) -> dict[str, bool]:
    from autodft.qm.orca import esd_parser

    found = esd_parser.rates(out.content)
    # One rate per main ORCA job; a missing sublevel would skew the sum or mean.
    return {"ESD Rate": bool(found) and all(math.isfinite(r.rate) for r in found) and (
        out.main_jobs is None or len(found) == out.main_jobs)}


def _excited_opt_checks(out: _Output) -> dict[str, bool]:
    from autodft.qm.orca import esd_parser

    # Below 0.1 eV the followed root has collapsed onto S0.
    gap = esd_parser.followed_root_energy(out.content)
    return {
        "Excited Root": gap is not None and gap >= 0.1 * esd_parser.EV_TO_EH,
        # A converged S1 with a small gap is a bound state, not a dissociation.
        "S1 Stays Bound": out.checks["Optimization Convergence"] or not esd_parser.s1_dissociates(out.content),
    }


def _nbo_checks(out: _Output) -> dict[str, bool]:
    """NBO judged by what it printed: NBO7 says it completed even when it bailed out early."""
    from autodft.qm.orca.spectra_parser import parse_natural_charges, parse_wiberg

    text = _input_text(out.job_path) or ""
    if not _NBO_KEYWORD_RE.search(text):
        return {}
    ok = bool(parse_natural_charges(out.content)) and (
        not _BNDIDX_RE.search(text) or parse_wiberg(out.content) is not None)
    return {NBO_RESULTS: ok}


_Check = Callable[[_Output], dict[str, bool]]
# Checks on top of the common ones, by check type (see state_machine._check_type).
_TYPE_CHECKS: dict[str, tuple[_Check, ...]] = {
    "confsearch": (_ensemble_checks,),
    "singlepoint_uvvis": (_absorption_checks,),
    "singlepoint_densities": (_cube_checks,),
    "singlepoint_reactivity": (_cube_checks, _reactivity_checks),
    "singlepoint_nmr": (_shielding_checks,),
    "singlepoint_soc": (_soc_checks,),
    "optimization_excited": (_libxc_checks, _excited_opt_checks),
}
_RATE_CHECKS: tuple[_Check, ...] = (_libxc_checks, _rate_checks)


def _type_checks(task_type: str) -> tuple[_Check, ...]:
    """The checks a job of check type *task_type* gets beyond the common ones."""
    if task_type.startswith("esd_"):
        return _RATE_CHECKS
    extra = _TYPE_CHECKS.get(task_type, ())
    # Any singlepoint may run NBO: the NBO category, Reactivity or the header itself.
    return (*extra, _nbo_checks) if task_type.startswith("singlepoint") else extra


class OrcaParser(QMEngine):
    """Concrete :class:`QMEngine` implementation for ORCA.

    The parser is stateless between calls -- every public method accepts a
    *job_path* so the same instance can be reused across many jobs.

    An optional :class:`autodft.config.OrcaConfig` can be injected at
    construction time to control which ORCA binary the generated submit
    script invokes, what extra args to pass, and whether to stage I/O
    through a per-job ``/tmp`` directory.
    """

    def __init__(self, orca: "OrcaConfig | None" = None) -> None:
        from autodft.config import OrcaConfig
        self.orca = orca if orca is not None else OrcaConfig()

    # ------------------------------------------------------------------
    # QMEngine interface
    # ------------------------------------------------------------------

    def check_output(
        self, job_path: Path, task_type: str, imag_freq_tolerance: Optional[float] = None,
    ) -> QMResult:
        """Run all checks on an ORCA output and return a :class:`QMResult`.

        Args:
            job_path: Directory containing ``output.out``.
            task_type: A task type, or a check type from ``state_machine._check_type``
                       (``optimization_excited``, ``singlepoint_densities``,
                       ``singlepoint_reactivity``); ``esd_*`` rate types get the rate checks.
            imag_freq_tolerance: Fail on any mode below it (cm^-1); None: -50.
        """
        job_path = Path(job_path)
        content = self._load_output(job_path)
        if STALL_MARKER in content:
            # Killed by the submit script's watchdog: a hang, not a result.
            return QMResult(success=False, checks={"Stalled": False})
        if self._copy_back_failed(job_path, content):
            # ORCA's files stayed in node scratch; output.out is at best a partial sync.
            return QMResult(success=False, checks={COPY_BACK: False})
        lowered = content.lower()
        if _PLOT_ERROR in lowered:
            logger.warning("orca_plot failed in %s; cube files missing or empty", job_path)

        main_jobs = _esd_main_jobs(job_path) if task_type.startswith("esd_") else None
        main_content = _before_diagnostics(content, main_jobs)
        if main_content is not None:
            # FC diagnostics never cost the rate: whatever they do, judge the main jobs only.
            content, lowered = main_content, main_content.lower()
        checks: dict[str, bool] = {
            "Termination": main_content is not None or self._check_normal_termination(content),
            "Optimization Convergence": self._check_for_optimization_convergence(content, task_type),
            "SCF Convergence": self._check_scf_convergence(lowered),
            "Imaginary Frequencies": self._check_for_imaginary_frequencies(
                content,
                IMAGINARY_FREQ_THRESHOLD if imag_freq_tolerance is None else imag_freq_tolerance,
            ),
            # ORCA prints its normal-termination banner even after a module gave up.
            "No Error Banner": self._check_no_error_banner(lowered),
        }
        out = _Output(job_path, content, task_type, main_jobs, checks)
        for check in _type_checks(task_type):
            checks.update(check(out))

        success = all(checks.values())
        if not success and task_type == "singlepoint_nmr" and mp2_response_memory_short(job_path) is not None:
            # More memory per rank fixes it, not more ranks: see IncreaseMP2ResponseMemory.
            return QMResult(success=False, checks={MP2_RESPONSE_MEMORY: False})
        if not success and not checks["Termination"] and self._crashed(job_path):
            # A segfault without normal termination says nothing about the input: resubmit unchanged.
            return QMResult(success=False, checks={"Crashed": False})

        energy = self.extract_electronic_energy(content)
        # Only optimisations have this block.
        free_energy_correction = (
            self.extract_free_energy_correction(content) if "G-E(el)" in content else None
        )

        conformers: Optional[list[str]] = None
        conformer_energies: Optional[list[float]] = None
        conformer_degeneracies: Optional[list[int]] = None
        if task_type == "confsearch":
            conformers = self.extract_conformer_ensemble(job_path, content)
            conformer_energies = self.extract_conformer_ensemble_energies(content)
            conformer_degeneracies = self.extract_conformer_ensemble_degeneracies(content)

        return QMResult(
            success=success,
            checks=checks,
            energy=energy,
            free_energy_correction=free_energy_correction,
            conformers=conformers,
            conformer_energies=conformer_energies,
            conformer_degeneracies=conformer_degeneracies,
            electron_count=self.extract_electron_count(content),
        )

    def render_input(self, header: str, charge: int, multiplicity: int, trailer: str = "") -> str:
        """Delegated to :func:`input_generator.render_orca_input`."""
        from autodft.qm.orca.input_generator import render_orca_input

        return render_orca_input(header, charge, multiplicity, trailer)

    def render_submit_script(
        self,
        job_path: Path,
        job_name: str,
        nprocs: int,
        mem_per_core: int,
        time_limit: str,
        partition: str,
        nice: int = 0,
        keep_hessian: bool = False,
        keep_cubes: bool = False,
        runs_nbo: bool = False,
        keep_mp2resp: bool = False,
        keep_esd_files: bool = False,
        extra_inputs: Optional[list[str]] = None,
        keep_wavefunction: bool = False,
    ) -> str:
        """Delegated to :func:`input_generator.render_submit_script`.

        Threads through the :class:`OrcaConfig` injected at construction
        time so the resulting script uses the correct ORCA binary and
        optional MPI / NBO / tmp-dir settings.
        """
        from autodft.qm.orca.input_generator import render_submit_script

        return render_submit_script(
            job_path=job_path,
            job_name=job_name,
            nprocs=nprocs,
            mem_per_core=mem_per_core,
            time_limit=time_limit,
            partition=partition,
            nice=nice,
            orca_path=self.orca.path,
            orca_extra_args=self.orca.extra_args,
            nbo_exe=self.orca.nbo_exe,
            mpi_env=self.orca.mpi_env,
            tmp_dir=self.orca.tmp_dir,
            keep_wavefunction=keep_wavefunction or self.orca.keep_wavefunction,
            keep_densities=self.orca.keep_densities,
            keep_hessian=keep_hessian,
            keep_cubes=keep_cubes,
            runs_nbo=runs_nbo,
            keep_mp2resp=keep_mp2resp,
            keep_esd_files=keep_esd_files,
            extra_inputs=extra_inputs,
            stall_minutes=self.orca.stall_minutes,
            sync_minutes=self.orca.sync_output_minutes,
        )

    @staticmethod
    def missing_cubes(job_path: Path) -> list[str]:
        """The cube files input.inp's ``%plots`` block asks for that are missing or empty."""
        text = _input_text(job_path) or ""
        names = [name for block in _PLOTS_RE.findall(text) for name in _CUBE_FILE_RE.findall(block)]
        missing = []
        for name in names:
            path = Path(job_path) / name
            if not path.is_file() or path.stat().st_size == 0:
                missing.append(name)
        return missing

    # ------------------------------------------------------------------
    # File loading
    # ------------------------------------------------------------------

    @staticmethod
    def _slurm_errors(job_path: Path) -> list[str]:
        """The text of the job's SLURM ``.err`` files."""
        return [err.read_text(encoding="utf-8", errors="replace") for err in job_path.glob("slurm-*.err")]

    @classmethod
    def _crashed(cls, job_path: Path) -> bool:
        """Whether a process of this job died of SIGSEGV/SIGBUS."""
        return any(CRASH_RE.search(err) for err in cls._slurm_errors(job_path))

    @classmethod
    def _copy_back_failed(cls, job_path: Path, content: str) -> bool:
        """Whether submit.cmd reported that copying the results out of scratch failed."""
        return COPY_BACK_MARKER in content or any(COPY_BACK_MARKER in err for err in cls._slurm_errors(job_path))

    @staticmethod
    def _load_output(job_path: Path) -> str:
        """``output.out`` of *job_path*; empty when there is none, which fails Termination."""
        output_file = job_path / "output.out"
        if not output_file.exists():
            logger.debug("Output file does not exist: %s", output_file)
            return ""
        return output_file.read_text(encoding="utf-8", errors="replace")

    # ------------------------------------------------------------------
    # Extraction helpers
    # ------------------------------------------------------------------

    @staticmethod
    def extract_electronic_energy(content: str) -> Optional[float]:
        """Extract the last ``FINAL SINGLE POINT ENERGY`` value.

        Regex: ``FINAL SINGLE POINT ENERGY\\s+(-?\\d+\\.\\d+)``

        Returns:
            Energy in Hartree, or ``None`` if not found.
        """
        energy_pattern = r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)"
        matches = list(re.finditer(energy_pattern, content))
        if matches:
            energy = float(matches[-1].group(1))
            logger.debug("Extracted electronic energy: %f Hartree", energy)
            return energy
        logger.debug("Electronic energy not found in the output file.")
        return None

    @staticmethod
    def extract_free_energy_correction(content: str) -> Optional[float]:
        """Extract the free-energy correction ``G - E(el)``.

        Regex: ``G-E\\(el\\)\\s*\\.{3,}\\s*([-+]?\\d+\\.\\d+)\\s*Eh``

        Returns:
            Correction in Hartree, or ``None`` if not found.
        """
        energy_pattern = r"G-E\(el\)\s*\.{3,}\s*([-+]?\d+\.\d+)\s*Eh"
        matches = list(re.finditer(energy_pattern, content))
        if matches:
            correction = float(matches[-1].group(1))
            logger.debug(
                "Extracted free energy correction (G-E(el)): %f Hartree", correction
            )
            return correction
        logger.debug("Free energy correction (G-E(el)) not found in the output file.")
        return None

    # ------------------------------------------------------------------
    # Frequency / mode extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_frequencies(content: str) -> list[float]:
        """Parse the last VIBRATIONAL FREQUENCIES block, like ``parse_ir``.

        Returns:
            List of frequencies in cm^-1 (may be empty).
        """
        frequencies: list[float] = []
        for line in _after_last(content.splitlines(), "VIBRATIONAL FREQUENCIES"):
            # Skip decorative separator lines
            if re.match(r"-+", line):
                continue
            # Match frequency lines like "  6:     123.45"
            match = re.match(r"\s*\d+:\s*([-]?\d+\.\d+)", line)
            if match:
                frequencies.append(float(match.group(1)))
            # Stop at the next section
            elif "NORMAL MODES" in line:
                break
        return frequencies

    @classmethod
    def extract_imaginary_frequencies(cls, content: str) -> list[float]:
        """Return only the negative (imaginary) vibrational frequencies.

        Args:
            content: Full text of ``output.out``.

        Returns:
            List of imaginary frequencies in cm^-1 (empty if none).
        """
        frequencies = cls._extract_frequencies(content)
        if not frequencies:
            logger.debug("No vibrational frequencies found in the output file.")
            return []

        imag = [f for f in frequencies if f < 0]
        if not imag:
            logger.info("No imaginary frequencies found.")
        else:
            logger.debug("Extracted %d imaginary frequency(ies)", len(imag))
        return imag

    @classmethod
    def extract_imaginary_modes(
        cls, content: str
    ) -> list[np.ndarray]:
        """Extract Cartesian displacement vectors for imaginary modes.

        Args:
            content: Full text of ``output.out``.

        Returns:
            List of numpy arrays with shape ``(n_atoms, 3)``, one per
            imaginary mode (ordered by frequency, most negative first).
        """
        frequencies = cls._extract_frequencies(content)
        imaginary_indices = [i for i, freq in enumerate(frequencies) if freq < 0]
        if not imaginary_indices:
            return []
        return cls._extract_modes(content, imaginary_indices)

    @staticmethod
    def _extract_modes(
        content: str, mode_indices: list[int]
    ) -> list[np.ndarray]:
        """Parse the last NORMAL MODES section for specified mode indices.

        Args:
            content: Full text of ``output.out``.
            mode_indices: 0-based indices of the modes to extract.

        Returns:
            List of numpy arrays with shape ``(n_atoms, 3)``.
        """
        mode_vectors: dict[int, list[float]] = {}
        current_modes: list[int] = []

        # The last frequency block's modes; none when it was cut short.
        for line in _after_last(_after_last(content.splitlines(), "VIBRATIONAL FREQUENCIES"), "NORMAL MODES"):
            parts = line.strip().split()

            # Header line with mode column indices (e.g. "6 7 8 9 10 11")
            if len(parts) >= 3 and all(p.isdigit() for p in parts):
                current_modes = [int(p) for p in parts]
                for idx in current_modes:
                    if idx not in mode_vectors:
                        mode_vectors[idx] = []
                continue

            # Displacement data line (starts with integer row index)
            if parts and parts[0].isdigit():
                try:
                    floats = list(map(float, parts[1:]))
                    for i, val in enumerate(floats):
                        if i < len(current_modes):
                            mode_vectors[current_modes[i]].append(val)
                except ValueError:
                    continue
            else:
                continue

        if not mode_vectors:
            return []

        # Determine atom count from the first mode vector
        sample = next(iter(mode_vectors.values()))
        if len(sample) % 3 != 0:
            raise ValueError("Mode vector length is not a multiple of 3.")
        n_atoms = len(sample) // 3

        result: list[np.ndarray] = []
        for idx in mode_indices:
            if idx not in mode_vectors:
                continue
            vec = np.array(mode_vectors[idx]).reshape((n_atoms, 3))
            result.append(vec)
        return result

    # ------------------------------------------------------------------
    # Conformer ensemble extraction (GOAT jobs)
    # ------------------------------------------------------------------

    @classmethod
    def extract_conformer_ensemble(
        cls,
        job_path: Path,
        content: str,
        max_conformers: int = MAX_CONFORMERS,
    ) -> Optional[list[str]]:
        """Extract conformers from a GOAT-type calculation.

        Parses the ``# Final ensemble info #`` table in the output and
        reads the corresponding structures from
        ``input.finalensemble.xyz``.

        Args:
            job_path: Directory containing the output files.
            content: Full text of ``output.out``.
            max_conformers: Upper limit on returned conformers.

        Returns:
            List of XYZ-format strings, or ``None`` if no ensemble data
            was found.
        """
        contributions = cls._parse_ensemble_table(content)
        if not contributions:
            logger.warning("No conformers found in the output file.")
            return None

        used = [c[0] for c in cls._kept(contributions, max_conformers)]

        ensemble_file = job_path / "input.finalensemble.xyz"
        conformers: list[str] = []
        for conf_index in used:
            conformers.append(
                cls._get_conformer_from_ensemble(ensemble_file, conf_index)
            )
        return conformers

    @classmethod
    def extract_conformer_ensemble_energies(
        cls,
        content: str,
        max_conformers: int = MAX_CONFORMERS,
    ) -> Optional[list[float]]:
        """Per-conformer energies matching :meth:`extract_conformer_ensemble`.

        Same table, same sort and same >0.1 % contribution filter, so the
        returned list is index-aligned with the conformer XYZ blocks.
        """
        contributions = cls._parse_ensemble_table(content)
        if not contributions:
            return None
        return [c[2] for c in cls._kept(contributions, max_conformers)]

    @classmethod
    def extract_conformer_ensemble_degeneracies(
        cls,
        content: str,
        max_conformers: int = MAX_CONFORMERS,
    ) -> Optional[list[Optional[int]]]:
        """GOAT's per-conformer degeneracy (``Degen.``), index-aligned like the energies."""
        contributions = cls._parse_ensemble_table(content)
        if not contributions:
            return None
        return [c[3] for c in cls._kept(contributions, max_conformers)]

    @staticmethod
    def _kept(contributions: list[list], max_conformers: int) -> list[list]:
        """The energy-sorted table rows above :data:`MIN_CONFORMER_PERCENT`, at most *max_conformers*."""
        return [c for c in contributions if c[1] > MIN_CONFORMER_PERCENT][:max_conformers]

    @staticmethod
    def _parse_ensemble_table(content: str) -> list[list]:
        """Parse the ``# Final ensemble info #`` table into [index, %total, energy, degeneracy].

        Sorted by energy ascending. Shared by the geometry and energy
        extractors so the two can never drift out of alignment.
        """
        contributions: list[list] = []
        lines = iter(content.splitlines())
        for line in lines:
            if "# Final ensemble info #" in line:
                break
        for line in lines:
            parts = line.split()
            if len(parts) == 5 and parts[0].isdigit():
                contributions.append([int(parts[0]), float(parts[3]), float(parts[1]), _degeneracy(parts[2])])
            elif contributions:
                break  # the first line after the rows ends the table

        contributions.sort(key=lambda x: x[2])
        return contributions

    @staticmethod
    def _get_conformer_from_ensemble(
        ensemble_file: Path, conf_index: int
    ) -> str:
        """Read a single conformer from an XYZ ensemble file.

        Args:
            ensemble_file: Path to ``input.finalensemble.xyz``.
            conf_index: 0-based conformer index.

        Returns:
            The conformer block as an XYZ-format string.
        """
        lines = ensemble_file.read_text(encoding="utf-8").splitlines(keepends=True)
        n_atoms = int(lines[0])
        start = conf_index * (n_atoms + 2)
        end = (conf_index + 1) * (n_atoms + 2)
        return "".join(lines[start:end])

    # ------------------------------------------------------------------
    # Internal checks
    # ------------------------------------------------------------------

    @staticmethod
    def _check_normal_termination(content: str) -> bool:
        """Return ``True`` if ORCA terminated normally.

        Regex: ``\\*\\*\\*\\*ORCA TERMINATED NORMALLY\\*\\*\\*\\*``
        """
        pattern = r"\*\*\*\*ORCA TERMINATED NORMALLY\*\*\*\*"
        return re.search(pattern, content) is not None

    @staticmethod
    def _check_for_optimization_convergence(
        content: str, task_type: str
    ) -> bool:
        """Return ``True`` if the optimisation converged (or is not applicable).

        Only meaningful when *task_type* contains ``"optimization"``.

        Regex: ``OPTIMIZATION RUN DONE``
        """
        if "optimization" not in task_type:
            return True
        pattern = r"OPTIMIZATION RUN DONE"
        if re.search(pattern, content):
            logger.info("Optimization converged successfully.")
            return True
        logger.warning("Optimization did not converge.")
        return False

    @classmethod
    def _check_for_imaginary_frequencies(
        cls, content: str, threshold: float = IMAGINARY_FREQ_THRESHOLD,
    ) -> bool:
        """Return ``True`` unless a mode lies below *threshold* (cm^-1; the state's tolerance)."""
        # A singlepoint has no such block at all; nothing to warn about.
        if "VIBRATIONAL FREQUENCIES" not in content:
            return True
        significant = [
            f for f in cls.extract_imaginary_frequencies(content)
            if f < threshold
        ]
        if significant:
            logger.warning("Significant imaginary frequencies: %s", significant)
        return len(significant) == 0

    @staticmethod
    def _check_scf_convergence(lowered: str) -> bool:
        """Return ``False`` when the lower-cased output reports the SCF failing to converge."""
        for marker in (
            "scf not converged after",
            "scf convergence failed",
            "this wavefunction is not fully converged",
        ):
            if marker in lowered:
                logger.warning("SCF convergence failure detected: %r", marker)
                return False
        return True

    @staticmethod
    def extract_electron_count(content: str) -> Optional[float]:
        """The last SCF's grid-integrated number of electrons; None if not printed."""
        counts = _N_TOTAL_RE.findall(content)
        return float(counts[-1]) if counts else None

    @staticmethod
    def _check_no_error_banner(lowered: str) -> bool:
        """Return ``False`` when the lower-cased output has a fatal error banner (orca_plot's excepted).

        ORCA can print its normal-termination banner after a module aborted
        (e.g. ``GOAT ERROR: No structure was left ...``).
        """
        lowered = lowered.replace(_PLOT_ERROR, "")

        for marker in (
            "goat error",
            "orca finished by error termination",
            "orca terminated abnormally",
        ):
            if marker in lowered:
                logger.warning("ORCA error banner detected: %r", marker)
                return False

        # The internal-coordinate optimiser also aborts and then recovers in Cartesians.
        if "aborting the run" in lowered and "geometry optimization failed" in lowered:
            logger.warning("ORCA aborted the run and the optimisation failed")
            return False
        return True


def _degeneracy(text: str) -> Optional[int]:
    """GOAT's ``Degen.`` entry; None when it is not a positive number."""
    try:
        value = int(float(text))
    except (ValueError, OverflowError):
        return None
    return value if value >= 1 else None
