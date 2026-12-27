"""The outcome of a QM output check."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class QMResult:
    """Container for the outcome of a QM calculation check.

    Attributes:
        success: Whether every individual check passed.
        checks: Mapping of check name to pass/fail bool, e.g.
                 ``{"Termination": True, "Imaginary Frequencies": False}``.
        energy: Final electronic energy in Hartree (if available).
        free_energy_correction: G - E(el) correction in Hartree (if available).
        conformers: List of XYZ-format strings for conformer ensemble
                    results (GOAT-type jobs).
        conformer_energies: Per-conformer energies in Hartree, index-aligned
                    with ``conformers``. Without these every conformer
                    geometry is stored with the same scalar energy, which
                    makes the "keep the N lowest" ORDER BY an arbitrary tie.
        conformer_degeneracies: GOAT's degeneracy per conformer, index-aligned
                    with ``conformers``.
        electron_count: The last SCF's grid-integrated number of electrons (if printed).
        orca_version: The ORCA release that wrote the output, e.g. ``"7.0.0"`` (if printed).
    """

    success: bool
    checks: dict[str, bool] = field(default_factory=dict)
    energy: Optional[float] = None
    free_energy_correction: Optional[float] = None
    conformers: Optional[list[str]] = None
    conformer_energies: Optional[list[float]] = None
    conformer_degeneracies: Optional[list[Optional[int]]] = None
    electron_count: Optional[float] = None
    orca_version: Optional[str] = None
