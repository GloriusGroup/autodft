"""The photophysics workbook: a sheet per category, plus the sticks and ESD jobs."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

from autodft.analysis.esd import NOT_REQUESTED
from autodft.extraction.results import releases_note

HEADER_FONT = Font(bold=True, color="FFFFFF")
HEADER_FILL = PatternFill("solid", fgColor="2F3340")
RATES = ("isc", "risc", "ic", "fluorescence", "isc_t1_s0", "phosphorescence")
# The FC reruns of analysis.esd, in the diagnostics sheet's column order.
DIAGNOSTICS = ("inlinew_100", "inlinew_25", "inlinew_250", "tcutfreq_300")
DERIVED = ("tau_s1_ns", "phi_fluorescence", "phi_isc", "phi_ic",
           "tau_t1_us", "phi_phosphorescence", "phi_isc_t1_s0", "phi_risc")


# Sheets in workbook order: (title, header); rows come from _rows().
SHEETS = (
    ("UV-Vis", ("mol_id", "smiles", "state_id", "count", "pending", "failed", "unavailable",
                "unweighted", "duplicates", "weighting", "peak_nm", "peak_eV", "peak_fosc", "shortest_nm")),
    ("UV-Vis sticks", ("mol_id", "state_id", "conformer", "weight", "root", "energy_eV", "wavelength_nm", "fosc")),
    ("IR", ("mol_id", "smiles", "state_id", "count", "pending", "failed", "unavailable",
            "unweighted", "duplicates", "weighting", "peak_cm_unscaled", "peak_intensity_km_mol")),
    # Harmonic frequencies as ORCA prints them; no scale factor applied.
    ("IR sticks", ("mol_id", "state_id", "conformer", "weight", "frequency_cm_unscaled", "intensity_km_mol")),
    ("NMR", ("mol_id", "smiles", "state_id", "nucleus", "shift_ppm", "shielding_ppm", "count",
             "atoms_1based", "reference", "reference_delta_ppm", "reference_solvent", "reference_status",
             "method_matches", "equivalence", "anisotropy_ppm", "efg_cq_MHz", "efg_eta", "efg_vzz_au",
             "duplicates")),
    ("ESD", ("mol_id", "smiles", "state_id", "status", "temperature_K", "HT", "HT_scope", "HT_method", "dEST_eV",
             "dEST_UKS_eV", "k_ISC", "k_RISC", "k_IC", "k_F", "k_ISC_T1S0", "k_P", "tau_S1_ns",
             "phi_F", "phi_ISC", "phi_IC", "tau_T1_us", "phi_P", "phi_ISC_T1S0", "phi_RISC", "flags")),
    ("ESD jobs", ("mol_id", "state_id", "rate", "part", "triplet", "sublevel", "rate_s", "dele_cm",
                  "socme_cm", "fc_percent", "ht_percent", "k_squared", "e00_cm", "HT", "HT_reason")),
    ("ESD diagnostics", ("mol_id", "state_id", "rate", "triplet", "k_FC_INLINEW100", "k_FC_INLINEW25",
                         "k_FC_INLINEW250", "k_FC_TCUTFREQ300", "width_sensitive", "soft_mode_dominated")),
    ("NBO", ("mol_id", "smiles", "state_id", "state", "atom_1based", "element", "charge", "spin",
             "count", "duplicates", "weighting")),
    ("Broken bonds", ("mol_id", "smiles", "state", "state_id", "conformer", "opt_task_id", "detail")),
)


def build_xlsx(payload: dict) -> bytes:
    """Render ``spectroscopy.full_payload(...)`` as an XLSX workbook."""
    wb = Workbook()
    summary = wb.active
    summary.title = "Summary"
    for row in (
        ("Project", payload.get("project")),
        ("Molecules", len(payload.get("molecules", []))),
        ("Boltzmann temperature (K)", payload.get("temperature_k")),
        ("ORCA releases", releases_note(payload.get("orca_releases") or [])),
        ("Generated (UTC)", datetime.now(timezone.utc).isoformat(timespec="seconds")),
    ):
        summary.append(row)
    summary.column_dimensions["A"].width = 28
    summary.column_dimensions["B"].width = 40

    rows: dict[str, list] = {title: [] for title, _ in SHEETS}
    for m in payload.get("molecules", []):
        for title, found in _rows(m):
            rows[title].extend(found)
    for title, header in SHEETS:
        _sheet(wb, title, header, rows[title])

    buffer = BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


def _rows(m: dict):
    """``(sheet title, rows)`` of one molecule, for every category it has."""
    yield "Broken bonds", [(m["id"], m["smiles"], b["state"], b["state_id"], b["conformer_index"],
                            b["opt_task_id"], b["detail"]) for b in m.get("broken_bonds", [])]
    if m.get("uvvis"):
        yield from _uvvis_rows(m)
    if m.get("ir"):
        yield from _ir_rows(m)
    if m.get("nmr"):
        yield "NMR", _nmr_rows(m)
    if m.get("esd"):
        yield from _esd_rows(m)
    if m.get("nbo"):
        yield "NBO", [(m["id"], m["smiles"], s["state_id"], s["state"], a["index"] + 1, a["element"], a["charge"],
                       a.get("spin"), s["count"], s.get("duplicates"), s["weighting"])
                      for s in m["nbo"]["states"] for a in s.get("atoms", [])]


def _ensemble_cells(m: dict, e: dict) -> tuple:
    return (m["id"], m["smiles"], m["state_id"], e["count"], e["pending"], e["failed"],
            e["unavailable"], e["unweighted"], e.get("duplicates"), e["weighting"])


def _uvvis_rows(m: dict):
    e, peak = m["uvvis"], m["uvvis"].get("peak") or {}
    yield "UV-Vis", [(*_ensemble_cells(m, e), peak.get("wavelength_nm"), peak.get("energy_ev"), peak.get("fosc"),
                      e.get("shortest_nm"))]
    yield "UV-Vis sticks", [(m["id"], m["state_id"], c["conformer_index"], c["weight"], t["root"],
                             t["energy_ev"], t["wavelength_nm"], t["fosc"])
                            for c in e.get("conformers", []) for t in c["transitions"]]


def _ir_rows(m: dict):
    e, peak = m["ir"], m["ir"].get("peak") or {}
    yield "IR", [(*_ensemble_cells(m, e), peak.get("frequency_cm"), peak.get("intensity_km_mol"))]
    yield "IR sticks", [(m["id"], m["state_id"], c["conformer_index"], c["weight"], mode["frequency_cm"],
                         mode["intensity_km_mol"]) for c in e.get("conformers", []) for mode in c["modes"]]


def _nmr_rows(m: dict) -> list:
    e = m["nmr"]
    rows = []
    for element, signals in (e.get("nuclei") or {}).items():
        ref = e.get("reference", {}).get(element, {})
        for s in signals:
            rows.append((m["id"], m["smiles"], m["state_id"], element, s["shift_ppm"], s["shielding_ppm"],
                         s["count"], ", ".join(str(a + 1) for a in s["atoms"]), ref.get("compound"),
                         ref.get("delta_ref_ppm"), ref.get("delta_ref_solvent"),
                         ref.get("status"), ref.get("method_matches"), e.get("equivalence"),
                         s.get("anisotropy_ppm"), s.get("efg_cq_mhz"), s.get("efg_eta"), s.get("efg_vzz_au"),
                         e.get("duplicates")))
    return rows


def _esd_rows(m: dict):
    e, d = m["esd"], m["esd"].get("derived") or {}
    rates = e.get("rates", {})
    yield "ESD", [(m["id"], m["smiles"], m["state_id"], e["status"], e.get("temperature_k"),
                   e.get("herzberg_teller"), e.get("ht_scope"), e.get("ht_method"),
                   e.get("delta_est_ev"), e.get("delta_est_uks_ev"),
                   *(_rate_cell(rates.get(r, {})) for r in RATES),
                   *(d.get(k) for k in DERIVED), " | ".join(e.get("flags", [])))]
    jobs, checks = [], []
    for r in RATES:
        entry = rates.get(r, {})
        for j in entry.get("jobs", []):
            jobs.append((m["id"], m["state_id"], r, j.get("part"), j.get("triplet"), j.get("sublevel"),
                         j.get("rate_s"), j.get("dele_cm"), j.get("socme_cm"), j.get("fc_percent"),
                         j.get("ht_percent"), j.get("k_squared"), j.get("e00_cm"), j.get("ht", entry.get("ht")),
                         j.get("ht_reason", entry.get("ht_reason"))))
        for c in entry.get("diagnostics", []):
            checks.append((m["id"], m["state_id"], r, c["triplet"], *(c.get(f"k_{v}") for v in DIAGNOSTICS),
                           c["width_sensitive"], c["soft_mode_dominated"]))
    yield "ESD jobs", jobs
    yield "ESD diagnostics", checks


def _rate_cell(entry: dict):
    """A rate's value, or ``not requested`` for a channel left out (IC)."""
    return entry["status"] if entry.get("status") == NOT_REQUESTED else entry.get("rate_s")


def _sheet(wb: Workbook, title: str, header: tuple, rows: list) -> None:
    """A sheet with a styled header row; none when there is nothing to show."""
    if not rows:
        return
    ws = wb.create_sheet(title)
    ws.append(header)
    for cell in ws[1]:
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
    for row in rows:
        ws.append(list(row))
