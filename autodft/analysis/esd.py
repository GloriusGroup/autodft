"""ESD results of one molecule: rates, energy gaps, lifetimes, yields and warnings.

Read back from the rate tasks and SOC singlepoints that
autodft.engine.photophysics created. Rates are in s^-1 at the molecule's ESD
temperature.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

from sqlmodel import Session, col, select

from autodft import categories
from autodft.analysis.units import BOLTZMANN_EV, CM_TO_EV, HARTREE_TO_EV
from autodft.engine import photophysics
from autodft.extraction import results
from autodft.models import ComputationJob, ComputationTask, MoleculeState, TaskStatus, TaskType
from autodft.models.state import state_metadata
from autodft.qm.orca import esd_inputs

# ORCA warns above this: the geometries are far apart and harmonic rates unreliable.
K_SQUARED_LIMIT = 7.0
# FC diagnostics: INLINEW 25 vs 250 more than this far apart is width-sensitive...
WIDTH_RATIO = 3.0
# ...and a TCUTFREQ 300 rate this many times below INLINEW 100 is soft-mode dominated.
SOFT_MODE_RATIO = 10.0
# Channels whose FC rates all stay below this (s^-1) are not judged.
NEGLIGIBLE_RATE = 1.0

NAMES = {
    "esd_isc": "isc", "esd_risc": "risc", "esd_ic": "ic", "esd_fluor": "fluorescence",
    "esd_isc_t1s0": "isc_t1_s0", "esd_phosp": "phosphorescence",
}
_OPEN = ("waiting", "created", "pending")
NOT_REQUESTED = "not requested"


@dataclass
class _Rates:
    """What every rate of one molecule is read with."""
    session: Session
    inputs: dict  # photophysics.rate_inputs
    detail: bool
    herzberg_teller: bool


def molecule_esd(session: Session, s0: MoleculeState, detail: bool) -> dict:
    """ESD of the molecule whose S0 state is *s0*; *detail* adds per-job data."""
    s1 = photophysics.partner(session, s0, "S1")
    t1 = photophysics.partner(session, s0, "T1")
    if s1 is None or t1 is None:
        return {"status": "waiting", "reason": "The S1 and T1 states do not exist yet.", "rates": {}, "flags": []}
    metadata = state_metadata(s1)
    settings = categories.esd_settings(metadata)
    out: dict = {
        "status": "waiting",
        "temperature_k": settings["esd_temperature_k"],
        "herzberg_teller": settings[categories.ESD_HT],
        **({"ht_scope": settings["esd_ht_scope"], "ht_method": settings["esd_ht_method"]}
           if settings[categories.ESD_HT] else {}),
        "tn_window_ev": settings["esd_tn_window_ev"],
        "rates": {},
        "flags": [],
    }
    seed = metadata.get("esd_seed")
    if seed is None:
        out["reason"] = "Waiting for every S0 conformer to finish."
        return out
    if "error" in seed:
        out.update(status="failed", reason=seed["error"])
        return out
    out["seed_task_id"] = seed["task"]

    inputs = photophysics.rate_inputs(session, s0, s1, t1)
    data = _state_data(session, inputs)
    _energies(out, session, data, inputs, detail)

    tasks: dict[str, list[ComputationTask]] = {}
    for t in session.exec(
        select(ComputationTask).where(
            col(ComputationTask.state_id).in_([s1.id, t1.id]),
            col(ComputationTask.task_type).in_([TaskType(r) for r in esd_inputs.RATES]),
        ).order_by(col(ComputationTask.id))
    ).all():
        tasks.setdefault(t.task_type.value, []).append(t)
    # Molecules from before the esd_ic option always asked for IC.
    wanted = photophysics.wanted_rates(metadata) if "esd_ic" in metadata else tuple(esd_inputs.RATES)
    ctx = _Rates(session, inputs, detail, out["herzberg_teller"])
    for rate, (initial, final, _) in esd_inputs.RATES.items():
        if rate not in tasks and rate not in wanted:
            out["rates"][NAMES[rate]] = {"status": NOT_REQUESTED}
            continue
        out["rates"][NAMES[rate]], flags = _rate(ctx, rate, tasks.get(rate), (initial, final))
        out["flags"].extend(flags)
    gap = out.get("delta_est_ev")
    kt = BOLTZMANN_EV * out["temperature_k"]
    uphill = gap is not None and gap > esd_inputs.RISC_UPHILL_KT * kt
    if uphill and out["rates"]["risc"]["status"] == "successful":
        out["flags"].append(
            f"risc: S1 lies {gap / kt:.0f} kT above T1; ESD's RISC rate is unreliable this far uphill."
        )
    out["status"] = "running" if any(r["status"] in _OPEN for r in out["rates"].values()) else "done"
    out["derived"] = _derived(out["rates"])
    if out["derived"].get("tau_s1_ns") is not None and out["rates"]["isc"].get("socme_zero"):
        out["flags"].append("τ(S1) and the S1 yields count k_ISC as 0.")
    if out["derived"].get("tau_s1_ns") is not None and out["rates"]["ic"]["status"] == NOT_REQUESTED:
        out["flags"].append("τ(S1) and the S1 yields exclude internal conversion (not requested).")
    if out["derived"].get("tau_t1_us") is not None:
        for rate_key, label in (("isc_t1_s0", "T1→S0 ISC"), ("risc", "RISC")):
            if out["rates"][rate_key].get("socme_zero"):
                out["flags"].append(f"τ(T1) and the T1 yields count k({label}) as 0.")
    if detail:
        out["flags"].extend(_optimisation_warnings(session, inputs))
    # Sublevel jobs of one channel repeat the same warning.
    out["flags"] = list(dict.fromkeys(out["flags"]))
    return out


def _state_data(session: Session, inputs: dict) -> dict[str, esd_inputs.StateData]:
    data = {}
    for name, (_, soc) in inputs.items():
        if soc is None or soc.status != TaskStatus.successful:
            continue
        record = results.for_task(session, soc)
        state = results.state_data(record) if record is not None else None
        if state is not None:
            data[name] = state
    return data


def _energies(out: dict, session: Session, data: dict, inputs: dict, detail: bool) -> None:
    energies = {name: esd_inputs.energy(name, d) for name, d in data.items()}
    if "S1" in energies and "T1" in energies:
        out["delta_est_ev"] = (energies["S1"] - energies["T1"]) * HARTREE_TO_EV
    uks = _uks_t1(session, inputs["T1"][0])
    if uks is not None and "S1" in energies:
        out["delta_est_uks_ev"] = (energies["S1"] - uks) * HARTREE_TO_EV
    if detail:
        out["energies_eh"] = energies
        socme = {}
        if "T1" in data:
            socme["S1_T1_at_T1"] = data["T1"].socme.get((1, 1))
        if "S1" in data:
            socme["S1_T1_at_S1"] = data["S1"].socme.get((1, 1))
        if "S0" in data:
            socme["T1_S0_at_S0"] = data["S0"].socme.get((1, 0))
        out["socme_cm"] = socme


def _uks_t1(session: Session, opt: Optional[ComputationTask]) -> Optional[float]:
    """The T1 state's own (UKS) energy singlepoint at the T1 geometry."""
    if opt is None:
        return None
    sp = session.exec(
        select(ComputationTask).where(
            ComputationTask.depends_on_task_id == opt.id,
            ComputationTask.task_type == TaskType.singlepoint,
            ComputationTask.status == TaskStatus.successful,
        )
    ).first()
    record = results.for_task(session, sp) if sp is not None else None
    return record["energy"] if record else None


def _rate(ctx: _Rates, rate: str, tasks: Optional[list[ComputationTask]],
          states: tuple[str, str]) -> tuple[dict, list[str]]:
    """One rate and its flags from its tasks: one, or one per part (``esd_inputs.parts``) combined in order."""
    name, session = NAMES[rate], ctx.session
    flags: list[str] = []
    if not tasks:
        return _not_started(session, ctx.inputs, states), flags
    # An HT rate's FC tail with diagnostics only never costs the rate, as in one input.
    lost = [t for t in tasks if t.status == TaskStatus.failed and _diagnostics_only(t)]
    for t in lost:
        flags.append(f"{name}: the FC diagnostics (part {tasks.index(t) + 1} of {len(tasks)}) "
                     f"failed; the rate stands without them.")
    tasks = [t for t in tasks if t not in lost]
    unfinished = [t for t in tasks if t.status != TaskStatus.successful]
    if unfinished:
        failed = next((t for t in unfinished if t.status == TaskStatus.failed), None)
        entry = {"status": (failed or unfinished[0]).status.value}
        if failed is not None:
            part = f"part {tasks.index(failed) + 1} of {len(tasks)}: " if len(tasks) > 1 else ""
            entry["reason"] = part + _last_failure(session, failed)
        return entry, flags
    parts = []
    for task in tasks:
        record = results.for_task(session, task)
        found = results.rates(record) if record else []
        if not found:
            return {"status": "unavailable"}, flags
        parts.append((json.loads(task.inputs_json or "{}").get("computed", {}), found))
    return _combine(ctx, rate, parts, flags), flags


def _not_started(session: Session, inputs: dict, states: tuple[str, str]) -> dict:
    """A rate with no task yet: blocked by a failed input or a broken geometry, else waiting."""
    for state in states:
        if photophysics.input_status(inputs[state]) == "failed":
            return {"status": "blocked", "reason": _blocker(session, state, inputs[state])}
    for state in states:
        broken = results.broken_bonds(session, inputs[state][0])
        if broken:
            label = "S0*" if state == "S0" else state
            return {"status": "blocked", "reason": f"{label} geometry {broken} "
                    f"(optimisation task {inputs[state][0].id}); no rates on a broken geometry"}
    return {"status": "waiting"}


def _combine(ctx: _Rates, rate: str, parts: list[tuple[dict, list]], flags: list[str]) -> dict:
    """The rate entry from each part's (computed plan, ORCA rates); flags are appended to *flags*."""
    name = NAMES[rate]
    pairs, checks, incomplete, n_jobs = [], [], [], 0
    for k, (computed, found) in enumerate(parts, 1):
        part_pairs, by_job, missing = _part_pairs(name, computed, found, flags)
        if len(parts) > 1:
            part_pairs = [({**job, "part": k}, r) for job, r in part_pairs]
        pairs += part_pairs
        n_jobs += len(computed.get("jobs") or [])
        checks += _diagnostics(name, computed.get("diagnostics") or [], by_job, flags)
        if missing is not None:
            incomplete.append(missing)
    values, rows, zero_socme = [], [], 0
    for job, found_rate in pairs:
        label = name + (f" T{job['triplet']}" if "triplet" in job else "")
        # Records before the per-channel HT decision carry no "ht".
        fc_job = rate in esd_inputs.FC_RATES and not job.get("ht", ctx.herzberg_teller)
        value = found_rate.rate
        if value < 0:
            flags.append(f"{label}: a negative rate ({value:.2e} s⁻¹) was set to 0.")
            value = 0.0
        if found_rate.k_squared is not None and found_rate.k_squared > K_SQUARED_LIMIT:
            flags.append(
                f"{label}: sum of K*K {found_rate.k_squared:.1f} > {K_SQUARED_LIMIT:g}; the "
                f"geometries are far apart and the harmonic rate is unreliable."
            )
        if fc_job and job.get("socme_cm") == 0:
            zero_socme += 1
            flags.append(
                f"{label}: SOCME below ORCA's print precision (0.00 cm⁻¹), so the FC rate is "
                f"0; the channel is symmetry- or El-Sayed-forbidden and needs Herzberg–Teller."
            )
        values.append(value)
        row = {**job, "rate_s": value, "fc_percent": found_rate.fc_percent,
               "ht_percent": found_rate.ht_percent, "k_squared": found_rate.k_squared,
               "e00_cm": found_rate.e00_cm}
        if not fc_job:
            # HT: ORCA's own per-sublevel SOC, not the channel's total from the builder.
            row.pop("socme_cm", None)
            if found_rate.socme_cm is not None:
                row["socme_cm"] = found_rate.socme_cm
        rows.append(row)
    computed = parts[0][0]
    if incomplete:
        reason = "; ".join(incomplete)
        entry: dict = {"status": "incomplete", "rate_s": None, "reason": reason}
    else:
        combined = sum(values) if computed.get("combine") == "sum" else sum(values) / len(values)
        entry = {"status": "successful", "rate_s": combined}
        if n_jobs and zero_socme == n_jobs:
            entry["socme_zero"] = True
        e00 = [r.e00_cm for _, r in pairs if r.e00_cm is not None]
        if e00:
            entry["e00_ev"] = e00[0] * CM_TO_EV
    if "ht" in computed:
        entry.update(ht=any(c.get("ht") for c, _ in parts), ht_reason=computed["ht_reason"])
    if len(parts) > 1:
        entry["parts"] = len(parts)
    if checks:
        entry["diagnostics"] = checks
    if ctx.detail:
        entry["jobs"] = rows
    return entry


def _diagnostics_only(task: ComputationTask) -> bool:
    """Whether *task* is an HT rate's part that runs FC diagnostics and no rate job."""
    stored = json.loads(task.inputs_json or "{}")
    return "part" in stored and stored.get("plan") == []


def _part_pairs(name, computed, found, flags):
    """One task's (job record, rate) pairs, its rates by ORCA job number, and what is missing."""
    jobs = computed.get("jobs") or []
    diagnostics = computed.get("diagnostics") or []
    total = max([len(jobs), *(d["job"] for d in diagnostics)])
    if all(r.job is not None for r in found):
        by_job = {r.job: r for r in found}
    elif len(found) == total:
        by_job = dict(enumerate(found, 1))
    else:
        by_job = {}
    # The main jobs come first; diagnostics' rates never enter the rate.
    main = [by_job[i] for i in range(1, len(jobs) + 1) if i in by_job]
    if not jobs:
        if diagnostics:
            return [], by_job, None  # an HT rate's FC tail: diagnostics only
        flags.append(f"{name}: {len(found)} rates for 0 jobs; per-job inputs not shown.")
        return [({}, r) for r in found], by_job, None
    if len(main) != len(jobs):
        incomplete = _incomplete(jobs, main if by_job else found)
        flags.append(f"{name}: {incomplete}")
        # Unnumbered and short: which job printed which rate is unknown.
        pairs = [(jobs[i - 1], r) for i, r in sorted(by_job.items()) if i <= len(jobs)] if by_job \
            else [({}, r) for r in found]
        return pairs, by_job, incomplete
    return list(zip(jobs, main)), by_job, None


def _diagnostics(name: str, diagnostics: list[dict], by_job: dict, flags: list) -> list[dict]:
    """Per channel, the FC reruns' rates and the width and soft-mode verdicts (flagged)."""
    channels: dict[int, dict] = {}
    for d in diagnostics:
        found = by_job.get(d["job"])
        channel = channels.setdefault(d["triplet"], {"triplet": d["triplet"]})
        channel[f"k_{d['variant']}"] = max(found.rate, 0.0) if found is not None else None
    out = []
    for n, channel in channels.items():
        narrow, wide = channel.get("k_inlinew_25"), channel.get("k_inlinew_250")
        base, cut = channel.get("k_inlinew_100"), channel.get("k_tcutfreq_300")
        channel["width_sensitive"] = narrow is not None and wide is not None \
            and max(narrow, wide) >= NEGLIGIBLE_RATE and max(narrow, wide) > WIDTH_RATIO * min(narrow, wide)
        channel["soft_mode_dominated"] = base is not None and cut is not None \
            and base >= NEGLIGIBLE_RATE and cut < base / SOFT_MODE_RATIO
        if channel["width_sensitive"]:
            flags.append(
                f"{name} T{n}: width-sensitive — the FC rate is {narrow:.2e} s⁻¹ at INLINEW 25 "
                f"and {wide:.2e} s⁻¹ at 250 cm⁻¹ (more than {WIDTH_RATIO:g}× apart)."
            )
        if channel["soft_mode_dominated"]:
            flags.append(
                f"{name} T{n}: soft-mode dominated — without modes below 300 cm⁻¹ the FC rate "
                f"drops from {base:.2e} to {cut:.2e} s⁻¹ (more than {SOFT_MODE_RATIO:g}×); "
                f"harmonic low-frequency modes carry it."
            )
        out.append(channel)
    return out


def _incomplete(jobs: list[dict], found) -> str:
    """Why a multi-job rate is not combined: which ORCA jobs printed no rate."""
    text = f"{len(found)} rates for {len(jobs)} ORCA jobs"
    numbers = {r.job for r in found}
    if None not in numbers:
        missing = [
            f"job {i}" + "".join(f" {key} {job[key]}" for key in ("triplet", "sublevel") if key in job)
            for i, job in enumerate(jobs, 1) if i not in numbers
        ]
        if missing:
            text += f"; no rate from {', '.join(missing)}"
    return text + "; the rest are not combined into a rate."


def _blocker(session, state: str, pair) -> str:
    opt, soc = pair
    task, what = (opt, "optimisation") if opt.status == TaskStatus.failed or soc is None \
        else (soc, "SOC singlepoint")
    reason = _last_failure(session, task)
    text = f"{'S0*' if state == 'S0' else state} {what} (task {task.id}) failed"
    if reason:
        text += f": {reason}"
    if "LibXC Needed" in reason:
        text += " — use the LibXC version of the functional, e.g. !LibXC(B3LYP)"
    if "S1 Stays Bound" in reason:
        text += " — S1 dissociates (its gap to S0 collapsed): no bound S1 minimum, no S1 rates"
    return text


def _last_failure(session, task: ComputationTask) -> str:
    job = session.exec(
        select(ComputationJob).where(ComputationJob.task_id == task.id)
        .order_by(col(ComputationJob.attempt).desc(), col(ComputationJob.id).desc())
    ).first()
    return (job.fail_reason or "") if job is not None else ""


def _derived(rates: dict) -> dict:
    def k(name):
        entry = rates.get(name, {})
        return entry.get("rate_s") if entry.get("status") == "successful" else None

    out = {}
    # Without an IC job (not requested) the S1 decay is fluorescence and ISC only.
    ic_wanted = rates.get("ic", {}).get("status") != NOT_REQUESTED
    s1 = [k("fluorescence"), k("isc"), *((k("ic"),) if ic_wanted else ())]
    if all(v is not None for v in s1) and sum(s1) > 0:
        total = sum(s1)
        out.update(tau_s1_ns=1e9 / total, phi_fluorescence=s1[0] / total, phi_isc=s1[1] / total)
        if ic_wanted:
            out["phi_ic"] = s1[2] / total
    t1 = [k("phosphorescence"), k("isc_t1_s0"), k("risc")]
    if all(v is not None for v in t1) and sum(t1) > 0:
        total = sum(t1)
        out.update(tau_t1_us=1e6 / total, phi_phosphorescence=t1[0] / total,
                   phi_isc_t1_s0=t1[1] / total, phi_risc=t1[2] / total)
    return out


def _optimisation_warnings(session: Session, inputs: dict) -> list[str]:
    """Soft imaginary modes the optimisation checks let through, and a drifted S1 root."""
    flags = []
    for name, (opt, _) in inputs.items():
        if opt is None or opt.status != TaskStatus.successful:
            continue
        record = results.for_task(session, opt)
        modes = record["imaginary"] if record else []
        if modes:
            label = "S0*" if name == "S0" else name
            flags.append(f"{label} has imaginary modes ({', '.join(f'{m:.0f}' for m in modes)} cm⁻¹); "
                         f"ORCA's ESD treats them as real.")
        if name == "S1" and record:
            root = record["followed_root"]
            if root is not None and root != 1:
                flags.append(
                    f"The S1 optimisation followed root {root} at its final geometry; the S1 "
                    f"rates use the lowest root's energy with this state's Hessian."
                )
    return flags
