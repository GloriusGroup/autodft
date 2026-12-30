"""The Methods page: what a project's states ran with, grouped by headers and settings."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Optional

from sqlalchemy import func
from sqlmodel import Session, col, select

from autodft import categories
from autodft.analysis.solvation import MODEL_TOKEN_RE
from autodft.config import Settings
from autodft.engine import conformer_selection
from autodft.engine.state_machine import (
    esd_role, get_job_charge_multiplicity, parse_resources_from_header, render_job_input,
)
from autodft.extraction import results
from autodft.models import ComputationHeader, ComputationJob, ComputationTask, Molecule, MoleculeState, TaskType
from autodft.models.molecule import species
from autodft.models.state import state_metadata
from autodft.models.ts_reaction import TsReaction
from autodft.qm.orca import versions
from autodft.qm.orca.advanced import (
    COMPOSITE_KEYS, RESOURCE_KEYS, STAGE_KEYS, STAGES, composite_method, with_geom_floor,
)
from autodft.qm.orca.blocks import is_tight_optimization, keyword_lines, with_tight_opt
from autodft.qm.orca.parser import IMAGINARY_FREQ_THRESHOLD
from autodft.qm.orca.retry import NebLadder, OptTsLadder, TightenTsOpt, build_strategies

# Documented ORCA defaults; the others say "ORCA default" without a value.
_ORCA_DEFAULTS = {"grid": "DEFGRID2", "geom_convergence": "Normal"}
_LEVEL = r"(Sloppy|Loose|Normal|Medium|Strong|Tight|VeryTight|Extreme)"
_RI = {name.lower(): name for name in ("RIJCOSX", "RIJONX", "RI-J", "RIJK", "NoRI", "RI")}
_PIPELINE_STAGES = ("confsearch", "optimization", "singlepoint", "excited_optimization", "esd", "esd_tddft",
                    "nmr_dh")
_TYPE_ORDER = {t: i for i, t in enumerate(TaskType)}


def _row(value, source: str) -> dict:
    return {"value": value, "source": source}


def _default(key: str) -> dict:
    return _row(_ORCA_DEFAULTS.get(key), "ORCA default")


def _block_convergence(text: str, block: str) -> Optional[str]:
    match = re.search(rf"%{block}\b(.*?)\bend\b", text, re.IGNORECASE | re.DOTALL)
    found = match and re.search(rf"\bConvergence\s+{_LEVEL}\b", match.group(1), re.IGNORECASE)
    return found.group(1) if found else None


def describe(header_text: str, stage: str) -> dict:
    """*header_text*'s setting per Advanced key of *stage*, found in the text or the ORCA default."""
    tokens = [t for line in keyword_lines(header_text) for t in line.lstrip()[1:].split()]
    masked = "\n".join(line.partition("#")[0] for line in header_text.splitlines())
    found: dict = {}
    for token in tokens:
        if re.fullmatch(r"DEFGRID\d", token, re.IGNORECASE):
            found["grid"] = token.upper()
        elif match := re.fullmatch(rf"{_LEVEL}SCF", token, re.IGNORECASE):
            found["scf_convergence"] = match.group(1)
        elif match := re.fullmatch(r"(Loose|Normal|Tight|VeryTight)Opt", token, re.IGNORECASE):
            found["geom_convergence"] = match.group(1)
        elif token.lower() in _RI:
            found["ri"] = _RI[token.lower()]
        elif re.fullmatch(r"\S+/JK?|AutoAux", token, re.IGNORECASE):
            found["aux_basis"] = token
        elif match := MODEL_TOKEN_RE.fullmatch(token):
            found["solvation"] = match.group(1).upper()
            if match.group(2):
                found["solvent"] = match.group(2)
    for key, block in (("scf_convergence", "scf"), ("geom_convergence", "geom")):
        level = _block_convergence(masked, block)
        if level:
            found[key] = level
    if found.get("scf_convergence", "").lower() == "medium":  # block Medium is the NormalSCF level
        found["scf_convergence"] = "Normal"
    cpcm = re.search(r"%cpcm\b(.*?)\bend\b", masked, re.IGNORECASE | re.DOTALL)
    if cpcm:
        if re.search(r"\bsmd\s+true\b", cpcm.group(1), re.IGNORECASE):
            found["solvation"] = "SMD"
        solvent = re.search(r"\bSMDsolvent\s+\"([^\"]+)\"", cpcm.group(1), re.IGNORECASE)
        if solvent:
            found["solvent"] = solvent.group(1)
    nprocs, maxcore = parse_resources_from_header(header_text)
    found.update({k: v for k, v in (("nprocs", nprocs), ("maxcore", maxcore)) if v is not None})
    return {key: _row(found[key], "header") if key in found else _default(key) for key in STAGE_KEYS[stage]}


def _from_settings(stage_settings: dict, stage: str) -> dict:
    out = {}
    for key in STAGE_KEYS[stage]:
        value = stage_settings.get(key, "omit")
        if key == "solvent" and stage_settings.get("solvation", "omit") == "omit":
            value = "omit"
        out[key] = _default(key) if value == "omit" else _row(value, "setting")
    return out


def _esd_floor(table: dict, headers: dict, advanced: Optional[dict], tight: list[str], everyone: bool) -> None:
    """The optimisation's geometry convergence as the engine runs ESD states: never below Tight."""
    if not tight or "optimization" not in table:
        return
    if advanced:
        level = with_geom_floor(advanced["optimization"].get("geom_convergence", "omit"), "Tight")
    else:
        level = describe(with_tight_opt(headers["optimization"]), "optimization")["geom_convergence"]["value"]
    if level != table["optimization"]["geom_convergence"]["value"]:
        source = "ESD floor" if everyone else f"ESD floor ({', '.join(tight)})"
        table["optimization"]["geom_convergence"] = _row(level, source)


def _settings_table(headers: dict, advanced: Optional[dict], states: list[MoleculeState], metas: dict) -> dict:
    table = {stage: (_from_settings(advanced[stage], stage) if advanced else describe(headers[stage], stage))
             for stage in STAGES if advanced or headers.get(stage) is not None}
    # A 3c method's own RI and auxiliary basis, not ORCA's generic default.
    for stage, rows in table.items():
        method = composite_method(headers.get(stage)) if stage != "confsearch" else None
        for key in COMPOSITE_KEYS if method else ():
            if rows[key]["source"] == "ORCA default":
                rows[key] = _row(method, "header")
    tight = [s.description for s in states if is_tight_optimization("optimization", metas[s.id])]
    _esd_floor(table, headers, advanced, sorted(set(tight)), len(tight) == len(states))
    return table


def _one_or_all(values: dict[str, set]) -> dict:
    """Per state, its one value, else every value sorted."""
    return {d: next(iter(v)) if len(v) == 1 else sorted(v) for d, v in values.items()}


def _floors(values: dict[str, list]) -> dict:
    """The duplicate floor per state, said to cover new molecules only when not every state carries it."""
    out = {}
    for description, found in values.items():
        set_ = sorted({v for v in found if v is not None})
        if not set_:
            continue
        shown = set_[0] if len(set_) == 1 else set_
        have = sum(v is not None for v in found)
        out[description] = shown if have == len(found) else f"{shown} (new molecules only: {have} of {len(found)})"
    return {conformer_selection.DEDUP_RMSD: out} if out else {}


def _request(metadata: dict) -> dict:
    """Request flags and category options, defaults filled in."""
    return {**{k: v for k, v in metadata.items() if k.startswith("request_")}, **categories.options(metadata)}


def _tolerance(metadata: dict) -> tuple:
    if "imag_freq_tolerance" in metadata:
        return ("tolerance", float(metadata["imag_freq_tolerance"]))
    return ("legacy", bool(metadata.get("strict_convergence", True)))


def _cutoff(state: MoleculeState, metadata: dict) -> dict:
    value = results.imaginary_cutoff(state)
    if "imag_freq_tolerance" in metadata:
        return {"value": value, "rule": "imag_freq_tolerance"}
    rule = f"legacy: {value:g}"
    if value != IMAGINARY_FREQ_THRESHOLD:
        rule += " (ESD S1 with strict_convergence off)"
    return {"value": value, "rule": rule}


def _project_rows(statement, project: str):
    return (statement.join(MoleculeState, MoleculeState.id == ComputationTask.state_id)
            .join(Molecule, Molecule.id == MoleculeState.molecule_id)
            .where(Molecule.project_name == project, species()))


def _group_states(states: list[MoleculeState], metas: dict) -> list[dict]:
    """States grouped by headers, Advanced settings, ORCA version, the molecule's S0 request and the tolerance."""
    def s0_key(state):
        advanced = json.dumps(metas[state.id].get("advanced"), sort_keys=True)
        return (state.molecule_id, results.method_family(state), advanced)

    s0 = {s0_key(s): metas[s.id] for s in states if s.description == "S0"}
    groups: dict[tuple, dict] = {}
    for state in states:
        meta = metas[state.id]
        request = _request(s0.get(s0_key(state), meta))
        key = (results.method_family(state), json.dumps(meta.get("advanced"), sort_keys=True),
               versions.of(meta), json.dumps(request, sort_keys=True), _tolerance(meta))
        group = groups.setdefault(key, {"states": [], "request": request, "advanced": meta.get("advanced"),
                                        "orca_version": versions.of(meta)})
        group["states"].append(state)
    return list(groups.values())


def _render(session: Session, settings: Settings, task: ComputationTask, state: MoleculeState) -> str:
    # An unsaved copy: render_job_input reads it and nothing persists it.
    fresh = ComputationTask(task_type=task.task_type, state_id=task.state_id, header_id=task.header_id,
                            inputs_json=task.inputs_json, task_path=task.task_path)
    try:
        return render_job_input(session, settings, fresh, state)[0]
    except Exception as exc:  # shown in place of the input, never fails the page
        return f"Cannot render: {exc}"


def _inputs(session: Session, settings: Settings, states: list[MoleculeState], newest: dict,
            retried: dict, strategies: dict) -> list[dict]:
    """One input per (task type, job charge and multiplicity, ESD role) present among *states*."""
    picks: dict[tuple, dict] = {}
    for state in states:
        role = esd_role(state)
        for task_type, task_id in newest.get(state.id, {}).items():
            try:
                charge, multiplicity = get_job_charge_multiplicity(task_type, state)
            except ValueError:
                charge, multiplicity = state.charge, state.multiplicity
            pick = picks.setdefault((task_type, multiplicity, charge, role),
                                    {"task_id": task_id, "state": state, "states": set()})
            pick["states"].add(state.description)
            if task_id > pick["task_id"]:
                pick.update(task_id=task_id, state=state)
    ids = {s.id for s in states}
    out = []
    for (task_type, multiplicity, charge, role), pick in sorted(
            picks.items(), key=lambda item: (_TYPE_ORDER[item[0][0]], *item[0][1:3], item[0][3] or "")):
        task = session.get(ComputationTask, pick["task_id"])
        out.append({
            "task_type": task_type.value,
            "multiplicity": multiplicity,
            "charge": charge,
            "states": sorted(pick["states"]),
            "input": _render(session, settings, task, pick["state"]),
            "retried_jobs": sum(n for (state_id, t), n in retried.items() if t == task_type and state_id in ids),
            # Retried jobs per strategy that changed their files; jobs from before the record are not counted.
            "retry_strategies": dict(sorted(sum((n for (state_id, t), n in strategies.items()
                                                 if t == task_type and state_id in ids), Counter()).items())),
        })
    return out


def _live_s0(session: Session, project: str) -> list[MoleculeState]:
    return session.exec(
        select(MoleculeState).join(Molecule, Molecule.id == MoleculeState.molecule_id)
        .where(Molecule.project_name == project, species(), MoleculeState.description == "S0",
               Molecule.archived == False)  # noqa: E712
    ).all()


def _headers_mixed(session: Session, project: str) -> dict[str, list[str]]:
    """Per stage, the header texts of *project*'s live S0 states when there is more than one."""
    out = {}
    states = _live_s0(session, project)
    for stage in STAGES:
        ids = {getattr(st, f"{stage}_header_id") for st in states} - {None}
        texts = sorted({session.get(ComputationHeader, i).header_text for i in ids})
        if len(texts) > 1:
            out[stage] = texts
    return out


def _advanced_mixed(session: Session, project: str) -> list[str]:
    """The stages whose method settings differ between *project*'s live S0 states: stored Advanced settings,
    else what a legacy state's header sets; stages without method settings (confsearch) never."""
    out = []
    states = _live_s0(session, project)
    for stage in STAGES:
        keys = [key for key in STAGE_KEYS[stage] if key not in RESOURCE_KEYS]
        seen = set()
        for state in keys and states:
            advanced = state_metadata(state).get("advanced")
            header_id = getattr(state, f"{stage}_header_id")
            if advanced:
                rows = _from_settings(advanced[stage], stage)
            elif header_id is not None:
                rows = describe(session.get(ComputationHeader, header_id).header_text, stage)
            else:
                continue
            seen.add(json.dumps({key: rows[key]["value"] for key in keys}, sort_keys=True))
        if len(seen) > 1:
            out.append(stage)
    return out


def _pipeline(session: Session, settings: Settings, project: str) -> dict:
    releases = results.project_releases(session, project)
    known = results.known_releases(r for found in releases.values() for r in found)
    stages = {}
    for name in _PIPELINE_STAGES:
        stage = getattr(settings.pipeline, name)
        stages[name] = {"time_limit": stage.time_limit, "default_nprocs": stage.default_nprocs,
                        "default_mem_per_core": stage.default_mem_per_core}
    # The TS ladders are listed only where they can run, so other projects' pages stay as they were.
    has_ts = session.exec(select(TsReaction.id).where(TsReaction.project_name == project)).first() is not None
    retry = {type(strategy).__name__: strategy.describe() for strategy in build_strategies(settings)
             if has_ts or not isinstance(strategy, (NebLadder, OptTsLadder, TightenTsOpt))}
    return {
        "max_attempts": settings.pipeline.max_attempts,
        "retry": retry,
        "stages": stages,
        "slurm": {"partition": settings.slurm.partition, "nice": settings.slurm.nice},
        "orca": {"versions": dict(settings.orca.versions), "default_version": settings.orca.default_version,
                 "mpi_env": settings.orca.mpi_env},
        "orca_versions": releases,
        "orca_mixed": known if len(known) > 1 else [],
        "headers_mixed": _headers_mixed(session, project),
        "advanced_mixed": _advanced_mixed(session, project),
    }


def project_methods(session: Session, settings: Settings, project: str) -> dict:
    """Every group of *project*'s states with what it ran with, and the current pipeline config."""
    states = session.exec(
        select(MoleculeState).join(Molecule, Molecule.id == MoleculeState.molecule_id)
        .where(Molecule.project_name == project, species()).order_by(col(MoleculeState.id))
    ).all()
    metas = {s.id: state_metadata(s) for s in states}
    newest: dict[int, dict] = {}
    for state_id, task_type, task_id in session.exec(_project_rows(
            select(ComputationTask.state_id, ComputationTask.task_type, func.max(ComputationTask.id)), project)
            .group_by(ComputationTask.state_id, ComputationTask.task_type)):
        newest.setdefault(state_id, {})[task_type] = task_id
    retried = {(state_id, task_type): n for state_id, task_type, n in session.exec(_project_rows(
        select(ComputationTask.state_id, ComputationTask.task_type, func.count(ComputationJob.id))
        .join(ComputationJob, ComputationJob.task_id == ComputationTask.id), project)
        .where(ComputationJob.attempt - func.coalesce(ComputationTask.retry_base, 0) > 1)
        .group_by(ComputationTask.state_id, ComputationTask.task_type))}
    strategies: dict[tuple, Counter] = {}
    for state_id, task_type, actions in session.exec(_project_rows(
            select(ComputationTask.state_id, ComputationTask.task_type, ComputationJob.retry_actions)
            .join(ComputationJob, ComputationJob.task_id == ComputationTask.id), project)
            .where(ComputationJob.attempt - func.coalesce(ComputationTask.retry_base, 0) > 1,
                   col(ComputationJob.retry_actions).is_not(None))):
        strategies.setdefault((state_id, task_type), Counter()).update({a["strategy"] for a in json.loads(actions)})
    header_ids = {i for s in states for i in results.method_family(s) if i is not None}
    texts = {h.id: h.header_text for h in session.exec(
        select(ComputationHeader).where(col(ComputationHeader.id).in_(header_ids)))} if header_ids else {}

    groups = []
    for group in _group_states(states, metas):
        members = group["states"]
        headers = {stage: texts.get(i) for stage, i in zip(STAGES, results.method_family(members[0]))}
        first: dict[str, MoleculeState] = {}
        conformers: dict[str, set] = {}
        floors: dict[str, list] = {}
        for state in members:
            first.setdefault(state.description, state)
            value = metas[state.id].get(f"max_conformers_{state.description}")
            if value is not None:
                conformers.setdefault(state.description, set()).add(value)
            # Up to max_conformers: fewer when some are heavy-atom duplicates within this floor (Å).
            floors.setdefault(state.description, []).append(metas[state.id].get(conformer_selection.DEDUP_RMSD))
        groups.append({
            "molecules": len({s.molecule_id for s in members}),
            "states": dict(Counter(s.description for s in members)),
            "headers": headers,
            "advanced": group["advanced"],
            "orca_version": group["orca_version"],
            "settings": _settings_table(headers, group["advanced"], members, metas),
            "imag_cutoff": {d: _cutoff(s, metas[s.id]) for d, s in first.items()},
            "categories": {**group["request"], "max_conformers": _one_or_all(conformers),
                           **_floors(floors)},
            "inputs": _inputs(session, settings, members, newest, retried, strategies),
        })
    return {"groups": groups, "pipeline": _pipeline(session, settings, project)}
