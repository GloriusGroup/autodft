"""The MCP endpoint: the seven verbs of :mod:`autodft.service` as tools, served at ``/mcp`` by the dashboard's app.

Needs the ``mcp`` extra. The caller is the API key's user, never a tool argument; a refusal is an error result
whose structured content is ``{"detail", "code", "status", ...}``, any other failure one with code ``internal``;
an unknown argument is refused (``invalid_request``), other invalid arguments are the SDK's plain-text error results.
No file content is ever a tool result: a file is named with its REST download route, and a server-side path is
labelled ``server_path``. The docs pages are resources.
The verbs are synchronous; the SDK runs a sync tool on a worker thread, off the event loop.
"""

from __future__ import annotations

import inspect
import json
import logging
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Callable, Literal, Optional

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.resources import FileResource
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

from autodft import __version__, service
from autodft.analysis import densities
from autodft.api import project_jobs
from autodft.api.identity import Identity
from autodft.api.submission import HEADER_SLOTS
from autodft.models import SlurmStatus, TaskStatus, TaskType
from autodft.models.enums import SLURM_STATUS_GROUPS, TERMINAL_SLURM_STATES, TRANSIENT_SLURM_STATES
from autodft.refusals import Refused, id_overflow
from autodft.schemas import Operation, Submission

logger = logging.getLogger(__name__)

PATH = "/mcp"
# The repo's docs, served as resources; absent in an install without the repo.
DOCS = Path(__file__).resolve().parents[2] / "docs"
DOC_PAGES = {
    "index": "What autodft computes and how its parts fit together",
    "guide/submitting": "Submitting: projects, SMILES rules, states, methods, categories, batches, Extend, priority",
    "guide/transition-states": "Transition states: which species combine, creating reactions, stages and barriers",
    "guide/photophysics": "Photophysics categories: UV/Vis, IR, NMR, ESD, densities, NBO and reactivity",
    "guide/results": "Results and exports: the result views, export formats and Export and Delete",
    "reference/mcp": "This MCP server: tools, discovery, output policy, detail switch and resources",
    "reference/configuration": "Every configuration key with its default",
}
INSTRUCTIONS = "\n".join((
    "autodft runs automated ORCA DFT workflows (conformers, optimisation, singlepoints, spectra, TS) on SLURM.",
    "Projects are owner/project; a bare name is your own. autodft_search and autodft_status give the ids.",
    "Library: autodft_submit(spec, dry_run=True), read rejected; autodft_submit; poll autodft_status(project) until",
    "complete (or complete_with_failures), which lists the molecule ids; then autodft_results(project, view).",
    "TS: each species must be a finished molecule of the project (submit it, wait); autodft_submit spec.reactions",
    "with state ids from autodft_status(molecule_id); poll autodft_status(reaction_id); it holds the barriers.",
    "autodft_cancel previews by default; it and autodft_export(archive=True) need confirm, the exact value named.",
    "Files are never returned inline: autodft_export writes them; autodft_status(operation_id) names the route.",
    "You cannot download files or see the user's API key: give the user the route to fetch with their key.",
    "Large views are concise by default; detail=\"detailed\" returns the full payload.",
    "Answer the user in plain language and chemistry terms; never show them tool calls or their syntax.",
    "Details: the autodft://docs/... resources or https://niklashoelter.github.io/autodft/.",
))

# search's filters as enums: task statuses, SLURM states and groups, and "all" (headers); task types and header kinds.
SearchStatus = Literal[tuple(sorted({s.value for s in TaskStatus} | {s.value for s in SlurmStatus}
                                    | TRANSIENT_SLURM_STATES | TERMINAL_SLURM_STATES | set(SLURM_STATUS_GROUPS)
                                    | {"all"}))]
SearchType = Literal[tuple(sorted({t.value for t in TaskType} | set(HEADER_SLOTS)))]
Detail = Annotated[Literal["concise", "detailed"],
                   Field(description="concise: the values and the ids for follow-up calls; detailed: the full "
                                     "payload")]


class Payload(BaseModel):
    """A payload whose keys depend on the target or view."""

    model_config = ConfigDict(extra="allow")


class Rejected(BaseModel):
    smiles: str
    detail: str
    code: str


class Submitted(BaseModel):
    project: Optional[str]
    dry_run: bool
    queued: list[dict[str, Any]] = Field(description="Queue entries (queue_id), not molecules: the controller "
                                                     "makes the molecule later; molecule_id is set for an Extend, "
                                                     "else find it with autodft_status(project)")
    rejected: list[Rejected]
    skipped: list[Any]
    reactions: list[Any] = Field(description="Created reaction ids; a dry run's planned reactions")
    validation: dict[str, Any] = Field(description="SMILES checks by SMILES; concise: only those with a warning")
    method: Optional[dict[str, Any]] = Field(
        None, description="New molecules: the headers, Advanced settings and ORCA version they run at, which came "
                          "from the project (inherited) and warnings")


class Found(BaseModel):
    items: list[dict[str, Any]]
    total: int


class Download(BaseModel):
    method: Literal["GET", "POST"]
    path: str = Field(description="The REST route; the user fetches it with their API key as "
                                  "'Authorization: Bearer <key>' or 'X-AutoDFT-API-Key: <key>'")
    url: Optional[str] = Field(None, description="path on this server, when the request names its host")
    auth: str = Field(description="The header that carries the user's API key")


class Results(Payload):
    """A view's payload; view="file" gives the fields below."""

    filename: Optional[str] = None
    bytes: Optional[int] = Field(None, description="The file's size; null for a zip built as it downloads")
    download: Optional[Download] = None


class Skipped(BaseModel):
    in_slurm: int
    blocked: int
    ts: int


class Rerun(BaseModel):
    dry_run: bool
    reset: list[int]
    skipped: Skipped
    deleted: dict[str, Any]


_READ = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)
_WRITE = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=False)
_DESTRUCTIVE = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=False,
                               open_world_hint=False)


def _result(data: dict, error: bool = False) -> CallToolResult:
    text = json.dumps(data)
    return CallToolResult(content=[TextContent(type="text", text=text)], structured_content=json.loads(text),
                          is_error=error)


def _server_paths(value, key: Optional[str] = None):
    """*value* with each ``path`` (a server path, not the client's) renamed ``server_path``; a download's kept."""
    if isinstance(value, dict):
        return value if key == "download" else {
            ("server_path" if k == "path" else k): _server_paths(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_server_paths(v) for v in value]
    return value


def _with_next(value):
    """*value* with ``next`` beside every ``orca_error`` that is an input error."""
    if isinstance(value, dict):
        out = {k: _with_next(v) for k, v in value.items()}
        if str(out.get("orca_error") or "").startswith("INPUT ERROR"):
            out["next"] = _INPUT_ERROR_NEXT
        return out
    if isinstance(value, list):
        return [_with_next(v) for v in value]
    return value


def _call(verb: Callable[[], dict]) -> CallToolResult:
    """*verb*'s return, or its refusal as an error result; anything else is logged and code "internal"."""
    try:
        return _result(_with_next(_server_paths(verb())))
    except Refused as exc:
        # The shared refusal texts name the verbs; here they are tools.
        body = {**exc.body(), "detail": exc.detail.replace("search kind", "autodft_search kind")}
        return _result({**body, "status": exc.status}, error=True)
    except Exception as exc:  # noqa: BLE001 - CubeError and faults, as the REST handler renders them
        if (refused := id_overflow(exc)) is not None:
            return _result({**refused.body(), "status": refused.status}, error=True)
        logger.exception("MCP tool failed")
        return _result({"detail": f"{type(exc).__name__}: {exc}", "code": "internal", "status": 500}, error=True)


# How the user sends their key to a download route.
_AUTH = "Authorization: Bearer <your API key> (or X-AutoDFT-API-Key: <your API key>)"


def _download(ctx: Context, method: str, path: str) -> dict:
    request = ctx.request_context.request
    base = str(request.base_url).rstrip("/") if request is not None else None
    return {"method": method, "path": path, "url": f"{base}{path}" if base else None, "auth": _AUTH}


def _file_route(name: str, file: Optional[str], task_id: Optional[int], reaction_id: Optional[int],
                operation_id: Optional[int]) -> tuple[str, str]:
    """(method, path) of the REST route that downloads what autodft_results(view="file") names."""
    if operation_id is not None:
        return "GET", f"/api/jobs/{operation_id}/download"
    project = name.replace("/", ":")
    if reaction_id is not None:
        query = f"?task_id={task_id}" if task_id is not None else ""
        return "GET", f"/api/projects/{project}/ts/{reaction_id}/files/{file}{query}"
    if file in densities.KINDS:
        return "POST", f"/api/projects/{project}/densities/{task_id}/{file}"
    return "GET", f"/api/projects/{project}/tasks/{task_id}/files/{file}"


def _scalar(value) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _compact(value) -> bool:
    """A scalar, a list of at most 10 scalars or a flat dict: small enough for a concise result."""
    if isinstance(value, list):
        return len(value) <= 10 and all(map(_scalar, value))
    if isinstance(value, dict):
        return all(map(_scalar, value.values()))
    return _scalar(value)


def _concise_conformers(found: dict) -> dict:
    """Energies, exclusion and the compact observables; ``omitted`` names the rest."""
    rows = []
    for r in found["results"]:
        observables = r.get("observables") or {}
        kept = {k: v for k, v in observables.items() if _compact(v)}
        rows.append({**{k: r.get(k) for k in ("task_id", "job_id", "energy_eh", "g_minus_e_el_eh", "exclusion")},
                     "observables": kept, "omitted": sorted(set(observables) - set(kept))})
    return {**found, "results": rows}


def _concise_state_analysis(found: dict) -> dict:
    """Per molecule the lowest-energy mode's values, its picks reduced to their conformer and task."""
    def molecule(m: dict) -> dict:
        mode = (m.get("modes") or {}).get("lowest_energy") or {}
        picks = {state: {k: pick.get(k) for k in ("conformer_index", "opt_task_id")}
                 for state, pick in (mode.get("picks") or {}).items() if pick}
        return {"id": m["id"], "smiles": m["smiles"], "state_id": m.get("state_id"),
                **{k: v for k, v in mode.items() if k not in ("mode", "picks")}, "picks": picks}
    return {**found, "molecules": [molecule(m) for m in found.get("molecules", [])]}


def _concise_conformer_status(found: dict) -> dict:
    """Per state its task status counts over the conformers, failed task ids and conformers that lost bonds."""
    def state(s: dict) -> dict:
        counts, failed, lost = Counter(), [], 0
        for conformer in s.get("conformers", []):
            tasks = conformer.get("tasks") or {}
            for key, value in conformer.items():
                if key in ("index", "connectivity", "tasks") or not isinstance(value, str):
                    continue
                counts[value] += 1
                if value == TaskStatus.failed.value and key in tasks:
                    failed.append(tasks[key])
            lost += bool((conformer.get("connectivity") or {}).get("lost"))
        return {**{k: s.get(k) for k in ("id", "description", "charge", "multiplicity", "confsearch")},
                "conformers": len(s.get("conformers", [])), "tasks": dict(counts), "failed_task_ids": failed,
                "lost_bonds": lost}
    return {**found, "molecules": [{"id": m["id"], "smiles": m["smiles"], "states": [state(s) for s in m["states"]]}
                                   for m in found["molecules"]]}


def _concise_molecule(found: dict) -> dict:
    """The molecule with its states' counts, and each task's id, state, type, status (a failed one's reasons)."""
    m = found["molecule"]

    def task(t: dict) -> dict:
        out = {k: t[k] for k in ("id", "state_id", "type", "status")}
        if t["status"] == TaskStatus.failed.value and t["jobs"]:
            last = max(t["jobs"], key=lambda j: j["attempt"])
            ran = [j for j in t["jobs"] if j.get("orca_error")]
            out["fail_reason"] = last.get("fail_reason")
            out["orca_error"] = ran[-1]["orca_error"] if ran else None
            if (out["orca_error"] or "").startswith("INPUT ERROR"):
                out["next"] = _INPUT_ERROR_NEXT
        return out
    return {**found,
            "molecule": {**{k: m[k] for k in ("id", "smiles", "project", "kind", "archived", "priority")},
                         "states": [{k: s[k] for k in ("id", "label", "charge", "multiplicity", "counts")}
                                    for s in m["states"]]},
            "tasks": [task(t) for t in found["tasks"]]}


def _concise_reaction(found: dict) -> dict:
    """The reaction without its conformers' geometries and mode vectors (the xyz is a REST download)."""
    results = found.get("results") or {}
    if "conformers" not in results:
        return found
    conformers = [{k: v for k, v in c.items() if k not in ("xyz", "mode")} for c in results["conformers"]]
    return {**found, "results": {**results, "conformers": conformers}}


# What to do about a task ORCA refused to read.
_INPUT_ERROR_NEXT = ("resubmit with a different header (header_*_id): that makes new states, which re-run their own "
                     "optimisation too, not only the singlepoint; a rerun repeats the same input, and task reruns "
                     "are admin-only")

def _concise_methods(found: dict) -> dict:
    """The methods without the generated ORCA inputs: headers, settings and categories stay."""
    return {**found, "groups": [{**g, "inputs": [{k: v for k, v in i.items() if k != "input"}
                                                 for i in g.get("inputs", [])]} for g in found.get("groups", [])]}


_CONCISE_RESULTS = {"conformers": _concise_conformers, "state_analysis": _concise_state_analysis,
                    "methods": _concise_methods}


class _StrictServer(MCPServer):
    """Refuses an argument its tool does not take, which the SDK would drop unseen."""

    async def call_tool(self, name: str, arguments: dict[str, Any], context: Optional[Context] = None):
        tool = self._tool_manager.get_tool(name)
        if tool is not None:
            known = {f.alias or n for n, f in tool.fn_metadata.arg_model.model_fields.items()}
            unknown = sorted(set(arguments) - known)
            if unknown:
                return _result({"detail": f"Unknown argument(s) for {name}: {', '.join(unknown)}.",
                                "code": "invalid_request", "status": 400}, error=True)
        return await super().call_tool(name, arguments, context)


def _add_docs(server: MCPServer, root: Path) -> None:
    """Each page of DOC_PAGES under *root* as a resource, read on every request; none without *root*."""
    for page, description in DOC_PAGES.items():
        path = root / f"{page}.md"
        if path.is_file():
            server.add_resource(FileResource(uri=f"autodft://docs/{page}", name=page, description=description,
                                             mime_type="text/markdown", path=path.resolve()))


def build_server(caller: Optional[Identity] = None) -> MCPServer:
    """The seven tools and the docs resources; *caller* answers every call no HTTP request names (in-process)."""
    server = _StrictServer("autodft", version=__version__, instructions=INSTRUCTIONS)
    _add_docs(server, DOCS)

    def who(ctx: Context) -> Identity:
        request = ctx.request_context.request
        identity = getattr(getattr(request, "state", None), "identity", None) if request is not None else caller
        if identity is None:
            raise Refused("Authentication required: send your API key.", 401)
        return identity

    def tool(annotations: ToolAnnotations):
        """``server.tool`` named ``autodft_<fn>``, with the docstring dedented as the description."""
        return lambda fn: server.tool(name=f"autodft_{fn.__name__}", annotations=annotations,
                                      description=inspect.cleandoc(fn.__doc__))(fn)

    @tool(_WRITE)
    def submit(ctx: Context,
               spec: Annotated[Submission, Field(description="What to queue: molecules (smiles or smiles_list), "
                                                             "an Extend (extend) or TS reactions (reactions)")],
               dry_run: Annotated[bool, Field(description="Run every check and plan, writing nothing")] = False,
               atomic: Annotated[bool, Field(description="Refuse the whole batch when any line is refused, "
                                                         "instead of queuing the rest")] = False,
               detail: Detail = "concise",
               ) -> Annotated[CallToolResult, Submitted]:
        """Use to queue new molecules, add states or categories to a project's molecules, or create TS reactions.
        Next: poll autodft_status(project), or autodft_status(reaction_id) for a reaction, until done.

        Molecules: spec.smiles or spec.smiles_list into spec.project. Extend: spec.extend, for all of the
        project's molecules or spec.smiles_list; it only adds what each lacks and never reruns existing tasks
        (queued lists each molecule's adds and kept_tasks). TS reactions: spec.reactions, all or none.
        dry_run checks and plans, writing nothing; atomic refuses the whole batch when any line is refused.
        Headers, Advanced settings and orca_version not named are the project's own where its molecules share
        them, else the defaults; the reply's method says which (cores, memory and time are never inherited).
        A priority other than 10 is admin's. concise keeps only the SMILES checks with a warning.
        """
        def run() -> dict:
            out = service.submit(who(ctx), spec, dry_run=dry_run, atomic=atomic)
            if detail == "concise":
                out["validation"] = {s: c for s, c in out["validation"].items() if c.get("warning")}
            return out
        return _call(run)

    @tool(_READ)
    def status(ctx: Context,
               project: Annotated[Optional[str], Field(description="A project (owner/project, or bare for "
                                                                   "yours); omit every target for your overview")]
               = None,
               molecule_id: Annotated[Optional[int], Field(description="A molecule: {molecule, tasks}")] = None,
               reaction_id: Annotated[Optional[int], Field(description="A TS reaction with its results (of "
                                                                       "project if given)")] = None,
               operation_id: Annotated[Optional[int], Field(description="A background export or archive "
                                                                        "Operation")] = None,
               view: Annotated[Literal["summary", "molecules", "extend"],
                               Field(description="With project: summary (its detail), molecules (per-conformer "
                                                 "task status) or extend (what Extend may add)")] = "summary",
               detail: Detail = "concise",
               ) -> Annotated[CallToolResult, Payload]:
        """Use to check progress: your overview, a project, a molecule, a TS reaction or a background operation.
        Next: when a project is complete, autodft_results(project, view); when an operation succeeded, its download.

        No target: your overview with the cluster (breaker, hold, queue). project: its detail, per-conformer
        task status (view="molecules") or what Extend may add (view="extend"). molecule_id: {molecule, tasks}.
        reaction_id (of project if given): the reaction with its barriers. operation_id: a background export or
        archive (poll it until status is successful or failed; an export then names its download). A
        server_path is on the server and not readable by you.
        concise trims view="molecules" to counts and failed task ids, molecule_id to task statuses and a
        reaction's conformers to their values (no xyz or mode vectors).
        """
        def run() -> dict:
            found = service.status(who(ctx), project=project, molecule_id=molecule_id, reaction_id=reaction_id,
                                   operation_id=operation_id, view=view)
            if operation_id is not None:
                if found["status"] == "successful" and ((found["result"] or {}).get("downloadable")
                                                        or found["kind"] == "export_files"):
                    found["download"] = _download(ctx, *_file_route(found["qualified_name"], None, None, None,
                                                                    operation_id))
                return found
            if detail == "detailed":
                return found
            if molecule_id is not None:
                return _concise_molecule(found)
            if reaction_id is not None:
                return _concise_reaction(found)
            return _concise_conformer_status(found) if view == "molecules" and project is not None else found
        return _call(run)

    @tool(_READ)
    def search(ctx: Context,
               kind: Annotated[service.SearchKind, Field(description="What to list")],
               project: Annotated[Optional[str], Field(description="Only this project's items; operations need "
                                                                   "it")] = None,
               status: Annotated[Optional[SearchStatus],
                                 Field(description="tasks: a task status; jobs: a SLURM state, or running/pending; "
                                                   "headers: all (admin: the deleted too)")] = None,
               type: Annotated[Optional[SearchType], Field(description="tasks: a task type; headers: their kind "
                                                                       "(confsearch, optimization, singlepoint)")]
               = None,
               task_id: Annotated[Optional[int], Field(description="jobs: only this task's jobs")] = None,
               limit: Annotated[int, Field(ge=1, le=500, description="Most items returned")] = 50,
               offset: Annotated[int, Field(ge=0, description="Items skipped, for paging")] = 0,
               ) -> Annotated[CallToolResult, Found]:
        """Use to list projects, molecules, tasks, jobs, the queue, operations, reactions or headers, and their ids.
        Next: pass the ids to autodft_status, autodft_results, autodft_rerun or autodft_cancel.

        Returns {items, total}: newest first but projects (by name), the queue (by priority) and reactions (by
        id); total counts every match. tasks take project, status (a task status) and type (a task type); jobs
        take project, status (a SLURM state, or running/pending) and task_id; molecules, queue,
        failed_submissions and reactions take project; operations need project; headers take type (their kind)
        and status="all". Jobs name a failed one's orca_error.
        """
        return _call(lambda: service.search(who(ctx), kind, project=project, status=status, type=type,
                                            task_id=task_id, limit=limit, offset=offset))

    @tool(_READ)
    def results(ctx: Context,
                project: Annotated[str, Field(description="The project (owner/project, or bare for yours)")],
                view: Annotated[service.ResultView, Field(description="Which results; file names one file and its "
                                                                      "download route, never its content")],
                molecule_id: Annotated[Optional[int], Field(description="conformers, photophysics: only this "
                                                                        "molecule")] = None,
                task_id: Annotated[Optional[int], Field(description="conformers: only this task; file: the task "
                                                                    "whose file, or a reaction's host task")] = None,
                file: Annotated[Optional[service.FileKind],
                                Field(description="view=file: a task's out, xyz, eldens or spindens; a reaction's "
                                                  "out, mep, irc or interp")] = None,
                reaction_id: Annotated[Optional[int], Field(description="view=file: the TS reaction whose file "
                                                                        "is named")] = None,
                operation_id: Annotated[Optional[int], Field(description="view=file: a successful export whose "
                                                                         "file is named")] = None,
                detail: Detail = "concise",
                ) -> Annotated[CallToolResult, Results]:
        """Use to read a project's results: energies, observables and the dashboard's analyses, once it is complete.
        Next: autodft_export for many files as one zip; a file is only ever downloaded by the user, with their key.

        conformers: the Result of every successful task (of molecule_id/task_id if given). energies: E and G
        (Eh) by singlepoint task, each with its molecule_id, smiles, state and type (type singlepoint is the
        state's relaxed energy of one conformer). densities, state_analysis, photophysics (of molecule_id if
        given), methods: the dashboard's payloads; energies, photophysics and reactions name their method. file:
        {filename, bytes, download} of task task_id's out (a failed task's too), xyz (a conformer search's: its
        ensemble), eldens or spindens (a density cube is built first if needed), of reaction
        reaction_id's out, mep, irc or interp (of host task task_id if given), or of the export operation_id.
        concise trims conformers to energies and compact observables (omitted names the rest) and
        state_analysis to the lowest-energy values, methods without the generated ORCA inputs.
        """
        def run() -> dict:
            identity = who(ctx)
            args = dict(molecule_id=molecule_id, task_id=task_id, file=file, reaction_id=reaction_id,
                        operation_id=operation_id)
            if view != "file":
                found = service.results(identity, project, view, **args)
                concise = _CONCISE_RESULTS.get(view) if detail == "concise" else None
                return concise(found) if concise else found
            name = service.project_name(identity, project)
            if operation_id is None:
                # A read of job folders (a cube may be built), which the project's archive waits for.
                project_jobs.begin_read(name)
            try:
                found = service.results(identity, project, view, **args)
            finally:
                if operation_id is None:
                    project_jobs.end_read(name)
            return {"filename": found["filename"], "bytes": found["bytes"],
                    "download": _download(ctx, *_file_route(name, file, task_id, reaction_id, operation_id))}
        return _call(run)

    @tool(_DESTRUCTIVE)
    def export(ctx: Context,
               project: Annotated[str, Field(description="The project (owner/project, or bare for yours)")],
               format: Annotated[Literal["csv", "json", "files", "xlsx", "photophysics", "reactivity"],
                                 Field(description="csv/json: reported conformer per state; xlsx: state analysis; "
                                                   "files: the export tree, downloaded as one zip")] = "csv",
               all_conformers: Annotated[bool, Field(description="Every valid conformer, not only the reported "
                                                                 "one")] = False,
               keep_gbw: Annotated[bool, Field(description="files: also copy singlepoint .gbw files")] = False,
               archive: Annotated[bool, Field(description="Export and Delete: delete the project's comp_data "
                                                          "once its jobs finish (needs confirm)")] = False,
               confirm: Annotated[Optional[str], Field(description="With archive: the qualified project name "
                                                                   "(owner/project)")] = None,
               ) -> Annotated[CallToolResult, Operation]:
        """Use to write a project's results to files (csv, json, xlsx, the export tree), or to archive a project.
        Next: poll autodft_status(operation_id) until successful; it then names the file's path and download route.

        Starts a background Operation writing format into the project's export folder on the server; every
        format, files too (as one zip of the tree), then downloads from the route status names. archive
        is Export and Delete instead (confirm = the qualified project name): it deletes the project's comp_data
        once its jobs finish. Only archive is destructive.
        """
        return _call(lambda: service.export(who(ctx), project, format, all_conformers=all_conformers,
                                            keep_gbw=keep_gbw, archive=archive, confirm=confirm))

    @tool(_DESTRUCTIVE)
    def rerun(ctx: Context,
              task_id: Annotated[Optional[int], Field(description="A failed task back to created (admin)")] = None,
              project: Annotated[Optional[str], Field(description="Every failed task of this project (admin); "
                                                                  "with reaction_id, the reaction's project")]
              = None,
              reaction_id: Annotated[Optional[int], Field(description="A failed TS reaction, restarted at its "
                                                                      "failed stage")] = None,
              all_projects: Annotated[bool, Field(description="Every failed task of every project (admin)")]
              = False,
              force: Annotated[bool, Field(description="With task_id: any task, deleting its jobs and what was "
                                                       "built on them")] = False,
              dry_run: Annotated[bool, Field(description="Report what would be reset, writing nothing")] = False,
              ) -> Annotated[CallToolResult, Rerun]:
        """Use to retry failed work: a task, a project's or every failed task, or a failed TS reaction.
        Next: poll autodft_status of the project or reaction until done.

        task_id: a failed task back to created (force: any task, deleting its jobs and what was built on
        them). reaction_id: a failed reaction restarted at its failed stage (of project if given). project, or
        all_projects: every failed task of it, or of all, but those in SLURM, blocked or of a reaction. Tasks
        are admin's; dry_run writes nothing.
        """
        return _call(lambda: service.rerun(who(ctx), task_id=task_id, project=project, reaction_id=reaction_id,
                                           all_projects=all_projects, force=force, dry_run=dry_run))

    @tool(_DESTRUCTIVE)
    def cancel(ctx: Context,
               molecule_id: Annotated[Optional[int], Field(description="Delete this molecule (confirm = its "
                                                                       "SMILES)")] = None,
               project: Annotated[Optional[str], Field(description="Delete this project (confirm = its qualified "
                                                                   "name); with reaction_id, the reaction's")]
               = None,
               reaction_id: Annotated[Optional[int], Field(description="Delete this TS reaction and its host "
                                                                       "molecule (confirm = its reaction SMILES)")]
               = None,
               confirm: Annotated[Optional[str], Field(description="The exact confirmation; needed when dry_run "
                                                                   "is false")] = None,
               dry_run: Annotated[bool, Field(description="Return what would go and change nothing; false "
                                                          "deletes")] = True,
               delete_exports: Annotated[bool, Field(description="With project: also delete its export folder")]
               = False,
               unfinished: Annotated[bool, Field(description="With project: only its molecules with work still "
                                                             "open, under one confirm")] = False,
               ) -> Annotated[CallToolResult, Payload]:
        """Use to delete a molecule, a project or a TS reaction for good; preview first (the default).
        Next: call again with dry_run=false and confirm, the exact value a refusal names.

        Deletes a molecule (confirm = its SMILES), a project (its qualified name; delete_exports also its
        export folder), every unfinished molecule of a project (unfinished=true; confirm = "unfinished in
        <owner/project>", as the preview names it) or a reaction with its host molecule (its reaction SMILES; of
        project if given): rows, SLURM jobs and files. Stopping running work means deleting it. dry_run, the
        default, returns what would go and changes nothing. Irreversible.
        """
        return _call(lambda: service.cancel(who(ctx), molecule_id=molecule_id, project=project,
                                            reaction_id=reaction_id, confirm=confirm, dry_run=dry_run,
                                            delete_exports=delete_exports, unfinished=unfinished))

    return server


def endpoint(host: str) -> tuple[list, Callable]:
    """The ``/mcp`` route (stateless, JSON responses) and the lifespan that runs its session manager."""
    server = build_server()
    routes = server.streamable_http_app(streamable_http_path=PATH, stateless_http=True, json_response=True,
                                        host=host).routes

    @asynccontextmanager
    async def lifespan(app):  # noqa: ANN001
        async with server.session_manager.run():
            yield

    return routes, lifespan
