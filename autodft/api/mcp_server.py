"""The MCP endpoint: the seven verbs of :mod:`autodft.service` as tools, served at ``/mcp`` by the dashboard's app.

Needs the ``mcp`` extra. The caller is the API key's user, never a tool argument; a refusal is an error result
whose structured content is ``{"detail", "code", "status", ...}``, any other failure one with code ``internal``;
an unknown argument is refused (``invalid_request``), other invalid arguments are the SDK's plain-text error results.
The verbs are synchronous; the SDK runs a sync tool on a worker thread, off the event loop.
"""

from __future__ import annotations

import base64
import json
import logging
from contextlib import asynccontextmanager
from typing import Annotated, Any, Callable, Literal, Optional

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

from autodft import __version__, service
from autodft.api import project_jobs
from autodft.api.identity import Identity
from autodft.api.submission import HEADER_SLOTS
from autodft.models import SlurmStatus, TaskStatus, TaskType
from autodft.models.enums import SLURM_STATUS_GROUPS, TERMINAL_SLURM_STATES, TRANSIENT_SLURM_STATES
from autodft.refusals import Refused, id_overflow
from autodft.schemas import Operation, Submission

logger = logging.getLogger(__name__)

PATH = "/mcp"
# The most a results file call returns, before base64.
MAX_BYTES = 1024 * 1024
_PAGE = 256 * 1024
_BINARY = (".xlsx",)

# search's filters as enums: task statuses, SLURM states and groups, and "all" (headers); task types and header kinds.
SearchStatus = Literal[tuple(sorted({s.value for s in TaskStatus} | {s.value for s in SlurmStatus}
                                    | TRANSIENT_SLURM_STATES | TERMINAL_SLURM_STATES | set(SLURM_STATUS_GROUPS)
                                    | {"all"}))]
SearchType = Literal[tuple(sorted({t.value for t in TaskType} | set(HEADER_SLOTS)))]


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
    queued: list[dict[str, Any]]
    rejected: list[Rejected]
    skipped: list[Any]
    reactions: list[Any] = Field(description="Created reaction ids; a dry run's planned reactions")
    validation: dict[str, Any]
    method: Optional[dict[str, Any]] = Field(
        None, description="New molecules: the headers, Advanced settings and ORCA version they run at, which came "
                          "from the project (inherited) and warnings")


class Found(BaseModel):
    items: list[dict[str, Any]]
    total: int


class Results(Payload):
    """A view's payload; view="file" gives the fields below."""

    filename: Optional[str] = None
    bytes: Optional[int] = Field(None, description="The file's size")
    offset: Optional[int] = None
    length: Optional[int] = Field(None, description="Bytes returned from offset")
    truncated: Optional[bool] = Field(None, description="Whether bytes are left after offset + length")
    encoding: Optional[Literal["utf-8", "base64"]] = None
    content: Optional[str] = None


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


def _call(verb: Callable[[], dict]) -> CallToolResult:
    """*verb*'s return, or its refusal as an error result; anything else is logged and code "internal"."""
    try:
        return _result(verb())
    except Refused as exc:
        return _result({**exc.body(), "status": exc.status}, error=True)
    except Exception as exc:  # noqa: BLE001 - CubeError and faults, as the REST handler renders them
        if (refused := id_overflow(exc)) is not None:
            return _result({**refused.body(), "status": refused.status}, error=True)
        logger.exception("MCP tool failed")
        return _result({"detail": f"{type(exc).__name__}: {exc}", "code": "internal", "status": 500}, error=True)


def _whole_utf8(chunk: bytes) -> bytes:
    """*chunk* without a trailing incomplete UTF-8 character (unless that is all it holds)."""
    for back in range(1, min(4, len(chunk)) + 1):
        byte = chunk[-back]
        if byte & 0xC0 != 0x80:  # the lead byte of the last character
            size = 1 if byte < 0x80 else 2 if byte < 0xE0 else 3 if byte < 0xF0 else 4
            return chunk[:-back] if size > back and back < len(chunk) else chunk
    return chunk


def _content(found: dict, offset: int, max_bytes: int) -> dict:
    """*max_bytes* of the file *found* names from *offset*, as text or (a workbook) base64; a text page ends on a
    whole character, so ``offset + length`` is the next page's offset."""
    try:
        with open(found["path"], "rb") as fh:
            fh.seek(offset)
            chunk = fh.read(max_bytes)
    except OSError:
        raise Refused("The file is no longer on disk.", 404) from None
    binary = found["filename"].endswith(_BINARY)
    if not binary and offset + len(chunk) < found["bytes"]:
        chunk = _whole_utf8(chunk)
    return {"filename": found["filename"], "bytes": found["bytes"], "offset": offset, "length": len(chunk),
            "truncated": offset + len(chunk) < found["bytes"], "encoding": "base64" if binary else "utf-8",
            "content": base64.b64encode(chunk).decode() if binary else chunk.decode("utf-8", errors="replace")}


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


def build_server(caller: Optional[Identity] = None) -> MCPServer:
    """The seven tools; *caller* answers every call no HTTP request names (an in-process client)."""
    server = _StrictServer("autodft", version=__version__, instructions=(
        "AutoDFT queues molecules for automated ORCA DFT workflows on a SLURM cluster and reports their results. "
        "Projects are owner/project; a bare name is your own. cancel and export(archive) preview or need confirm."))

    def who(ctx: Context) -> Identity:
        request = ctx.request_context.request
        identity = getattr(getattr(request, "state", None), "identity", None) if request is not None else caller
        if identity is None:
            raise Refused("Authentication required: send your API key.", 401)
        return identity

    @server.tool(annotations=_WRITE)
    def submit(ctx: Context, spec: Submission, dry_run: bool = False,
               atomic: bool = False) -> Annotated[CallToolResult, Submitted]:
        """Queue molecules (spec.smiles or spec.smiles_list) into spec.project, an Extend of the project's
        molecules (spec.extend: all, or spec.smiles_list) or TS reactions (spec.reactions, all or none).
        dry_run checks and plans, writing nothing; atomic refuses the whole batch when any line is refused.
        Headers, Advanced settings and orca_version not named are the project's own where its molecules share
        them, else the defaults; the reply's method says which (cores, memory and time are never inherited).
        A priority other than 10 is admin's."""
        return _call(lambda: service.submit(who(ctx), spec, dry_run=dry_run, atomic=atomic))

    @server.tool(annotations=_READ)
    def status(ctx: Context, project: Optional[str] = None, molecule_id: Optional[int] = None,
               reaction_id: Optional[int] = None, operation_id: Optional[int] = None,
               view: Literal["summary", "molecules", "extend"] = "summary") -> Annotated[CallToolResult, Payload]:
        """No target: your overview with the cluster (breaker, hold, queue). project: its detail, per-conformer
        task status (view="molecules") or what Extend may add (view="extend"). molecule_id: {molecule, tasks}.
        reaction_id (of project if given): the reaction with its results. operation_id: a background export or
        archive (poll it until status is successful or failed)."""
        return _call(lambda: service.status(who(ctx), project=project, molecule_id=molecule_id,
                                            reaction_id=reaction_id, operation_id=operation_id, view=view))

    @server.tool(annotations=_READ)
    def search(ctx: Context, kind: service.SearchKind, project: Optional[str] = None,
               status: Optional[SearchStatus] = None, type: Optional[SearchType] = None,
               task_id: Optional[int] = None, limit: Annotated[int, Field(ge=1, le=500)] = 50,
               offset: Annotated[int, Field(ge=0)] = 0) -> Annotated[CallToolResult, Found]:
        """{items, total}: newest first but projects (by name), the queue (by priority) and reactions (by id);
        total counts every match. tasks take project, status (a task status) and type (a task type); jobs take
        project, status (a SLURM state, or running/pending) and task_id; molecules, queue and failed_submissions
        take project; operations and reactions need project; headers take type (their kind) and status="all"."""
        return _call(lambda: service.search(who(ctx), kind, project=project, status=status, type=type,
                                            task_id=task_id, limit=limit, offset=offset))

    @server.tool(annotations=_READ)
    def results(ctx: Context, project: str, view: service.ResultView, molecule_id: Optional[int] = None,
                task_id: Optional[int] = None, file: Optional[service.FileKind] = None,
                reaction_id: Optional[int] = None, operation_id: Optional[int] = None,
                offset: Optional[Annotated[int, Field(ge=0)]] = None,
                max_bytes: Optional[Annotated[int, Field(ge=1, le=MAX_BYTES)]] = None,
                ) -> Annotated[CallToolResult, Results]:
        """conformers: the Result of every successful task (of molecule_id/task_id if given); energies,
        densities, state_analysis, photophysics (of molecule_id if given), methods: the dashboard's payloads.
        file: max_bytes of a file from offset: task task_id's out, xyz, eldens or spindens (a density cube is
        built first if needed); reaction reaction_id's out, mep, irc or interp (of host task task_id if given);
        or the file of the successful export operation_id (an xlsx comes base64). offset and max_bytes (default
        256 KiB) are for view="file"; a text page ends on a whole character, so offset + length is the next."""
        def run() -> dict:
            identity = who(ctx)
            if view != "file" and (offset is not None or max_bytes is not None):
                raise Refused(f"view {view!r} takes no offset or max_bytes.")
            page = (offset or 0, max_bytes or _PAGE)
            if view == "file" and operation_id is None:
                # A read of job folders, which the project's archive waits for.
                name = service.project_name(identity, project)
                project_jobs.begin_read(name)
                try:
                    found = service.results(identity, project, view, molecule_id=molecule_id, task_id=task_id,
                                            file=file, reaction_id=reaction_id)
                    return _content(found, *page)
                finally:
                    project_jobs.end_read(name)
            found = service.results(identity, project, view, molecule_id=molecule_id, task_id=task_id, file=file,
                                    reaction_id=reaction_id, operation_id=operation_id)
            return _content(found, *page) if view == "file" else found
        return _call(run)

    @server.tool(annotations=_DESTRUCTIVE)
    def export(ctx: Context, project: str,
               format: Literal["csv", "json", "files", "xlsx", "photophysics", "reactivity"] = "csv",
               all_conformers: bool = False, keep_gbw: bool = False, archive: bool = False,
               confirm: Optional[str] = None) -> Annotated[CallToolResult, Operation]:
        """Start a background Operation writing format into the project's export folder; poll status(operation_id)
        and fetch a csv, json, xlsx, photophysics or reactivity file with results(view="file", operation_id).
        archive is Export and Delete instead (confirm = the qualified project name): it deletes the project's
        comp_data once its jobs finish. Only archive is destructive."""
        return _call(lambda: service.export(who(ctx), project, format, all_conformers=all_conformers,
                                            keep_gbw=keep_gbw, archive=archive, confirm=confirm))

    @server.tool(annotations=_DESTRUCTIVE)
    def rerun(ctx: Context, task_id: Optional[int] = None, project: Optional[str] = None,
              reaction_id: Optional[int] = None, all_projects: bool = False, force: bool = False,
              dry_run: bool = False) -> Annotated[CallToolResult, Rerun]:
        """task_id: a failed task back to created (force: any task, deleting its jobs and what was built on
        them). reaction_id: a failed reaction restarted at its failed stage (of project if given). project, or
        all_projects: every failed task of it, or of all, but those in SLURM, blocked or of a reaction. Tasks
        are admin's; dry_run writes nothing."""
        return _call(lambda: service.rerun(who(ctx), task_id=task_id, project=project, reaction_id=reaction_id,
                                           all_projects=all_projects, force=force, dry_run=dry_run))

    @server.tool(annotations=_DESTRUCTIVE)
    def cancel(ctx: Context, molecule_id: Optional[int] = None, project: Optional[str] = None,
               reaction_id: Optional[int] = None, confirm: Optional[str] = None, dry_run: bool = True,
               delete_exports: bool = False) -> Annotated[CallToolResult, Payload]:
        """Delete a molecule (confirm = its SMILES), a project (its qualified name; delete_exports also its
        export folder) or a reaction with its host molecule (its reaction SMILES; of project if given): rows,
        SLURM jobs and files. dry_run, the default, returns what would go and changes nothing. Irreversible."""
        return _call(lambda: service.cancel(who(ctx), molecule_id=molecule_id, project=project,
                                            reaction_id=reaction_id, confirm=confirm, dry_run=dry_run,
                                            delete_exports=delete_exports))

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
