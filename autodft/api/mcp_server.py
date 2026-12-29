"""The MCP endpoint: the seven verbs of :mod:`autodft.service` as tools, served at ``/mcp`` by the dashboard's app.

Needs the ``mcp`` extra. The caller is the API key's user, never a tool argument; a refusal is an error result
whose structured content is ``{"detail", "code", "status", ...}``, any other failure one with code ``internal``;
an unknown argument is refused (``invalid_request``), other invalid arguments are the SDK's plain-text error results.
The verbs are synchronous; the SDK runs a sync tool on a worker thread, off the event loop.
"""

from __future__ import annotations

import base64
import inspect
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

    def tool(annotations: ToolAnnotations):
        """``server.tool`` with the docstring dedented as the description."""
        return lambda fn: server.tool(annotations=annotations, description=inspect.cleandoc(fn.__doc__))(fn)

    @tool(_WRITE)
    def submit(ctx: Context,
               spec: Annotated[Submission, Field(description="What to queue: molecules (smiles or smiles_list), "
                                                             "an Extend (extend) or TS reactions (reactions)")],
               dry_run: Annotated[bool, Field(description="Run every check and plan, writing nothing")] = False,
               atomic: Annotated[bool, Field(description="Refuse the whole batch when any line is refused, "
                                                         "instead of queuing the rest")] = False,
               ) -> Annotated[CallToolResult, Submitted]:
        """Use to queue new molecules, add states or categories to a project's molecules, or create TS reactions.

        Molecules: spec.smiles or spec.smiles_list into spec.project. Extend: spec.extend, for all of the
        project's molecules or spec.smiles_list. TS reactions: spec.reactions, all or none.
        dry_run checks and plans, writing nothing; atomic refuses the whole batch when any line is refused.
        A priority other than 10 is admin's.
        """
        return _call(lambda: service.submit(who(ctx), spec, dry_run=dry_run, atomic=atomic))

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
               ) -> Annotated[CallToolResult, Payload]:
        """Use to check progress: your overview, a project, a molecule, a TS reaction or a background operation.

        No target: your overview with the cluster (breaker, hold, queue). project: its detail, per-conformer
        task status (view="molecules") or what Extend may add (view="extend"). molecule_id: {molecule, tasks}.
        reaction_id (of project if given): the reaction with its results. operation_id: a background export or
        archive (poll it until status is successful or failed).
        """
        return _call(lambda: service.status(who(ctx), project=project, molecule_id=molecule_id,
                                            reaction_id=reaction_id, operation_id=operation_id, view=view))

    @tool(_READ)
    def search(ctx: Context,
               kind: Annotated[service.SearchKind, Field(description="What to list")],
               project: Annotated[Optional[str], Field(description="Only this project's items; operations and "
                                                                   "reactions need it")] = None,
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

        Returns {items, total}: newest first but projects (by name), the queue (by priority) and reactions (by
        id); total counts every match. tasks take project, status (a task status) and type (a task type); jobs
        take project, status (a SLURM state, or running/pending) and task_id; molecules, queue and
        failed_submissions take project; operations and reactions need project; headers take type (their kind)
        and status="all".
        """
        return _call(lambda: service.search(who(ctx), kind, project=project, status=status, type=type,
                                            task_id=task_id, limit=limit, offset=offset))

    @tool(_READ)
    def results(ctx: Context,
                project: Annotated[str, Field(description="The project (owner/project, or bare for yours)")],
                view: Annotated[service.ResultView, Field(description="Which results; file returns one file's "
                                                                      "content")],
                molecule_id: Annotated[Optional[int], Field(description="conformers, photophysics: only this "
                                                                        "molecule")] = None,
                task_id: Annotated[Optional[int], Field(description="conformers: only this task; file: the task "
                                                                    "whose file, or a reaction's host task")] = None,
                file: Annotated[Optional[service.FileKind],
                                Field(description="view=file: a task's out, xyz, eldens or spindens; a reaction's "
                                                  "out, mep, irc or interp")] = None,
                reaction_id: Annotated[Optional[int], Field(description="view=file: the TS reaction whose file "
                                                                        "is read")] = None,
                operation_id: Annotated[Optional[int], Field(description="view=file: a successful export whose "
                                                                         "file is read")] = None,
                offset: Annotated[Optional[Annotated[int, Field(ge=0)]],
                                  Field(description="view=file: byte offset to read from; null: 0")] = None,
                max_bytes: Annotated[Optional[Annotated[int, Field(ge=1, le=MAX_BYTES)]],
                                     Field(description="view=file: most bytes returned; null: 256 KiB")] = None,
                ) -> Annotated[CallToolResult, Results]:
        """Use to read a project's results: energies, observables, the dashboard's analyses or a file's content.

        conformers: the Result of every successful task (of molecule_id/task_id if given); energies,
        densities, state_analysis, photophysics (of molecule_id if given), methods: the dashboard's payloads.
        file: max_bytes of a file from offset: task task_id's out, xyz, eldens or spindens (a density cube is
        built first if needed); reaction reaction_id's out, mep, irc or interp (of host task task_id if given);
        or the file of the successful export operation_id (an xlsx comes base64). offset and max_bytes (default
        256 KiB) are for view="file"; a text page ends on a whole character, so offset + length is the next.
        """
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

    @tool(_DESTRUCTIVE)
    def export(ctx: Context,
               project: Annotated[str, Field(description="The project (owner/project, or bare for yours)")],
               format: Annotated[Literal["csv", "json", "files", "xlsx", "photophysics", "reactivity"],
                                 Field(description="csv/json: reported conformer per state; xlsx: state analysis; "
                                                   "files: the full export tree")] = "csv",
               all_conformers: Annotated[bool, Field(description="Every valid conformer, not only the reported "
                                                                 "one")] = False,
               keep_gbw: Annotated[bool, Field(description="files: also copy singlepoint .gbw files")] = False,
               archive: Annotated[bool, Field(description="Export and Delete: delete the project's comp_data "
                                                          "once its jobs finish (needs confirm)")] = False,
               confirm: Annotated[Optional[str], Field(description="With archive: the qualified project name "
                                                                   "(owner/project)")] = None,
               ) -> Annotated[CallToolResult, Operation]:
        """Use to write a project's results to files (csv, json, xlsx, the export tree), or to archive a project.

        Starts a background Operation writing format into the project's export folder; poll
        status(operation_id) and fetch a csv, json, xlsx, photophysics or reactivity file with
        results(view="file", operation_id). archive is Export and Delete instead (confirm = the qualified
        project name): it deletes the project's comp_data once its jobs finish. Only archive is destructive.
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
               ) -> Annotated[CallToolResult, Payload]:
        """Use to delete a molecule, a project or a TS reaction for good; preview first (the default).

        Deletes a molecule (confirm = its SMILES), a project (its qualified name; delete_exports also its
        export folder) or a reaction with its host molecule (its reaction SMILES; of project if given): rows,
        SLURM jobs and files. dry_run, the default, returns what would go and changes nothing. Irreversible.
        """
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
