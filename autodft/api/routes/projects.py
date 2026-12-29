"""Per-project views, downloads, and the archive and export jobs."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Callable, Iterator, Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict

from autodft import service
from autodft.analysis import densities
from autodft.api import project_jobs
from autodft.api.identity import Identity
from autodft.api.routes.common import ProjectName, current_identity
from autodft.refusals import Refused

router = APIRouter()


@router.get("/api/projects")
def api_projects(identity: Identity = Depends(current_identity)):
    """List every distinct project name with summary counts."""
    return service.search(identity, "projects", limit=None)["items"]


@router.get("/api/projects/{name}")
def api_project_detail(name: ProjectName, identity: Identity = Depends(current_identity)):
    """Per-project view: molecules, submission progress, and success rate."""
    return service.status(identity, project=name)


@router.get("/api/projects/{name}/molecules-detail")
def api_project_molecules_detail(name: ProjectName, identity: Identity = Depends(current_identity)):
    """Per-molecule conformer-level breakdown for the dashboard's "Project Overview → Molecules" subpage."""
    return service.status(identity, project=name, view="molecules")


@router.get("/api/projects/{name}/sp-energies")
def api_project_sp_energies(name: ProjectName, identity: Identity = Depends(current_identity)):
    """E (Eh) of every successful singlepoint but NMR and UV/Vis; the relaxed one also G = E + G-E(el)."""
    return service.results(identity, name, "energies")


@router.get("/api/projects/{name}/sp-densities")
def api_project_sp_densities(name: ProjectName, identity: Identity = Depends(current_identity)):
    """Which successful singlepoints have density cubes to show."""
    return service.results(identity, name, "densities")


@router.post("/api/projects/{name}/densities/{task_id}/{kind}")
def api_project_density_cube(
    name: ProjectName, task_id: int, kind: str, identity: Identity = Depends(current_identity),
):
    """One singlepoint's ElDens or SpinDens cube, built with orca_plot first when only its densities are kept.

    POST, since it may build: the cube is cached in the job folder, which can
    take minutes on a fine grid. 503 while no build slot is free.
    """
    if kind not in densities.KINDS:
        raise Refused(f"kind must be one of {', '.join(densities.KINDS)}.")
    return _while_reading(name, lambda: _file(identity, name, task_id=task_id, file=kind))


@router.get("/api/projects/{name}/tasks/{task_id}/files/{kind}")
def api_project_task_file(
    name: ProjectName, task_id: int, kind: str, identity: Identity = Depends(current_identity),
):
    """The .out of a successful optimisation or singlepoint, or the optimised .xyz, from its latest successful job."""
    if kind not in ("out", "xyz"):
        raise Refused("kind must be one of out, xyz.")
    return _while_reading(name, lambda: _file(identity, name, task_id=task_id, file=kind))


def _file(identity: Identity, name: str, **target) -> Response:
    try:
        found = service.results(identity, name, "file", **target)
    except densities.CubeBusy:
        raise
    except densities.CubeError as exc:
        return JSONResponse(status_code=500, content={"detail": str(exc)})
    return _ReadResponse(found["path"], media_type="text/plain", filename=found["filename"])


class _ReadResponse(FileResponse):
    """A file from a job folder; ends its read once sent or abandoned (see :func:`_while_reading`)."""

    release: Optional[Callable[[], None]] = None

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            if self.release is not None:
                self.release()


def _while_reading(name: str, read: Callable[[], Response]) -> Response:
    """Run *read* as a read the project's archive waits for; 409 while the archive runs."""
    project_jobs.begin_read(name)
    try:
        response = read()
    except BaseException:
        project_jobs.end_read(name)
        raise
    if isinstance(response, _ReadResponse):
        response.release = lambda: project_jobs.end_read(name)
    else:
        project_jobs.end_read(name)
    return response


@router.get("/api/projects/{name}/state-analysis")
def api_project_state_analysis(name: ProjectName, identity: Identity = Depends(current_identity)):
    """Per-molecule triplet energies, redox potentials vs SCE in MeCN and Marcus reorganisation energies,
    for both conformer-selection modes (``autodft.analysis.state_analysis``, shared with the exports)."""
    return service.results(identity, name, "state_analysis")


@router.get("/api/projects/{name}/methods")
def api_project_methods(name: ProjectName, identity: Identity = Depends(current_identity)):
    """What a project ran with: headers, settings and their sources, cutoffs,
    the ORCA input of every job type, and the current pipeline config."""
    return service.results(identity, name, "methods")


@router.post("/api/projects/{name}/state-analysis/export")
def api_project_state_analysis_export(
    name: ProjectName, identity: Identity = Depends(current_identity),
):
    """Start building the state-analysis XLSX as a background job.

    Sheets: Summary, Lowest Energy, RMSD Matched, Conformers. Energies in
    Hartree (Eh); redox potentials in V vs SCE. Re-parsing every molecule's
    ORCA outputs takes seconds-to-minutes on a large project, so it runs off
    the request like the other exports: returns **202** with the job, then
    poll ``GET /api/projects/{name}/jobs`` and download via
    ``GET /api/jobs/{id}/download``. Works on archived projects too (the
    workbook is rebuilt from the frozen archive CSV).
    """
    return _started(name, service.export(identity, name, "xlsx"))


@router.get("/api/projects/{name}/photophysics")
def api_project_photophysics(
    name: ProjectName, molecule_id: Optional[int] = None, identity: Identity = Depends(current_identity),
):
    """UV/Vis, IR and NMR for every molecule submitted with those categories.

    Without ``molecule_id``: one summary per molecule (counts, weighting,
    strongest band). With it: that molecule's sticks and Boltzmann weights
    (298.15 K); the dashboard broadens them.
    """
    return service.results(identity, name, "photophysics", molecule_id=molecule_id)


class ArchiveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # The qualified project name, typed back as for a wipe.
    confirm: str = ""
    all_conformers: bool = False
    keep_gbw: bool = False


@router.post("/api/projects/{name}/archive")
def api_project_archive(
    name: ProjectName, body: ArchiveRequest, identity: Identity = Depends(current_identity),
):
    """Start "Export and Delete" of one project as a background job.

    Writes the export tree into ``<export_data>/<name>/`` (summary files
    and ``molecules/``; see ``PipelineExtractor.export_tree``), then deletes
    every ``<comp_data>/mol_<id>/`` belonging to the project and flips
    ``Molecule.archived = True`` on every row.

    The work runs on a background thread so it survives the browser closing;
    poll ``GET /api/projects/{name}/jobs`` for progress. Returns **202** with
    the created job.

    Refuses with 4xx when:
    * ``confirm`` is not the project name exactly (400)
    * the project is ``"default"`` (protected — never archivable)
    * the project doesn't exist (404)
    * the project is already archived (409)
    * the project already has a background job in flight (409)

    The job fails, touching nothing, while an NMR molecule's reference is
    still pending -- the frozen shift would stay null forever.
    """
    return _started(name, service.export(identity, name, archive=True, confirm=body.confirm,
                                         all_conformers=body.all_conformers, keep_gbw=body.keep_gbw))


@router.post("/api/projects/{name}/export")
def api_project_export(
    name: ProjectName,
    format: str = Query("csv"),
    all_conformers: bool = Query(False),
    keep_gbw: bool = Query(False),
    identity: Identity = Depends(current_identity),
):
    """Start an export for one project as a background job.

    Writes into ``<export_data>/<name>/``. Format: ``files`` -> the export
    tree ("Export Project": summary files plus ``molecules/``, replacing a
    previous one; ``keep_gbw`` adds singlepoint ``.gbw`` files); ``csv`` ->
    ``<name>.csv``; ``json`` -> ``<name>.json`` (``<name>_all_conformers.*`` with
    ``all_conformers``); ``xlsx`` -> the
    state-analysis workbook.

    The work runs on a background thread so it survives the browser closing;
    poll ``GET /api/projects/{name}/jobs`` and download the result via
    ``GET /api/jobs/{id}/download``. Returns **202** with the created job.

    ``csv`` / ``json`` / ``files`` need the on-disk ORCA outputs, so an
    archived project is refused (409); ``xlsx`` is built from the frozen
    archive CSV and is allowed. ``photophysics`` -> the photophysics workbook
    plus JSON, allowed for archived projects (served from the frozen
    payload). ``reactivity`` -> the reactivity workbook plus JSON, refused
    for archived projects like ``csv``. A project with a job already in
    flight is refused (409).
    """
    return _started(name, service.export(identity, name, format, all_conformers=all_conformers, keep_gbw=keep_gbw))


def _started(name: str, job: dict) -> JSONResponse:
    return JSONResponse(status_code=202, content={"project": name, "job": job})


@router.get("/api/projects/{name}/jobs")
def api_project_jobs(name: ProjectName, identity: Identity = Depends(current_identity)):
    """Recent background jobs for one project, newest first.

    ``active`` is the job currently running (or null). Used by the dashboard
    to disable the project's controls and poll progress while one runs.
    """
    jobs = service.search(identity, "operations", project=name, limit=None)["items"]
    active = next((j for j in jobs if j["status"] == "running"), None)
    return {"project": name, "active": active, "jobs": jobs}


@router.get("/api/jobs/{job_id}")
def api_job_detail(job_id: int, identity: Identity = Depends(current_identity)):
    """One background job, scoped to a caller who may see its project."""
    return service.status(identity, operation_id=job_id)


@router.get("/api/jobs/{job_id}/download")
def api_job_download(job_id: int, identity: Identity = Depends(current_identity)):
    """Stream the file a finished export produced; a ``files`` export's tree as one zip. An archive answers 400."""
    job = service.status(identity, operation_id=job_id)
    found = service.results(identity, job["qualified_name"], "file", operation_id=job_id)
    if found.get("tree"):
        return StreamingResponse(_zipped(Path(found["path"])), media_type="application/zip",
                                 headers={"Content-Disposition": f'attachment; filename="{found["filename"]}"'})
    return FileResponse(found["path"], filename=found["filename"])


class _Sink(io.RawIOBase):
    """An unseekable stream that keeps what was written until drained."""

    def __init__(self):
        self.chunks, self.position = [], 0

    def writable(self) -> bool:
        return True

    def write(self, data) -> int:
        self.chunks.append(bytes(data))
        self.position += len(data)
        return len(data)

    def tell(self) -> int:
        return self.position

    def drain(self) -> bytes:
        out = b"".join(self.chunks)
        self.chunks.clear()
        return out


def _zipped(root: Path, chunk: int = 1 << 20) -> Iterator[bytes]:
    """*root*'s files as a zip under ``<root name>/``, streamed a chunk at a time."""
    sink = _Sink()
    with zipfile.ZipFile(sink, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            with path.open("rb") as source, archive.open(str(path.relative_to(root.parent)), "w",
                                                          force_zip64=True) as target:
                while data := source.read(chunk):
                    target.write(data)
                    yield sink.drain()
            yield sink.drain()
    yield sink.drain()
