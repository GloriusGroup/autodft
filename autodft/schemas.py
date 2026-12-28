"""The five view models every interface returns: Submission, Molecule, Task, Result and Operation.

A view over the tables, not a second model of them; ``project`` is always ``owner/project``.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from autodft.api.submission import SubmitBatchRequest
from autodft.models import ProjectJobKind, ProjectJobStatus, TaskStatus, TaskType


class ReactionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reactants: list[int] = Field(min_length=1, max_length=2)
    products: list[int] = Field(min_length=1, max_length=2)
    multiplicity: Optional[int] = None
    mapped_smiles: Optional[str] = Field(default=None, max_length=2000)


class Submission(SubmitBatchRequest):
    """Molecules (``smiles`` or ``smiles_list``), an Extend of existing ones, or TS reactions."""

    extend: bool = False
    reactions: list[ReactionSpec] = Field(default_factory=list, max_length=200)


class State(BaseModel):
    """An electronic state; ``method`` = {header_ids, advanced, orca_version}, ``progress`` = the reconcilers' markers."""

    id: int
    label: str
    charge: int
    multiplicity: int
    method: dict
    request: dict
    progress: dict
    counts: dict[str, int]


class Molecule(BaseModel):
    id: int
    smiles: str
    project: str
    kind: Literal["species", "ts"]
    archived: bool
    priority: int
    created_at: datetime
    states: list[State]


class Job(BaseModel):
    id: int
    attempt: int
    slurm_jobid: Optional[int]
    slurm_status: Optional[str]
    success: Optional[bool]
    failed_checks: list[str]
    fail_reason: Optional[str]
    retry_actions: list[dict] = []
    orca_version: Optional[str]
    path: Optional[str]
    started: Optional[datetime]
    ended: Optional[datetime]
    # False for the attempts of a run before the last rerun.
    counts: bool


class Task(BaseModel):
    id: int
    molecule_id: int
    state_id: int
    type: TaskType
    status: TaskStatus
    depends_on: Optional[int]
    input_geometry_id: Optional[int]
    output_geometry_id: Optional[int]
    created_at: Optional[datetime] = None
    # An optimisation's broken-bond check, when judged since it existed.
    connectivity: Optional[dict] = None
    jobs: list[Job]


class Result(BaseModel):
    """The parsed observables of one successful job."""

    task_id: int
    job_id: int
    parser_version: int
    orca_version: Optional[str]
    energy_eh: Optional[float]
    g_minus_e_el_eh: Optional[float]
    observables: dict
    # Why exports leave an optimisation's conformer out (imaginary mode, unchecked), else None.
    exclusion: Optional[str]
    retry_actions: list[dict] = []


class Operation(BaseModel):
    """A background project operation, as ``project_jobs.serialize`` gives it."""

    id: Optional[int]
    project: str = Field(validation_alias=AliasChoices("project", "qualified_name"))
    kind: ProjectJobKind
    status: ProjectJobStatus
    params: dict
    result: Optional[dict]
    error: Optional[str]
    created_at: datetime
    started_at: Optional[datetime]
    finished_at: Optional[datetime]
