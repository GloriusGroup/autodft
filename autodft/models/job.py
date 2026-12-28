"""ComputationJob model -- a single SLURM submission attempt for a task."""

from datetime import datetime
from typing import TYPE_CHECKING, Optional

from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from autodft.models.task import ComputationTask

# fail_reason of the job an archive leaves on each task it closes.
ARCHIVED_FAIL_REASON = "project archived"


class ComputationJob(SQLModel, table=True):
    __tablename__ = "computation_jobs"

    id: Optional[int] = Field(default=None, primary_key=True)
    task_id: int = Field(foreign_key="computation_tasks.id", index=True)
    attempt: int = Field(default=1)
    job_path: Optional[str] = None
    slurm_jobid: Optional[int] = None
    slurm_status: Optional[str] = None
    success: Optional[bool] = None
    fail_reason: Optional[str] = None
    time_start: Optional[datetime] = None
    time_end: Optional[datetime] = None
    # The ORCA release that wrote output.out ("Program Version"), e.g. "7.0.0".
    orca_version: Optional[str] = None
    # JSON list of what the retry strategies changed in this attempt's files; NULL when never retried.
    retry_actions: Optional[str] = None

    # relationships
    task: Optional["ComputationTask"] = Relationship(back_populates="jobs")
