"""CalculationEntrypoint model -- the user-facing submission queue."""

from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import case, func, literal_column
from sqlalchemy.sql.elements import ColumnElement
from sqlmodel import Field, SQLModel, col


class CalculationEntrypoint(SQLModel, table=True):
    __tablename__ = "calculation_entrypoints"

    id: Optional[int] = Field(default=None, primary_key=True)
    smiles: str
    request_metadata: str  # JSON string
    priority: int = Field(default=10)
    header_confsearch: Optional[str] = None
    header_optimization: Optional[str] = None
    header_singlepoint: Optional[str] = None
    time_created: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    time_started: Optional[datetime] = None
    # If processing the entrypoint raised before any task could be created
    # (typically: SMILES couldn't be turned into a 3-D geometry), the
    # exception message is stored here. Surface via the dashboard and the
    # API so the user can fix the SMILES and resubmit instead of having
    # the controller silently retry forever.
    processing_error: Optional[str] = None


# Indexed by db.py; a query must spell it exactly so (the path a literal, not a parameter) to use the index.
PROJECT_EXPRESSION = ("CASE WHEN json_valid(request_metadata) "
                      "THEN json_extract(request_metadata, '$.project_name') END")


def entry_project_column() -> ColumnElement[Any]:
    """SQL: an entrypoint's ``project_name`` in its metadata (NULL when absent or not JSON)."""
    meta = col(CalculationEntrypoint.request_metadata)
    return case((func.json_valid(meta), func.json_extract(meta, literal_column("'$.project_name'"))))
