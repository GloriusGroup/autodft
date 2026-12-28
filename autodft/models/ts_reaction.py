"""TsReaction model -- one transition-state reaction, hosted by a `kind = 'ts'` molecule."""

from datetime import datetime, timezone
from typing import Optional

from sqlmodel import Field, SQLModel

STAGES = ("mapping", "endpoints", "neb", "ts_opt", "irc", "confsearch", "conf_opt",
          "singlepoint", "irc_lowest", "done")
STATUSES = ("created", "running", "successful", "failed")
LIVE = ("created", "running")


class TsReaction(SQLModel, table=True):
    __tablename__ = "ts_reactions"

    id: Optional[int] = Field(default=None, primary_key=True)
    project_name: str = Field(index=True)
    host_molecule_id: int = Field(foreign_key="molecules.id", index=True)
    # JSON lists of 1-2 state ids; repeats allowed.
    reactant_state_ids: str
    product_state_ids: str
    charge: int = 0
    multiplicity: int = 1
    spin_sets_json: Optional[str] = None
    mapping_json: Optional[str] = None
    active_bonds_json: Optional[str] = None
    orca_version: str
    neb_level: str = "gxtb"
    stage: str = "mapping"
    status: str = "created"
    # "connects other species" and the like; not a stage of its own.
    flag: Optional[str] = None
    error: Optional[str] = None
    options_json: Optional[str] = None
    results_json: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
