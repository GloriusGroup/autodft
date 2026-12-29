"""MoleculeState model -- a specific electronic state of a molecule (S0, T1, ox, red, ...)."""

import json
from typing import TYPE_CHECKING, Any, List, Optional

from sqlalchemy import case, func
from sqlalchemy.sql.elements import ColumnElement
from sqlmodel import Field, Relationship, SQLModel, col

if TYPE_CHECKING:
    from autodft.models.geometry import MoleculeGeometry
    from autodft.models.molecule import Molecule
    from autodft.models.task import ComputationTask


# How states list: ground, excited, then ions; others after, by name.
STATE_ORDER = {"S0": 0, "S1": 1, "T1": 2, "T1_esd": 3, "ox": 4, "red": 5}


def state_order(state: "MoleculeState") -> tuple[int, str]:
    return (STATE_ORDER.get(state.description, 99), state.description)


class MoleculeState(SQLModel, table=True):
    __tablename__ = "molecule_states"

    id: Optional[int] = Field(default=None, primary_key=True)
    molecule_id: int = Field(foreign_key="molecules.id", index=True)
    description: str  # S0, S1, T1, ox, red
    multiplicity: int
    charge: int
    metadata_json: Optional[str] = None

    confsearch_header_id: Optional[int] = Field(default=None, foreign_key="computation_headers.id")
    optimization_header_id: Optional[int] = Field(default=None, foreign_key="computation_headers.id")
    singlepoint_header_id: Optional[int] = Field(default=None, foreign_key="computation_headers.id")

    # relationships
    molecule: Optional["Molecule"] = Relationship(back_populates="states")
    geometries: List["MoleculeGeometry"] = Relationship(back_populates="state")
    tasks: List["ComputationTask"] = Relationship(back_populates="state")


def state_metadata(state: Optional[MoleculeState]) -> dict:
    """*state*'s ``metadata_json`` as a dict; empty without one."""
    return json.loads(state.metadata_json) if state is not None and state.metadata_json else {}


def metadata_value(key: str) -> ColumnElement[Any]:
    """SQL: the value under *key* in a state's ``metadata_json`` (NULL when absent or not JSON)."""
    meta = col(MoleculeState.metadata_json)
    return case((func.json_valid(meta), func.json_extract(meta, f"$.{key}")))
