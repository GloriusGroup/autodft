"""MoleculeGeometry model -- an XYZ geometry for a given state."""

from typing import TYPE_CHECKING, Optional

from sqlmodel import Field, Relationship, SQLModel

if TYPE_CHECKING:
    from autodft.models.state import MoleculeState


class MoleculeGeometry(SQLModel, table=True):
    __tablename__ = "molecule_geometries"

    id: Optional[int] = Field(default=None, primary_key=True)
    state_id: int = Field(foreign_key="molecule_states.id", index=True)
    xyz_data: str
    # Absolute Eh of an optimised geometry; GOAT conformers keep theirs in relative_energy.
    energy: Optional[float] = None
    origin_task_id: Optional[int] = Field(default=None, foreign_key="computation_tasks.id")
    label: Optional[str] = None
    # GOAT's degeneracy of a conformer; None (older rows, non-GOAT geometries) counts as 1.
    degeneracy: Optional[int] = None
    # GOAT's kcal/mol above the ensemble minimum, for conformers (older rows hold it in energy).
    relative_energy: Optional[float] = None

    # relationships
    state: Optional["MoleculeState"] = Relationship(back_populates="geometries")
