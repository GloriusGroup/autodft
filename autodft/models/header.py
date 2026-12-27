"""ComputationHeader model -- stores ORCA input header templates."""

from typing import Optional

from sqlmodel import Field, SQLModel, select


class ComputationHeader(SQLModel, table=True):
    __tablename__ = "computation_headers"

    id: Optional[int] = Field(default=None, primary_key=True)
    # The raw ! / % / GOAT / etc. block that gets injected verbatim above
    # the geometry section of an ORCA input file.
    header_text: str
    # Free-form description shown in the dashboard dropdowns next to the
    # technical label, e.g. "B3LYP/def2-SVP geometry opt, light grid".
    description: Optional[str] = None
    # Which dropdown slot this header is intended for.
    # One of: "confsearch", "optimization", "singlepoint", or None.
    # The dashboard's submission dropdowns filter strictly on this — a
    # header with kind=None won't appear in any dropdown (but stays in
    # the manager view so existing tasks keep their historical pointer).
    kind: Optional[str] = Field(default=None, index=True)
    validated: bool = Field(default=False)
    # Who created this header. Everyone may use every header; only admin
    # creates, edits or deletes one, and an edit of a header in use is
    # saved as a copy. NULL means the seeded defaults and anything
    # predating accounts; the migration assigns those to admin.
    owner_id: Optional[int] = Field(default=None, foreign_key="users.id", index=True)
    # Soft-delete flag. Deleted headers are hidden from listings and
    # dropdowns but stay in the table so historical tasks/states keep
    # their FK references intact.
    deleted: bool = Field(default=False, index=True)


def header_ids_for(session, texts: tuple) -> Optional[tuple]:
    """The ids of the header *texts* (None for an empty one); None when a text has no header row."""
    ids = tuple(session.exec(select(ComputationHeader.id).where(ComputationHeader.header_text == text)).first()
                if text else None for text in texts)
    return None if any(text and hid is None for text, hid in zip(texts, ids)) else ids
