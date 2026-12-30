"""Typed refusals: a request the library declines, with an HTTP status and a machine-readable code."""

from __future__ import annotations

from typing import Optional

# The code of a refusal that names none, by status.
CODES = {400: "invalid_request", 401: "unauthenticated", 403: "forbidden", 404: "not_found",
         409: "conflict", 503: "unavailable"}
# The longest detail a refusal echoes; past it, user input is cut.
MAX_DETAIL = 1000


def clip(text: str) -> str:
    """*text* cut after MAX_DETAIL characters."""
    return text if len(text) <= MAX_DETAIL else f"{text[:MAX_DETAIL]}… ({len(text) - MAX_DETAIL} more characters)"


class Refused(Exception):
    """Rendered as ``{"detail", "code", **extra}`` with HTTP ``status``; subclasses set their own defaults."""

    status = 400
    code: Optional[str] = None

    def __init__(self, detail: str, status: Optional[int] = None, code: Optional[str] = None, **extra):
        detail = clip(detail)
        super().__init__(detail)
        self.detail, self.extra = detail, extra
        self.status = status or self.status
        self.code = code or self.code or CODES.get(self.status, "refused")

    def body(self) -> dict:
        return {"detail": self.detail, "code": self.code, **self.extra}


def id_overflow(exc: BaseException) -> Optional[Refused]:
    """An id past SQLite's 64-bit range as the 404 it means, else None."""
    if isinstance(exc, OverflowError) and "SQLite INTEGER" in str(exc):
        return Refused("Not found: id out of range", 404)
    return None


def see(page: str) -> str:
    """A pointer to a docs page, e.g. ``guide/submitting.md#smiles-rules``."""
    return f"See docs/{page}."


def confirmation_mismatch(expected: str, got: Optional[str]) -> Refused:
    if got is None:
        return Refused(f"Confirmation required: send confirm {expected!r} to proceed. Nothing was deleted.",
                       code="confirmation_required")
    return Refused(f"Confirmation mismatch. Type exactly {expected!r} to proceed (received {got!r}). "
                   "Nothing was deleted.", code="confirmation_required")
