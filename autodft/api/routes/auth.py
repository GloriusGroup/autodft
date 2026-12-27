"""Sign-in, sign-out, the dashboard page and whoami."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, Form, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from autodft import accounts
from autodft.api.auth import COOKIE_NAME, issue_token
from autodft.api.identity import Identity, current_identity
from autodft.api.routes.common import templates
from autodft.config import get_active_settings
from autodft.db import get_session

router = APIRouter()
# Reachable without a session: the auth middleware exempts these paths.
public_router = APIRouter()


@public_router.get("/login", response_class=HTMLResponse)
def login_page(request: Request, next: Optional[str] = Query("/"), error: Optional[str] = None):
    """Render the login form."""
    return templates.TemplateResponse(
        request=request, name="login.html",
        context={"next": next or "/", "error": error},
    )


@public_router.post("/login")
def login_submit(request: Request,
                 password: str = Form(...),
                 username: str = Form(""),
                 next: str = Form("/")):
    """Sign in with a username and that account's API key.

    The key is the only credential; the browser exchanges it here for a
    session cookie so it is not re-sent on every request. Admin included
    — an operator who loses the admin key rotates it with
    ``autodft admin rotate-key``, which needs the machine, not a secret.
    """
    settings = get_active_settings()
    username = (username or "").strip().lower()

    resolved: Optional[str] = None
    fingerprint = ""
    if username:
        with get_session() as session:
            user = accounts.resolve_api_key(session, password)
            if user is not None and user.username == username:
                resolved = user.username
                fingerprint = accounts.key_fingerprint(user, settings.session_secret())

    if resolved is None:
        # One message for every failure: distinguishing "no such user"
        # from "wrong key" would turn the form into a username oracle.
        # Status stays 200 so the browser keeps the URL stable.
        return templates.TemplateResponse(
            request=request, name="login.html",
            context={"next": next, "error": "Incorrect username or key."},
            status_code=200,
        )

    token = issue_token(
        settings.session_secret(),
        settings.security.session_lifetime_seconds,
        resolved,
        fingerprint,
    )
    # Sanitise the redirect target — only allow same-origin paths so a
    # malicious ?next= can't bounce users off-site.
    target = next if next.startswith("/") and not next.startswith("//") else "/"
    resp = RedirectResponse(url=target, status_code=303)
    resp.set_cookie(
        COOKIE_NAME, token,
        max_age=settings.security.session_lifetime_seconds,
        httponly=True,
        samesite="lax",
        # Only over HTTPS: on the plain-HTTP LAN a secure cookie would never come back.
        secure=request.url.scheme == "https",
        path="/",
    )
    return resp


@public_router.get("/logout")
def logout(request: Request):
    """Clear the session cookie and redirect to the login page."""
    resp = RedirectResponse(url="/login", status_code=303)
    resp.delete_cookie(COOKIE_NAME, path="/")
    return resp


_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def _static_version() -> str:
    """The newest static file's mtime: a changed script gets a new URL, so no browser runs a cached one."""
    return str(max(int(p.stat().st_mtime) for p in _STATIC_DIR.iterdir()))


@router.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    """Render the single-page HTML dashboard."""
    return templates.TemplateResponse(
        request=request, name="dashboard.html", context={"static_version": _static_version()},
    )


@router.get("/api/whoami")
def api_whoami(identity: Identity = Depends(current_identity)):
    """The caller, and what they own.

    The dashboard uses this to decide what to render: a user has no admin
    section, no other people's projects, and a locked author field.
    """
    with get_session() as session:
        user = accounts.get_user_by_username(session, identity.username)
        # What the caller *owns*, which is not the same as what they can
        # see: admin sees everything, and reporting that as ownership made
        # its own projects vanish from this list.
        owned = [] if user is None else accounts.projects_owned_by(session, user)
        names = sorted(p.name for p in owned)
    return {
        "username": identity.username,
        "is_admin": identity.is_admin,
        # Bare names: the owner is the caller, so the prefix is noise here.
        "projects": names,
    }
