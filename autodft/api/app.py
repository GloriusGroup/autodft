"""FastAPI application factory for the AutoDFT dashboard."""

from __future__ import annotations

import logging
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from autodft import __version__
from autodft.api.routes import public_router, router
from autodft.config import Settings, get_active_settings, set_active_settings
from autodft.refusals import Refused, clip, id_overflow

logger = logging.getLogger(__name__)

_SESSION_CHECK_FAILED_HTML = (
    "<!DOCTYPE html><title>AutoDFT unavailable</title>"
    "<p>Could not check your session. Reload the page in a moment.</p>"
)


# Reachable without a session: the sign-in flow, and the dashboard's CSS/JS.
_PUBLIC_PATHS = frozenset({"/login", "/logout"})
_PUBLIC_PREFIX = "/static/"

# Answered as API calls: JSON refusals, never a redirect to /login.
_API_PREFIX = "/api/"

# Methods that change nothing; any other cookie-authenticated request must carry this header.
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
CSRF_HEADER = "X-Requested-With"


def _refusal(exc: Refused) -> JSONResponse:
    return JSONResponse(status_code=exc.status, content=exc.body())


def _clipped(value):
    """*value* with every string cut as a refusal's detail is."""
    if isinstance(value, str):
        return clip(value)
    if isinstance(value, dict):
        return {k: _clipped(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clipped(v) for v in value]
    return value


def create_app(settings: Settings) -> FastAPI:
    """The dashboard app over *settings*, which it registers and binds the database engine to."""
    set_active_settings(settings)
    # Routes and the auth middleware open sessions with a bare get_session(), through the engine singleton.
    from autodft.db import get_engine

    get_engine(settings)

    # Bind the signing key now rather than on the first login, so a
    # data path that cannot be written announces itself at startup
    # instead of silently logging everyone out on the next restart.
    settings.session_secret()

    # With [api] mcp off, /mcp is a path like any other.
    mcp_routes, lifespan, mcp_path = [], None, None
    if settings.api.mcp:
        from autodft.api import mcp_server  # the mcp extra

        mcp_routes, lifespan = mcp_server.endpoint(settings.api.host)
        mcp_path = mcp_server.PATH

    def is_api(path: str) -> bool:
        return path.startswith(_API_PREFIX) or path == mcp_path

    app = FastAPI(
        title="AutoDFT Dashboard",
        version=__version__,
        description="Monitoring dashboard and REST API for the AutoDFT pipeline.",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------
    # Auth middleware. Gates the HTML dashboard, the /api/* endpoints and,
    # with [api] mcp, /mcp (an API key only). Public routes (/login, /logout) are exempt. Unauthenticated
    # API requests get HTTP 401 JSON; unauthenticated browser requests
    # get a 303 redirect to /login with the original path preserved.
    # ------------------------------------------------------------------

    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        path = request.url.path
        if path in _PUBLIC_PATHS or path.startswith(_PUBLIC_PREFIX):
            return await call_next(request)

        from autodft.api.identity import ADMIN_ONLY, has_key, resolve_identity
        from autodft.db import get_session

        # A browser page of another origin, as the MCP transport asks servers to refuse.
        origin = request.headers.get("origin")
        if path == mcp_path and origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
            return _refusal(Refused("Cross-origin requests to /mcp are refused.", 403))

        settings = get_active_settings()

        def _resolve():
            with get_session() as session:
                return resolve_identity(request, settings, session)

        try:
            # Off the event loop: a slow or locked database must stall
            # this request only, not the whole dashboard.
            identity = await run_in_threadpool(_resolve)
        except Exception:  # noqa: BLE001 - never let auth 500 the whole app
            # 401 is for bad credentials only: a lookup error must not sign the user out.
            logger.exception("Could not resolve the caller's identity")
            if is_api(path):
                return _refusal(Refused("Could not check your session; try again shortly.", 503))
            return HTMLResponse(status_code=503, content=_SESSION_CHECK_FAILED_HTML)

        # An MCP client sends its key on every request; a browser's cookie is no credential here.
        if path == mcp_path and not has_key(request):
            identity = None
        if identity is not None:
            # A page on another port of this host is same-site, so SameSite=Lax lets it post with the
            # cookie; a custom header it cannot send without a CORS preflight.
            if request.method not in _SAFE_METHODS and not has_key(request) and not request.headers.get(CSRF_HEADER):
                return _refusal(Refused(
                    f"Cookie-authenticated requests that change data need the {CSRF_HEADER} header.", 403))

            # Stashed here so handlers reach it through a dependency
            # instead of re-parsing headers.
            request.state.identity = identity

            # Coarse gate, deliberately duplicated with the per-route
            # checks. The destructive endpoints are the ones where a
            # missing check is unrecoverable, so they are refused at a
            # single choke point as well as at the handler.
            if path.startswith("/api/admin/") and not identity.is_admin:
                return _refusal(Refused(ADMIN_ONLY, 403))
            return await call_next(request)

        if path == mcp_path:
            return _refusal(Refused("Authentication required. Send your API key via the X-AutoDFT-API-Key "
                                    "header or Authorization: Bearer.", 401))
        if is_api(path):
            return _refusal(Refused("Authentication required. Send your API key via the X-AutoDFT-API-Key "
                                    "header, or sign in at /login first.", 401))
        return RedirectResponse(url=f"/login?next={quote(path)}", status_code=303)

    # Refusals render as {detail, code, ...} with their status.
    @app.exception_handler(Refused)
    async def _refused(request: Request, exc: Refused):
        return _refusal(exc)

    # FastAPI's own 422, with the echoed input cut.
    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content={"detail": _clipped(jsonable_encoder(exc.errors()))})

    @app.exception_handler(OverflowError)
    async def _overflow(request: Request, exc: OverflowError):
        if (refused := id_overflow(exc)) is None:
            raise exc
        return _refusal(refused)

    # ------------------------------------------------------------------
    # Global exception handler. Without this, any unhandled exception
    # from a route handler renders an HTML 500 page — which then breaks
    # every JSON.parse() call on the dashboard. With it, every uncaught
    # error becomes a JSON 500 the frontend can render gracefully.
    #
    # Special-cases the SQLite "file is not a database" that can fire
    # when the controller's cached engine outlives a manual DB wipe.
    # The hint tells the operator what to do (restart the controller).
    # ------------------------------------------------------------------

    @app.exception_handler(Exception)
    async def _all_uncaught(request: Request, exc: Exception):
        logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
        detail = f"{type(exc).__name__}: {exc}"
        hint = None
        if "file is not a database" in str(exc).lower():
            hint = (
                "The SQLite file the controller has cached has been "
                "replaced underneath it (most commonly by a manual DB "
                "reset). Restart the controller to pick up the new file."
            )
        body = {"detail": detail}
        if hint:
            body["hint"] = hint
        return JSONResponse(status_code=500, content=body)

    app.mount("/static", StaticFiles(directory=str(Path(__file__).resolve().parent / "static")), name="static")
    app.include_router(public_router)
    app.include_router(router)
    app.router.routes.extend(mcp_routes)
    return app
