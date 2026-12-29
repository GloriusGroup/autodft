"""Start the AutoDFT pipeline worker."""

from __future__ import annotations

import logging
import threading

import typer
from rich.console import Console

from autodft.cli.options import loaded_settings, required_config_option

logger = logging.getLogger(__name__)
console = Console()


def _log_to_file(settings) -> None:
    """Also log to <data_path>/logs/controller.log (10 MB x 5), which outlives the screen scrollback."""
    from logging.handlers import RotatingFileHandler

    log_dir = settings.data_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(log_dir / "controller.log", maxBytes=10_000_000, backupCount=5)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S",
    ))
    logging.getLogger().addHandler(handler)


def run(
    config: str = required_config_option(),
    scheduler: str = typer.Option("slurm", "--scheduler", help="Scheduler backend: slurm or local"),
    once: bool = typer.Option(False, "--once", help="Run a single pipeline tick then exit"),
) -> None:
    """Start the pipeline worker loop. Refused while <data_path>/controller.lock names a live controller."""
    from autodft import controller_lock
    from autodft.config import set_active_settings

    settings = loaded_settings(config)
    set_active_settings(settings)
    if settings.api.enabled and not _webapp_installed():
        console.print("[red]Not starting:[/red] the dashboard ([api] enabled) needs the webapp extra: "
                      "install autodft[webapp], or set [api] enabled = false.")
        raise typer.Exit(code=1)
    if settings.api.enabled and settings.api.mcp and not _mcp_installed():
        console.print("[red]Not starting:[/red] [api] mcp needs the mcp extra: install autodft[mcp], "
                      "or set [api] mcp = false.")
        raise typer.Exit(code=1)
    try:
        lock = controller_lock.acquire(settings)
    except controller_lock.LockHeld as exc:
        console.print(f"[red]Not starting:[/red] {exc}")
        raise typer.Exit(code=1)
    try:
        _run(settings, scheduler, once)
    finally:
        controller_lock.release(lock)


def _webapp_installed() -> bool:
    """Whether the webapp extra's modules import."""
    from importlib.util import find_spec

    try:
        multipart = find_spec("python_multipart") is not None or find_spec("multipart") is not None
        return multipart and all(find_spec(name) is not None for name in ("fastapi", "uvicorn"))
    except ImportError:
        return False


def _mcp_installed() -> bool:
    """Whether the mcp extra's SDK (2.x, with MCPServer) imports."""
    from importlib.util import find_spec

    try:
        return find_spec("mcp.server.mcpserver") is not None
    except ImportError:  # ModuleNotFoundError too: find_spec imports the parent packages
        return False


def _run(settings, scheduler: str, once: bool) -> None:  # noqa: ANN001
    """The worker loop, under the controller lock."""
    _log_to_file(settings)

    # Select scheduler backend
    if scheduler == "local":
        from autodft.engine.scheduler import LocalScheduler
        sched = LocalScheduler()
        console.print("[cyan]Using local scheduler (testing mode)[/cyan]")
    elif scheduler == "slurm":
        from autodft.engine.scheduler import SlurmScheduler
        sched = SlurmScheduler(
            partition=settings.slurm.partition,
            nice=settings.slurm.nice,
        )
        console.print("[cyan]Using SLURM scheduler[/cyan]")
    else:
        console.print(f"[red]Unknown scheduler:[/red] {scheduler}")
        raise typer.Exit(code=1)

    # The QM engine checks job outputs.
    from autodft.qm.orca.parser import OrcaParser
    qm_engine = OrcaParser()

    # Initialize the database
    from autodft.db import init_db
    init_db(settings)

    # A project archive/export runs on a background thread in this process. A
    # restart orphans any that were in flight; fail them (and unblock their
    # projects) rather than leaving the rows wedged in `running` forever.
    from autodft.api.project_jobs import reconcile_orphaned_jobs
    reconcile_orphaned_jobs(settings)

    # After the reconcile, so a killed archive's row no longer blocks its leftovers.
    from autodft.api.admin_ops import clean_up_at_start
    clean_up_at_start(settings)

    # Optionally start the FastAPI dashboard in a background thread
    if settings.api.enabled:
        _start_api_server(settings)

    from autodft.engine.pipeline import PipelineWorker

    worker = PipelineWorker(settings=settings, scheduler=sched, qm_engine=qm_engine)

    if once:
        console.print("[cyan]Running single pipeline tick...[/cyan]")
        worker.tick()
        console.print("[green]Tick complete.[/green]")
    else:
        console.print(
            f"[cyan]Starting pipeline worker (interval={settings.pipeline.loop_interval_seconds}s)...[/cyan]"
        )
        console.print("Press Ctrl+C to stop.")
        try:
            worker.run_forever()
        except KeyboardInterrupt:
            pass
        console.print("\n[yellow]Shutting down...[/yellow]")
        logger.info("Pipeline worker stopped by user")


def _start_api_server(settings) -> None:  # noqa: ANN001
    """Launch the FastAPI dashboard in a daemon thread."""
    try:
        import uvicorn

        from autodft.api.app import create_app

        api_app = create_app(settings)

        def _serve() -> None:
            uvicorn.run(
                api_app,
                host=settings.api.host,
                port=settings.api.port,
                log_level="warning",
            )

        thread = threading.Thread(target=_serve, daemon=True)
        thread.start()
        console.print(
            f"[cyan]API dashboard started at http://{settings.api.host}:{settings.api.port}[/cyan]"
        )
    except Exception:
        logger.exception("Failed to start API dashboard")
