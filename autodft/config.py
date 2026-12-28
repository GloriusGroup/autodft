"""TOML-based configuration; config/default.toml lists every key at these dataclass defaults.

The storage layout is anchored on a single ``data_path``::

    <data_path>/
        autodft.db          # SQLite database (unless ``database.url`` is set)
        comp_data/          # per-molecule SLURM working directories
        export_data/        # CSV / JSON / file exports

``database.url`` and the individual sub-paths (``comp_data_path``,
``export_data_path``) can still be overridden explicitly in the TOML or
via environment variables.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Optional, Union, get_args, get_origin, get_type_hints

logger = logging.getLogger(__name__)

if sys.version_info >= (3, 11):
    import tomllib
else:
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib  # type: ignore[no-redef]

_DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "default.toml"
# The CLI's --config when none is given: the checkout's own, whatever the cwd.
REPO_CONFIG = Path(__file__).resolve().parent.parent / "config" / "reaction.toml"

# ---------------------------------------------------------------------------
# Nested config dataclasses
# ---------------------------------------------------------------------------

@dataclass
class DatabaseConfig:
    # If left as None, the URL is derived from ``storage.data_path``.
    url: Optional[str] = None


@dataclass
class StorageConfig:
    # Single root directory holding DB, comp_data/, export_data/.
    data_path: str = "/data/autodft"
    # Explicit overrides; computed from ``data_path`` when None.
    comp_data_path: Optional[str] = None
    export_data_path: Optional[str] = None


@dataclass
class StageConfig:
    time_limit: str = "1-00:00:00"
    default_nprocs: int = 16
    # %maxcore (MB) of a job whose header sets none; raised only on a memory failure.
    default_mem_per_core: int = 1000
    # Read from [pipeline.optimization] only: the MaxIter and imaginary-mode retries.
    max_iter: int = 1000
    displacement: float = 0.1


@dataclass
class RetryConfig:
    increased_time_limit: str = "4-00:00:00"
    increased_nprocs: int = 24
    # %maxcore (MB) a memory-failure retry targets, clamped to MAX_MAXCORE_MB (2500);
    # a job already as high gets 1.5x its own. Other retries keep the job's %maxcore.
    increased_mem_per_core: int = 2500
    # Ceiling on an escalated job's --mem (MB); 0 = MAX_JOB_MEM_MB (400 GB). Set it to
    # the largest node's memory: above it the rank count shrinks, never %maxcore.
    max_mem_per_job_mb: int = 0


@dataclass
class PipelineConfig:
    max_simultaneous_entrypoints: int = 40
    # SLURM queue slots granted per unit of entrypoint priority: a molecule
    # of priority p may hold up to p * queue_slots_per_priority of its jobs
    # in the queue at once. This is the only throttle on submission.
    queue_slots_per_priority: int = 10
    # Ceiling on jobs that exist in the database but have not been submitted
    # yet. Entrypoint expansion pauses above this, so the entrypoint table --
    # not the job table -- absorbs an arbitrarily large campaign. Expansion
    # deliberately does NOT consult squeue: the submission throttle keeps the
    # queue short by design, so gating expansion on queue length either never
    # fired or (when squeue was slow) stalled the whole campaign.
    max_unsubmitted_jobs: int = 500
    loop_interval_seconds: int = 30
    max_attempts: int = 3
    # Failure circuit breaker, per project owner. max_attempts bounds retries
    # per task, but nothing bounded the campaign: a systematic error would fail
    # every molecule in turn, each burning its full escalated retry budget.
    # When more than `failure_breaker_ratio` of an owner's last
    # `failure_breaker_window` judged tasks failed, that owner's new job
    # creation and submission stop until an operator resets it from the
    # dashboard; other owners carry on.
    failure_breaker_enabled: bool = True
    failure_breaker_ratio: float = 0.9
    failure_breaker_window: int = 100
    failure_breaker_min_samples: int = 100
    # What actually bounds one tick: wall clock, not a job count. Submission
    # must not run so long that status polling and job creation are starved,
    # so it yields after this many seconds and resumes on the next tick.
    max_submission_seconds_per_tick: float = 30.0
    confsearch: StageConfig = field(default_factory=StageConfig)
    optimization: StageConfig = field(default_factory=StageConfig)
    singlepoint: StageConfig = field(default_factory=StageConfig)
    # S1 optimisations: TDDFT gradients plus (often numerical) excited-state
    # Hessians take far longer than a ground-state optimisation.
    excited_optimization: StageConfig = field(
        default_factory=lambda: StageConfig(time_limit="10-00:00:00"))
    # FC ESD rate jobs: DELE and SOCME supplied, seconds on one core.
    esd: StageConfig = field(
        default_factory=lambda: StageConfig(time_limit="1-00:00:00", default_nprocs=1,
                                            default_mem_per_core=2000))
    # TDDFT ESD rate jobs (IC, fluorescence, phosphorescence, every HT job):
    # the singlepoint header's %pal; HT runs 3N-6+ displaced TDDFT singlepoints per sublevel.
    esd_tddft: StageConfig = field(default_factory=lambda: StageConfig(time_limit="10-00:00:00"))
    # Double-hybrid NMR (nmr_method "dh"): relaxed MP2 densities in pcSseg-3 take days for aromatics.
    nmr_dh: StageConfig = field(default_factory=lambda: StageConfig(time_limit="4-00:00:00"))
    # Transition-state endpoint optimisations and NEB-TS at g-xTB or GFN2-xTB.
    ts_xtb: StageConfig = field(
        default_factory=lambda: StageConfig(time_limit="1-00:00:00", default_nprocs=8,
                                            default_mem_per_core=1000))
    retry: RetryConfig = field(default_factory=RetryConfig)


@dataclass
class SlurmConfig:
    partition: str = "CPU"
    nice: int = 1000


@dataclass
class ApiConfig:
    enabled: bool = True
    host: str = "0.0.0.0"
    port: int = 8080


@dataclass
class SecurityConfig:
    # The key that SIGNS the session cookie. It is not a credential and
    # nobody types it: access is a username plus a personal API key, and
    # there is no shared password any more.
    #
    # Leave it unset. A random secret is then generated once and kept in
    # `<data_path>/.session_secret`, so sessions survive a restart and no
    # secret has to live in a config file that gets copied around. Set it
    # explicitly only to share sessions across several controllers.
    session_secret: Optional[str] = None
    # How long the session cookie stays valid, in seconds. Default: 7 days.
    session_lifetime_seconds: int = 7 * 24 * 3600


@dataclass
class OrcaConfig:
    # The ORCA executable per version ("6.1", "7.0"): an absolute path, or "orca"
    # if a module system puts it on PATH. States stored without a version run on 6.1.
    versions: dict[str, str] = field(default_factory=lambda: {"6.1": "orca", "7.0": "orca"})
    # The version a submission runs on unless it asks for another.
    default_version: str = "7.0"
    # Extra string passed as ORCA's second argument (e.g. MPI binding).
    # The old pipeline used "--bind-to none".
    extra_args: str = ""
    # Optional NBO executable; exported as NBOEXE when set.
    nbo_exe: Optional[str] = None
    # Optional script sourced before ORCA starts (e.g. an alternative Open MPI).
    mpi_env: str = ""
    # Per-job temp directory parent. "" disables the TMP_DIR copy-out
    # pattern and runs ORCA directly inside the job_path.
    tmp_dir: str = "/tmp"
    # Whether to copy the SCF wavefunction (``*.gbw``) back from the scratch
    # dir to the shared job directory. Off by default: nothing in the
    # pipeline reads it and there is no restart path, so on a large campaign
    # it is pure dead weight on the shared filesystem (~26% of it here).
    # Turn on only if you want the .gbw for manual restarts / re-analysis.
    keep_wavefunction: bool = False
    # Whether to copy the SCF electron density scratch files
    # (``*.densities``/``*.densitiesinfo``/``*.cube``) back. Off by default:
    # these are the single largest consumer of shared disk (~68% here) and
    # are never read by the pipeline. Turn on only if you need to re-plot
    # densities (which also needs keep_wavefunction).
    keep_densities: bool = False
    # Kill ORCA once nothing in its scratch dir has changed for this many
    # minutes (a hung MPI rank otherwise burns the full time limit); the job
    # fails as "Stalled" and is resubmitted unchanged. 0 disables.
    stall_minutes: int = 0
    # Copy output.out from scratch to the job dir this often while ORCA
    # runs, for progress and for a partial output after a kill. 0 disables.
    sync_output_minutes: int = 0


@dataclass
class AdvancedStage:
    """Method settings and resources of one stage; ``omit`` leaves a setting out."""
    nprocs: int = 8
    maxcore: int = 1500
    grid: str = "DEFGRID3"
    scf_convergence: str = "Tight"
    geom_convergence: str = "Normal"
    ri: str = "RIJCOSX"
    aux_basis: str = "def2/J"
    solvation: str = "CPCM"
    solvent: str = "MeCN"


@dataclass
class AdvancedConfig:
    confsearch: AdvancedStage = field(default_factory=lambda: AdvancedStage(nprocs=32, maxcore=500))
    optimization: AdvancedStage = field(default_factory=lambda: AdvancedStage(nprocs=12, maxcore=2000))
    singlepoint: AdvancedStage = field(default_factory=AdvancedStage)


@dataclass
class Settings:
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    slurm: SlurmConfig = field(default_factory=SlurmConfig)
    api: ApiConfig = field(default_factory=ApiConfig)
    orca: OrcaConfig = field(default_factory=OrcaConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    advanced: AdvancedConfig = field(default_factory=AdvancedConfig)

    # ------------------------------------------------------------------
    # Derived path helpers (used everywhere instead of touching the
    # raw config fields, so the data_path default applies uniformly).
    # ------------------------------------------------------------------

    @property
    def data_path(self) -> Path:
        return Path(self.storage.data_path).expanduser().resolve()

    @property
    def comp_data_path(self) -> Path:
        if self.storage.comp_data_path:
            return Path(self.storage.comp_data_path).expanduser().resolve()
        return self.data_path / "comp_data"

    @property
    def export_data_path(self) -> Path:
        if self.storage.export_data_path:
            return Path(self.storage.export_data_path).expanduser().resolve()
        return self.data_path / "export_data"

    @property
    def database_url(self) -> str:
        if self.database.url:
            return self.database.url
        return f"sqlite:///{self.data_path / 'autodft.db'}"

    def ensure_directories(self) -> None:
        """Create ``data_path``, ``comp_data``, and ``export_data`` if missing."""
        self.data_path.mkdir(parents=True, exist_ok=True)
        self.comp_data_path.mkdir(parents=True, exist_ok=True)
        self.export_data_path.mkdir(parents=True, exist_ok=True)

    def session_secret(self) -> str:
        """The key that signs session cookies.

        Configured value if there is one, otherwise a random secret
        persisted next to the database. Persisted rather than generated
        per process because a fresh key on every restart would log
        everyone out on every restart.
        """
        if self.security.session_secret:
            return self.security.session_secret
        return _persisted_secret(self.data_path / ".session_secret")


# ---------------------------------------------------------------------------
# Session secret
# ---------------------------------------------------------------------------

# Keyed by path: reading the file on every request would put a filesystem
# round-trip (on NFS, here) in front of every authenticated call.
_SECRET_CACHE: dict[str, str] = {}


def _persisted_secret(path: Path) -> str:
    """Read the secret at *path*, creating it on first use.

    Created with O_EXCL and mode 0600, so two controllers starting at once
    cannot end up with different secrets: the loser of the race reads what
    the winner wrote instead of overwriting it.
    """
    key = str(path)
    cached = _SECRET_CACHE.get(key)
    if cached is not None:
        return cached

    import os
    import secrets

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        secret = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        # An unwritable data path must not take the dashboard down. The
        # cost is that sessions do not survive this process.
        logger.warning(
            "Cannot persist the session secret at %s (%s); using a "
            "process-local one, so logins will not survive a restart.",
            path, exc,
        )
        secret = secrets.token_urlsafe(32)
    else:
        secret = secrets.token_urlsafe(32)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(secret)

    if not secret:
        # An empty file would key every HMAC with b"" — regenerate.
        secret = secrets.token_urlsafe(32)
        path.write_text(secret, encoding="utf-8")

    _SECRET_CACHE[key] = secret
    return secret


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def _merge(target: dict, source: dict) -> dict:
    """Deep-merge *source* into *target* (mutates target)."""
    for key, value in source.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge(target[key], value)
        else:
            target[key] = value
    return target


def _type_ok(value: Any, ft: Any) -> bool:
    """Whether a TOML *value* fits the field type *ft*."""
    if get_origin(ft) is dict:
        key_type, value_type = get_args(ft)
        return isinstance(value, dict) and all(
            _type_ok(k, key_type) and _type_ok(v, value_type) for k, v in value.items())
    if get_origin(ft) is Union:
        return any(_type_ok(value, arg) for arg in get_args(ft))
    if ft is type(None):
        return value is None
    if ft is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if ft is int:
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, ft)


def _type_name(ft: Any) -> str:
    if get_origin(ft) is dict:
        return f"a table of {_type_name(get_args(ft)[1])}"
    if get_origin(ft) is Union:
        return " or ".join(_type_name(arg) for arg in get_args(ft) if arg is not type(None))
    return "table" if is_dataclass(ft) else ft.__name__


# Keys a release removed, with what replaced them.
_REPLACED_KEYS = {
    "orca.path": ('orca.path was replaced by [orca.versions], one ORCA binary per version: move the path '
                  'there under its version, e.g. "6.1" = "/path/to/orca-6.1.1/orca", and set '
                  'orca.default_version'),
}


def _dict_to_dataclass(cls: type, data: dict[str, Any], prefix: str = "",
                       errors: Optional[list[str]] = None) -> Any:
    """Recursively convert a dict to a dataclass instance; raise ValueError naming every bad key."""
    top = errors is None
    errors = [] if errors is None else errors
    field_types = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if key not in field_types:
            errors.append(_REPLACED_KEYS.get(name, f"unknown key {name}"))
            continue
        ft = field_types[key]
        if is_dataclass(ft) and isinstance(value, dict):
            kwargs[key] = _dict_to_dataclass(ft, value, f"{name}.", errors)
        elif is_dataclass(ft) or not _type_ok(value, ft):
            errors.append(f"{name} must be {_type_name(ft)}, not {type(value).__name__} {value!r}")
        else:
            kwargs[key] = value
    if top and errors:
        raise ValueError("config: " + "; ".join(errors))
    return cls(**kwargs)


# Settings whose environment override is genuinely an integer. Everything
# else is left as the string it arrived as.
_INT_SETTINGS = {"port", "loop_interval_seconds"}


def _apply_env_overrides(data: dict[str, Any]) -> None:
    """Override config values from the AUTODFT_* environment variables in ``env_map``."""
    import os

    env_map = [
        ("AUTODFT_DB_URL",         ["database", "url"]),
        ("AUTODFT_DATA_PATH",      ["storage", "data_path"]),
        ("AUTODFT_COMP_DATA",      ["storage", "comp_data_path"]),
        ("AUTODFT_EXPORT_DATA",    ["storage", "export_data_path"]),
        ("AUTODFT_PARTITION",      ["slurm", "partition"]),
        ("AUTODFT_API_PORT",       ["api", "port"]),
        ("AUTODFT_LOOP_INTERVAL",  ["pipeline", "loop_interval_seconds"]),
        ("AUTODFT_ORCA_VERSION",   ["orca", "default_version"]),
        ("AUTODFT_ORCA_EXTRA",     ["orca", "extra_args"]),
        ("AUTODFT_NBO_EXE",        ["orca", "nbo_exe"]),
        ("AUTODFT_TMP_DIR",        ["orca", "tmp_dir"]),
        ("AUTODFT_SESSION_SECRET", ["security", "session_secret"]),
    ]

    for env_key, path in env_map:
        value = os.environ.get(env_key)
        if value is None:
            continue
        target = data
        for part in path[:-1]:
            target = target.setdefault(part, {})
        # Only coerce the keys that are genuinely numeric. Coercing every
        # override meant a numeric-looking secret arrived as an int:
        # issue_token() then raised AttributeError on .encode() and every
        # single request 500'd, with nothing pointing at the cause.
        if path[-1] in _INT_SETTINGS:
            try:
                value = int(value)  # type: ignore[assignment]
            except (ValueError, TypeError):
                logger.warning(
                    "Ignoring non-numeric value %r for %s", value, ".".join(path),
                )
                continue
        target[path[-1]] = value


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Load settings from *config_path* over default.toml; a missing file, unknown key or bad type raises.

    Priority (highest wins): env vars > user config > default.toml
    """
    # Start with defaults
    with open(_DEFAULT_CONFIG, "rb") as f:
        data = tomllib.load(f)

    # Overlay user-supplied config
    if config_path is not None:
        user_path = Path(config_path)
        if not user_path.is_file():
            raise FileNotFoundError(f"config file not found: {user_path}")
        with open(user_path, "rb") as f:
            _merge(data, tomllib.load(f))

    # Environment variable overrides (highest priority)
    _apply_env_overrides(data)

    from autodft.qm.orca import versions
    from autodft.qm.orca.advanced import check_defaults

    settings = _dict_to_dataclass(Settings, data)
    check_defaults(settings)
    versions.check_config(settings)
    return settings


def load_cli_settings(config_path: str | Path | None) -> Settings:
    """load_settings for a CLI command's --config; None means REPO_CONFIG."""
    return load_settings(REPO_CONFIG if config_path is None else config_path)


# The settings of the running controller or CLI command; set once at startup.
_active_settings: Optional[Settings] = None


def set_active_settings(settings: Optional[Settings]) -> None:
    global _active_settings
    _active_settings = settings


def get_active_settings() -> Settings:
    """The registered settings; with none registered, default.toml with a warning."""
    global _active_settings
    if _active_settings is None:
        _active_settings = load_settings()
        logger.warning("No active settings registered; using default.toml (data_path %s)",
                       _active_settings.data_path)
    return _active_settings
