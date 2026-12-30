# Configuration

The loader reads `config/default.toml` (every key at its default; do not edit
it), then the file you pass with `--config` on top. Your file only needs the
keys you change. `config/reaction.toml` is the production config of the
reference cluster.

Loading is strict: a missing `--config` file, invalid TOML, an unknown key or
section, or a value of the wrong type stops the command with exit 1 and a
one-line error naming each problem (no traceback). An integer is accepted
where a float is expected. There are no environment overrides: any of the
removed variables `AUTODFT_DB_URL`, `AUTODFT_DATA_PATH`, `AUTODFT_COMP_DATA`,
`AUTODFT_EXPORT_DATA`, `AUTODFT_PARTITION`, `AUTODFT_API_PORT`,
`AUTODFT_LOOP_INTERVAL`, `AUTODFT_ORCA_VERSION`, `AUTODFT_ORCA_EXTRA`,
`AUTODFT_NBO_EXE`, `AUTODFT_TMP_DIR` and `AUTODFT_SESSION_SECRET`, when set,
stops every command. Other `AUTODFT_*` names are ignored; `AUTODFT_API_KEY`
and `AUTODFT_CONFIG` are read only by the example scripts.
A `[database]` table and `[orca] path` are refused with what to do instead.

## [storage]

| Key | Default | Meaning |
| --- | --- | --- |
| `data_path` | `/data/autodft` | root of `autodft.db`, `comp_data/`, `export_data/`, `logs/` and `controller.lock`; must be on a filesystem the compute nodes share |
| `comp_data_path` | `<data_path>/comp_data` | per-molecule SLURM job folders |
| `export_data_path` | `<data_path>/export_data` | exports, as `<owner>/<project>/` |

The database is always `<data_path>/autodft.db`.

## [pipeline]

| Key | Default | Meaning |
| --- | --- | --- |
| `max_simultaneous_entrypoints` | 40 | submissions expanded into molecules at once |
| `max_waiting_jobs` | 1000 | own SLURM jobs waiting (PD) before submission pauses |
| `max_unsubmitted_jobs` | 500 | jobs not yet in SLURM before expansion pauses |
| `loop_interval_seconds` | 30 | controller tick |
| `max_attempts` | 3 | attempts per task, retries included |
| `max_submission_seconds_per_tick` | 30.0 | a tick stops submitting after this long |
| `failure_breaker_enabled` | true | per-owner circuit breaker |
| `failure_breaker_ratio` | 0.9 | trips above this share of failed tasks… |
| `failure_breaker_window` | 100 | …among the owner's last this many judged tasks… |
| `failure_breaker_min_samples` | 100 | …once at least this many are judged |

## [pipeline.&lt;stage&gt;]

Each stage has three keys: `time_limit` (SLURM `--time`), `default_nprocs` and
`default_mem_per_core` (cores and `%maxcore` in MB of a job whose input sets
none).

| Stage | `time_limit` | `default_nprocs` | `default_mem_per_core` |
| --- | --- | --- | --- |
| `confsearch` | `1-00:00:00` | 16 | 1000 |
| `optimization` | `1-00:00:00` | 16 | 1000 |
| `singlepoint` | `1-00:00:00` | 16 | 1000 |
| `excited_optimization` (ESD S1) | `10-00:00:00` | 16 | 1000 |
| `esd` (FC rate jobs) | `1-00:00:00` | 1 | 2000 |
| `esd_tddft` (TDDFT and HT rate jobs) | `10-00:00:00` | 16 | 1000 |
| `nmr_dh` (double-hybrid NMR) | `4-00:00:00` | 16 | 1000 |
| `ts_xtb` (TS endpoints and NEB) | `1-00:00:00` | 8 | 1000 |

`[pipeline.optimization]` has two more keys:

| Key | Default | Meaning |
| --- | --- | --- |
| `max_iter` | 1000 | `%geom MaxIter` of a retry after an unconverged optimisation |
| `displacement` | 0.1 | Å along the lowest imaginary mode, on the attempt after each imaginary-frequency failure |

## [pipeline.retry]

| Key | Default | Meaning |
| --- | --- | --- |
| `increased_time_limit` | `4-00:00:00` | time of an escalated retry (a longer stage limit is kept) |
| `increased_nprocs` | 24 | minimum cores of an escalated retry |
| `increased_mem_per_core` | 2500 | `%maxcore` an out-of-memory retry targets, capped at 2500 |
| `max_mem_per_job_mb` | 0 | ceiling on an escalated job's `--mem`; 0 = 400 GB. Set it to the partition's largest node |

## [slurm]

| Key | Default | Meaning |
| --- | --- | --- |
| `partition` | `CPU` | `sbatch --partition` |
| `nice` | true | submit every job with `--nice=1000`; false: no `--nice` |

## [orca]

| Key | Default | Meaning |
| --- | --- | --- |
| `default_version` | `7.0` | version a submission runs on unless it sets `orca_version`; a key of `[orca.versions]` |
| `extra_args` | `""` | ORCA's second argument, e.g. `--bind-to none` |
| `nbo_exe` | unset | NBO 7 binary, exported as `NBOEXE`; needed for NBO and Reactivity |
| `mpi_env` | `""` | script sourced before ORCA, e.g. to select an Open MPI |
| `tmp_dir` | `/tmp` | parent of the per-job scratch folder; `""` runs ORCA in the job folder |
| `keep_wavefunction` | false | copy `*.gbw` back from scratch |
| `keep_densities` | false | copy `*.densities`, `*.densitiesinfo`, `*.cube` back |
| `stall_minutes` | 0 | kill ORCA after this long without a change in scratch (fails as `Stalled`); 0 = off |
| `sync_output_minutes` | 0 | copy `output.out` back this often while ORCA runs (needs `stall_minutes`); 0 = off |

## [orca.versions]

ORCA binary per version on the compute nodes: an absolute path (recommended;
ORCA needs one for parallel runs) or a name on the nodes' `PATH`. Your file's
entries add to and override the defaults `"6.1" = "orca"` and
`"7.0" = "orca"`. See [ORCA versions](../operations.md#orca-versions).

## [api]

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | true | serve the dashboard and REST API from `admin run` (needs the `webapp` extra) |
| `host` | `0.0.0.0` | listen address |
| `port` | 8080 | listen port (8085 in `config/reaction.toml`) |
| `mcp` | false | serve MCP at `/mcp` (needs the `mcp` extra; true in `config/reaction.toml`) |

## [security]

| Key | Default | Meaning |
| --- | --- | --- |
| `session_secret` | unset | signs the session cookie; unset generates `<data_path>/.session_secret` |
| `session_lifetime_seconds` | 604800 | session cookie lifetime (7 days) |

## [advanced.&lt;stage&gt;]

Defaults of the per-submission Advanced settings. `confsearch` takes only
`nprocs` and `maxcore`; `singlepoint` has no `geom_convergence`. A stage on a
3c header (the default r2SCAN-3c optimisation) skips `ri` and `aux_basis`.

| Key | `confsearch` | `optimization` | `singlepoint` |
| --- | --- | --- | --- |
| `nprocs` | 32 | 12 | 8 |
| `maxcore` (MB per core) | 500 | 2000 | 1500 |
| `grid` | | `DEFGRID3` | `DEFGRID3` |
| `scf_convergence` | | `Tight` | `Tight` |
| `geom_convergence` | | `Normal` | |
| `ri` | | `RIJCOSX` | `RIJCOSX` |
| `aux_basis` | | `def2/J` | `def2/J` |
| `solvation` | | `CPCM` | `CPCM` |
| `solvent` | | `MeCN` | `MeCN` |
