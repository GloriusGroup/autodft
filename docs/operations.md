# Operations

This page is for whoever runs the controller.

## Running the controller

```bash
autodft admin run --config config/local.toml
```

`python -m autodft` is the same command as `autodft`; use
`.venv/bin/python -m autodft …` when the virtualenv is not activated.

One process runs the worker loop (a tick every `loop_interval_seconds`) and,
with `[api] enabled = true`, the dashboard and API. Run it inside `screen` or
`tmux`. It logs to the terminal and to `<data_path>/logs/controller.log`
(rotated at 10 MB, five kept).

**One host only.** The database is SQLite on a shared filesystem, which must
be opened from a single host. `admin run` takes `<data_path>/controller.lock`
(host, pid, start time) and refuses to start while it names a live controller
or another host. Every command, `admin run` included, exits 1 when the lock
names another host, so run them all on the controller host. A lock left by a killed controller
on the same host is taken over; to move the controller to another host, stop
it first, or delete a lock whose controller is certainly gone.

**Stopping.** Ctrl-C, or send SIGINT or SIGTERM to the pid in
`controller.lock`. The controller stops after the current step and removes
the lock.

```bash
kill -INT <pid>
```

**Testing without SLURM.** `--scheduler local` runs jobs locally and `--once`
runs a single tick. Never point either at the live database.

```bash
autodft admin run --config test.toml --scheduler local --once
```

**Requirements.** `admin run` refuses to start without the `webapp` extra while
`[api] enabled = true`, and without the `mcp` extra while `[api] mcp = true`.

## Deploying an update

1. Stop the controller and wait for its pid to exit.
2. Back up the database, e.g.
   `sqlite3 <data_path>/autodft.db ".backup '/local/disk/autodft-backup.db'"`.
3. Update the checkout (`git pull`) and reinstall if `pyproject.toml`
   changed (`pip install -e ".[webapp]"`).
4. Start the controller. Schema additions are applied at start.
5. Check `controller.log`, then delete the backup once you are satisfied.

After an update that changes the parsers, store the parsed results of older
jobs once (otherwise every read re-parses their files):

```bash
autodft admin backfill-results --config config/local.toml [--project owner/project]
```

It is safe to run while the controller runs, and safe to repeat.

## ORCA versions

Each submission runs on one ORCA version, a key of `[orca.versions]`
(default `[orca] default_version`). All states of a molecule run on the same
version: a resubmission on another version is refused, Extend keeps the
molecule's own, and NMR references are computed per version. States stored
before versions existed run on 6.1.

```toml
[orca]
default_version = "7.0"

[orca.versions]
"6.1" = "/mnt/share/public/software/orca-6.1.1-gxtb/orca"
"7.0" = "/mnt/share/public/software/orca-7.0.0-gxtb/orca"
```

Give absolute paths (a bare name such as the default `orca` is looked up on
the compute node's `PATH`); no `module load` happens. Your file's entries are
merged into the defaults, so a version you do not list keeps `"orca"`. Each job records the release
that ran it, and the Methods page and exports flag a project whose jobs ran
on more than one.

Results are not interchangeable between versions: energies, spectra,
shieldings and charges agree to a few µEh, but SOC matrix elements differ by
up to 8 %, double-hybrid NMR SCF energies by 3 mEh, and soft modes visibly.

**g-xTB.** The default conformer search asks for g-xTB with
`%xtb XTBInputString "--gxtb" end`. ORCA 7.0.0's bundled xtb does not know
`--gxtb` and silently runs GFN2-xTB. Build a `-gxtb` copy of the release with
the g-xTB `otool_xtb` from the 6.1.1 g-xTB build:

```bash
cp -a /mnt/share/public/software/orca-7.0.0 /mnt/share/public/software/orca-7.0.0-gxtb
cp /mnt/share/public/software/orca-6.1.1-gxtb/otool_xtb /mnt/share/public/software/orca-7.0.0-gxtb/otool_xtb
```

A conformer search that asked for g-xTB but ran GFN2-xTB fails as
`g-xTB Unavailable (ran GFN2-xTB)` and is not retried.

## Failure handling

The pipeline fails loudly. A SMILES that cannot be turned into a geometry
marks its submission with an error, shown under **Current Status → Failed
Entrypoints** and in `autodft search failed_submissions`; it is never retried.

A task fails after `[pipeline] max_attempts` (3) unsuccessful jobs. Until then
it stays `pending`. A job uses an attempt when:

- ORCA's checks fail on its output, or SLURM ends it (`FAILED`, `TIMEOUT`,
  `OUT_OF_MEMORY`, `CANCELLED`, …);
- 3 consecutive sbatch rejections of its script fail it as
  `sbatch rejected 3 times`. Transient errors (timeouts, slurmctld
  unreachable, authentication, submit limits) are retried for free;
- it is in a SLURM state the pipeline does not know:
  `Unrecognised SLURM state <state>`;
- neither `sacct` nor `squeue` knows it on two polls running:
  `SLURM has no record of the job`.

A task fails at once when:

- its pending job can never run (squeue reason `PartitionConfig`,
  `PartitionTimeLimit`, `MaxMemPerLimit`, `BadConstraints`,
  `DependencyNeverSatisfied`): the job is cancelled and fails as
  `unsatisfiable: <Reason>`. When more than ten pending jobs show the same
  reason in one tick, that is taken as a cluster-side change: nothing is
  cancelled that tick and a critical is logged;
- the failure would repeat on every retry (`Excited Root`, `LibXC Needed`,
  `S1 Stays Bound`, `g-xTB Unavailable (ran GFN2-xTB)`, and `Input Error`:
  ORCA refused the input, for example an unknown keyword; no more cores or
  memory are tried);
- a failure no retry strategy changes repeats after one unchanged rerun
  (`<checks> again after an unchanged rerun`). `Crashed`, `Stalled` and
  `Copy-back` keep rerunning until the attempts run out;
- its job cannot be built: missing state or geometry, unresolvable charge or
  multiplicity, a header that conflicts with a category, NBO without
  `[orca] nbo_exe`, or ESD inputs that cannot be built;
- an NMR MP2-memory retry is already at its cap
  (`MP2 response memory cap reached`);
- building its job raised 10 consecutive times
  (`Job build failed 10 times: …`);
- its project is archived (`project archived`).

Other check names: `NBO Results` (an NBO singlepoint printed no NPA summary),
`Copy-back` (`output.out` or `input.xyz` could not be copied back from the
node's scratch, which is kept and named in `slurm-*.err`), `Stalled` (no
change in scratch for `[orca] stall_minutes`), `Electron Count` (only for
states with an `electron_count_tolerance` in their metadata: the
grid-integrated electron count is off an integer, a collapsed SCF).

A job SLURM reports COMPLETED whose `output.out` has no normal termination is
read again on later ticks for 2 minutes before it fails: the controller's NFS
view of a file a node has just written can lag behind by up to a minute.

## Retry escalation

Each retry applies the strategies that match the failure:

| Failure | Retry |
| --- | --- |
| abnormal termination, timeout, SLURM kill | at least `[pipeline.retry] increased_nprocs` cores and `increased_time_limit` (a longer stage limit is kept); `%maxcore` kept |
| out of memory | same cores and time; `%maxcore` raised to `increased_mem_per_core` (at most 2500 MB), or 1.5× when already that high |
| optimisation not converged | `%geom MaxIter` at least `[pipeline.optimization] max_iter` |
| imaginary frequencies | on the next attempt TightSCF and `%geom Convergence Tight`, and the failed attempt's final geometry displaced `displacement` Å along its lowest mode, so the displacement runs within `max_attempts` whatever failed in between |
| singlepoint SCF failure | SCF `MaxIter` ≥ 500 and a level shift; from attempt 3 also Normal SCF and SlowConv |
| electron count off an integer | `%scf Sthresh 1e-6` |
| NMR MP2 response short of memory | `%maxcore` raised by what ORCA reports missing |
| NBO printed no results | NBO `MEMORY=6gb`, then twice the last, within half the job's `--mem` |
| transition-state stages | see [Transition states](guide/transition-states.md#retries-and-fallbacks) |

No retry lowers a job's cores or `%maxcore`. SLURM's `--mem` is cores ×
(`%maxcore` + 50 MB), with the previous job's margin kept and raised 1.25× after
a SLURM out-of-memory kill. `[pipeline.retry] max_mem_per_job_mb` caps it
(0 = 400 GB); set it to the partition's largest node, or escalated jobs become
unsatisfiable.

A retried optimisation starts from the failed attempt's last geometry, except
after `Excited Root`, `SCF Convergence` or `Imaginary Frequencies`, which
restart from the seed.

Every retried job records which strategy changed which lines of its
`input.inp` or `submit.cmd` in `retry_actions`. It shows in
`autodft status --molecule <id> --json`, `GET /api/molecules/{id}`, the
exports' `retry_actions` column, `molecule.json` and the Methods page.

## Rerun and cancel

```bash
autodft rerun --config config/local.toml --task 17            # a failed task back to created
autodft rerun --config config/local.toml --task 17 --force    # any status; deletes what was built on it
autodft rerun --config config/local.toml --project admin/phenols   # every failed task of a project
autodft rerun --config config/local.toml --all                # every failed task
autodft rerun --config config/local.toml --reaction 5         # a TS reaction, from its failed stage
```

All take `--dry-run`. A requeued task gets a fresh set of attempts. `--force`
deletes the task's jobs and every task built on its results (singlepoints,
category jobs, ESD rates), with their files. A task with a job SLURM may be
running is refused (skipped in bulk), and so is a task of an archived project
or of one with an export running. A submission that failed before expansion
(e.g. bad SMILES) is fixed by resubmitting.

`cancel` deletes a molecule, a project or a TS reaction: database rows, SLURM
jobs and files, irreversibly. Without `--confirm` it only shows what would go
and the confirmation to type (the molecule's stored SMILES, the qualified
project name, or the reaction SMILES):

```bash
autodft cancel --config config/local.toml --molecule 7                # preview
autodft cancel --config config/local.toml --molecule 7 --confirm 'OCC'
autodft cancel --config config/local.toml --project admin/phenols --confirm 'admin/phenols' --delete-exports
```

## Circuit breaker and submission hold

**Circuit breaker.** Per project owner: once more than
`failure_breaker_ratio` (0.9) of their last `failure_breaker_window` (100)
judged tasks failed, with at least `failure_breaker_min_samples` judged, that
owner's job creation and submission stop. Other owners carry on. Fix the
cause, then reset it in **Admin** or with
`POST /api/admin/circuit-breaker/reset`. Category tasks (UV/Vis, NMR, SOC, ESD
rates), transition-state tasks and `project archived` failures do not count;
ESD's S1 and T1 optimisations do.

**Submission hold.** Admin can pause all `sbatch` submission by hand
(**Admin**, or `POST /api/admin/submission-hold`). Finished jobs are still
parsed and follow-ups prepared; they queue until release.

## Admin commands

All run on the controller host and need `--config`.

| Command | Does |
| --- | --- |
| `autodft admin init-db` | create the data directories, tables, seeded headers and the admin account |
| `autodft admin list-users` | accounts, role, key prefix and last use |
| `autodft admin rotate-key <user>` | a new API key, printed once; the old key and its sessions stop working |
| `autodft admin backfill-results [--project P]` | store parsed results for jobs that have none or an older parser's |
| `autodft admin cleanup [--days 30]` | delete every submission created more than N days ago that has left the queue, failed ones included: they leave Failed Entrypoints, each project's "Entrypoints submitted" counts only what is left, and new entrypoint IDs continue after the highest one left (from 1 when none is) |

In the dashboard's **Admin** page, admin also creates, deactivates and
re-keys users, reassigns a project to another owner, measures disk usage and
resets the database. Every wipe and the reset ask for an exact confirmation,
refuse to run beside another one or beside a project's export, delete the
rows first, cancel the SLURM jobs, then delete the files in the background.
