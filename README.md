# AutoDFT

Automated DFT calculation pipeline with a SQLite backend, SLURM
integration, and a FastAPI dashboard. Submit molecules by SMILES; the
controller drives them through conformer search → optimisation →
single-point (+ optional vertical excitations / ox / red) using ORCA;
results are extractable as CSV / JSON or as raw ORCA files.

## At a glance

```
   submit (CLI / REST / python)
        │
        ▼
 [CalculationEntrypoint] ──► entrypoint_processor ──► Molecule / State / Task
                                                          │
                                                          ▼
                                                   state_machine
                                                   ├─ build inputs
                                                   ├─ submit to SLURM
                                                   ├─ poll status
                                                   └─ parse outputs
                                                          │
                                                          ▼
                                                   PipelineExtractor
                                                   ├─ export CSV / JSON
                                                   └─ export raw files
```

Parsing a successful job's output (`parse outputs`, above) also stores
the result once, in `job_results`; readers — analyses, exports, the
Photophysics page, ESD rate-job inputs — use the stored record and fall
back to the job's files only when there is none. A newly judged
optimisation's record also says whether its geometry kept the SMILES's
bonds; a broken one is badged in the dashboard and never used for ESD
(see [docs/PHOTOPHYSICS.md](docs/PHOTOPHYSICS.md#broken-bonds)).

All persistent state lives in **one directory** — the `data_path`. Per
the production config (`config/reaction.toml`):

```
/mnt/share/dft_calculations/autodft_data/
├── autodft.db        # SQLModel / SQLite database (WAL)
├── comp_data/        # per-molecule SLURM working directories
└── export_data/      # CSV / JSON / raw-file exports, as <owner>/<project>/
```

The same path **must be reachable by both the controller and every SLURM
compute node** (NFS / Lustre / BeeGFS).

> **API reference.** Every REST endpoint with field-level docs and
> example bodies lives in [`docs/API.md`](docs/API.md).

---

## Install

Dependencies are declared as ranges in `pyproject.toml` and the repository
ships no lockfile, so a fresh install resolves to the newest compatible
versions (the controller's frozen list is below). Fastest path is `uv`:

```bash
# from the project root
uv venv .venv
uv pip install -e ".[dev]"   # dev extras bring webapp, pytest + httpx
# ".[dev,mcp]" also runs tests/test_mcp.py, which skips without the mcp extra
source .venv/bin/activate
```

On the controller, `.venv` is a symlink to `/tmp/.venv_autodft` (no venvs on
NFS). `/tmp` is wiped on reboot; rebuild it with `uv venv /tmp/.venv_autodft`
and `uv pip install --python /tmp/.venv_autodft/bin/python -r .git/venv_pins.txt`
(the frozen package list) before restarting the controller.

Without `uv`:

```bash
python3 -m venv .venv         # Python 3.10 or newer
source .venv/bin/activate
pip install -e ".[webapp]"   # uses pyproject.toml
# optional: pip install -e ".[dev]" for pytest etc.
```

The `webapp` extra (FastAPI, Starlette, uvicorn, python-multipart) serves
the dashboard and REST API. The library (`autodft.service`, the engine, the
parsers, the analyses) and every CLI command import without it; `autodft admin run`
refuses to start without it while `[api] enabled = true`, so a controller
without the dashboard sets `enabled = false`. The `mcp` extra (the official
MCP SDK) adds the [MCP endpoint](#mcp) to that server.

**Required on the controller** (declared in `pyproject.toml`):

* RDKit — converts SMILES → initial 3-D geometry. Hard requirement; the
  pipeline **fails loud** rather than submitting a placeholder structure.
  Bad SMILES land on `/api/entrypoints/failed` with the error visible in
  the dashboard.
* OpenBabel (optional, `pip install -e ".[openbabel]"`, or `obabel` on
  `PATH`) — the fallback for SMILES RDKit cannot embed, such as SF5
  groups. Its wheel needs `libXrender` on the host. Without it those
  SMILES fail as above.

**Required on the compute nodes:**

* **ORCA** 6.1 and 7.0 — quantum-chemistry engine, one install per version
  in `[orca.versions]` (absolute paths; no `module load` happens). See
  [ORCA versions](#orca-versions).
* **SLURM** — `sbatch`, `squeue`, `sacct`.
* **NBO 7** (optional) — set `[orca].nbo_exe` and the per-job submit
  script will export `NBOEXE` so `%nbo` blocks work.

---

## Configure

The loader merges two layers, highest-priority last:

1. `config/default.toml` — framework defaults (shipped, don't edit)
2. the file you pass via `--config`. Every command that writes or serves the
   database requires it: `submit`, `export`, `rerun`, `cancel` and every
   `admin` command. Without it they exit before loading anything. The
   read-only `status`, `search` and `results` default to
   `config/reaction.toml` of the checkout they run from (beside the `autodft`
   package), whatever the current directory. Every command but `admin run`
   exits 1, naming the host, before opening the database when
   `<data_path>/controller.lock` names another host (SQLite on NFS: one host
   only); without a lock file it proceeds. `admin run` refuses through the lock itself.

There are no environment overrides: a set `AUTODFT_DATA_PATH` (or any other
of the removed `AUTODFT_*` settings variables) stops every command with an
error naming it. To change a few values, copy `config/reaction.toml`, edit
the copy and pass it with `--config`. The database is always
`<data_path>/autodft.db`, the directory `controller.lock` guards; a
`[database]` table is refused.

Loading is strict: a `--config` path that does not exist, a key or section
the loader does not know (e.g. `stall_minute`, `[pipeline.optimisation]`) and a
value of the wrong type (e.g. `port = "8085"`) each stop the command with an
error naming the path or every offending key, instead of falling back to
defaults. An integer is accepted where a float is expected.

Every key is commented where it is set: `config/default.toml` lists them all
with their defaults, and `config/reaction.toml` is the production config
(`data_path`, `[orca.versions]`, the stage resources). The reference:

| Key | Default | What it sets |
| --- | --- | --- |
| `[storage] data_path` | `/data/autodft` | root of the database (`autodft.db`), `comp_data/` and `export_data/`; must be on a filesystem the compute nodes share |
| `[storage] comp_data_path`, `export_data_path` | unset | override `<data_path>/comp_data`, `<data_path>/export_data` |
| `[pipeline] max_simultaneous_entrypoints` | 40 | entrypoints expanded into molecules at once |
| `[pipeline] queue_slots_per_priority` | 10 | waiting SLURM jobs allowed per unit of priority (see Backpressure) |
| `[pipeline] max_unsubmitted_jobs` | 500 | jobs in the database not yet in SLURM before expansion pauses |
| `[pipeline] loop_interval_seconds` | 30 | controller tick |
| `[pipeline] max_attempts` | 3 | attempts per task, retries included |
| `[pipeline] max_submission_seconds_per_tick` | 30.0 | a tick stops submitting after this long |
| `[pipeline] failure_breaker_enabled` | true | per-owner circuit breaker on failing tasks |
| `[pipeline] failure_breaker_ratio`, `_window`, `_min_samples` | 0.9, 100, 100 | trips when more than *ratio* of an owner's last *window* judged tasks failed, once *min_samples* are judged ([API §5](docs/API.md)) |
| `[pipeline.<stage>] time_limit`, `default_nprocs`, `default_mem_per_core` | see below | SLURM time and the cores / `%maxcore` (MB) a header without `%pal` / `%maxcore` gets |
| `[pipeline.optimization] max_iter`, `displacement` | 1000, 0.1 | `%geom MaxIter` and the imaginary-mode displacement (Å) of the retries |
| `[pipeline.retry] increased_time_limit`, `increased_nprocs` | `4-00:00:00`, 24 | an escalated retry's time and cores |
| `[pipeline.retry] increased_mem_per_core` | 2500 | `%maxcore` an out-of-memory retry targets, capped at 2500 in code |
| `[pipeline.retry] max_mem_per_job_mb` | 0 | ceiling on an escalated job's `--mem`; 0 = 400 GB |
| `[slurm] partition`, `nice` | `CPU`, 1000 | `sbatch --partition` and `--nice` |
| `[api] enabled`, `host`, `port` | true, `0.0.0.0`, 8080 | the dashboard / REST server |
| `[api] mcp` | false | the [MCP](#mcp) endpoint at `/mcp`; needs the `mcp` extra |
| `[security] session_secret` | unset | signs the session cookie; unset generates `<data_path>/.session_secret` |
| `[security] session_lifetime_seconds` | 604800 | session cookie lifetime (7 days) |
| `[orca.versions]` | `"6.1"`, `"7.0"` = `orca` | ORCA binary per version on the compute nodes (no `module load` happens); see [ORCA versions](#orca-versions) |
| `[orca] default_version` | `7.0` | the version a submission runs on unless it sets `orca_version` |
| `[orca] extra_args` | `""` | ORCA's second argument, e.g. `--bind-to none` |
| `[orca] nbo_exe` | unset | NBO 7 binary, exported as `NBOEXE`; needed for NBO and Reactivity |
| `[orca] mpi_env` | `""` | script sourced before ORCA (e.g. another Open MPI) |
| `[orca] tmp_dir` | `/tmp` | parent of the per-job scratch dir; `""` runs ORCA in the job dir |
| `[orca] keep_wavefunction` | false | copy `*.gbw` back from scratch |
| `[orca] keep_densities` | false | copy `*.densities`, `*.densitiesinfo`, `*.cube` back (re-plotting also needs the `.gbw`) |
| `[orca] stall_minutes` | 0 | kill ORCA after this long without a scratch change; fails as "Stalled", resubmitted unchanged; 0 = off |
| `[orca] sync_output_minutes` | 0 | copy `output.out` back this often while ORCA runs (needs the watchdog); 0 = off |
| `[advanced.<stage>] nprocs`, `maxcore` | see below | default cores and MB per core of submissions with Advanced settings |
| `[advanced.<stage>] grid`, `scf_convergence`, `geom_convergence`, `ri`, `aux_basis`, `solvation`, `solvent` | `DEFGRID3`, `Tight`, `Normal`, `RIJCOSX`, `def2/J`, `CPCM`, `MeCN` | default method settings (optimization and singlepoint; `geom_convergence` optimization only; `GET /api/advanced-defaults`) |

Stage defaults (`[pipeline.<stage>]`; the last four are the photophysics
stages, see [docs/PHOTOPHYSICS.md](docs/PHOTOPHYSICS.md)):

| Stage | `time_limit` | `default_nprocs` | `default_mem_per_core` |
| --- | --- | --- | --- |
| `confsearch` | `1-00:00:00` | 16 | 1000 |
| `optimization` | `1-00:00:00` | 16 | 1000 |
| `singlepoint` | `1-00:00:00` | 16 | 1000 |
| `excited_optimization` (ESD S1) | `10-00:00:00` | 16 | 1000 |
| `esd` (FC rate jobs) | `1-00:00:00` | 1 | 2000 |
| `esd_tddft` (TDDFT and HT rate jobs) | `10-00:00:00` | 16 | 1000 |
| `nmr_dh` (double-hybrid NMR) | `4-00:00:00` | 16 | 1000 |
| `ts_xtb` (transition-state endpoints and NEB, [docs/TRANSITION_STATES.md](docs/TRANSITION_STATES.md)) | `1-00:00:00` | 8 | 1000 |

`[advanced.*]` cores × MB: `confsearch` 32 × 500, `optimization` 12 × 2000,
`singlepoint` 8 × 1500.

### ORCA versions

Each submission runs on one ORCA version, `orca_version` (`"6.1"` or
`"7.0"`, a key of `[orca.versions]`; default `[orca] default_version`, `7.0`).
It is stored in every state's metadata, and all states of a molecule run the
same version: submitting a molecule that exists with another version is
refused, Extend keeps the molecule's own, and NMR reference molecules are
computed per version. States stored before the setting existed have no
`orca_version` and keep running on 6.1, Extend included, so no finished
molecule mixes versions.

Every job records the release that ran it (`Program Version` in its
`output.out`, column `computation_jobs.orca_version`). The Methods page lists
the releases per task type and states group, and the exports (summary CSV and
Excel, the export tree's `manifest.json`, the photophysics workbook) carry
them and flag a project whose jobs ran on more than one.

On the cluster:

```toml
[orca]
default_version = "7.0"

[orca.versions]
"6.1" = "/mnt/share/public/software/orca-6.1.1-gxtb/orca"
"7.0" = "/mnt/share/public/software/orca-7.0.0-gxtb/orca"
```

`[orca].path` is gone; a config that still sets it stops the loader with
an error saying where the path moves.

**g-xTB.** The GOAT headers ask for g-xTB with `%xtb XTBInputString "--gxtb"
end`. ORCA 7.0.0's bundled xtb 6.8.0 does not know `--gxtb` and silently
runs GFN2-xTB instead. The `-gxtb` install folders are a `cp -a` of the
release with `otool_xtb` replaced by the g-xTB build from
`orca-6.1.1-gxtb` (xtb 6.7.1):

```bash
cp -a /mnt/share/public/software/orca-7.0.0 /mnt/share/public/software/orca-7.0.0-gxtb
cp /mnt/share/public/software/orca-6.1.1-gxtb/otool_xtb /mnt/share/public/software/orca-7.0.0-gxtb/otool_xtb
```

A conformer search that asks for `--gxtb` (or `GXTB`) and whose output shows
xtb's `Unknown option '--gxtb'` or the GFN2-xTB banner fails as
`g-xTB Unavailable (ran GFN2-xTB)` and is not retried.

Job inputs are the same for both versions. ORCA 7 aborts on a `%scf`
`Convergence` right after `STABPerform true`, so stability analysis goes last
in the `%scf` block. What does differ per major version sits in one table,
`autodft/qm/orca/versions.py` `DIALECTS`: today only `orca_plot`'s menu, which
the dashboard drives to build density cubes (7 inserts "grid boundaries" as
item 5, so "generate" and "exit" are 12 and 13). The parsers read both
versions' wordings (7 prints the stability verdict and its lowest eigenvalue
on one line, and the polarizability's "raw Cartesian tensor");
`tests/test_orca_versions.py` runs every parser on the same inputs from both
versions (`tests/fixtures/orca6`, `orca7`, trimmed by
`tests/fixtures/trim_orca.py`).

Results are not interchangeable: on the same inputs 7.0.0 gives the same
energies, spectra, shieldings and charges as 6.1.1 to a few µEh, but SOC matrix
elements differ by up to 8 %, revDSD-PBEP86-D4/2021 (double-hybrid NMR) SCF
energies by 3 mEh, and soft modes (and so G − E(el)) of flat surfaces visibly.
That is why a molecule, its Extend and its NMR references stay on one version.

---

## Initialise

```bash
autodft admin init-db --config config/reaction.toml
```

This creates `data_path`, the `comp_data/` and `export_data/`
subdirectories, the SQLite database, all tables, **and seeds the six
standard ORCA headers** into the `computation_headers` table on the
first run:

| # | kind         | description                      |
| - | ------------ | -------------------------------- |
| 1 | confsearch   | GOAT GFN2-xTB conformer ensemble |
| 2 | confsearch   | GOAT g-xTB conformer ensemble    |
| 3 | singlepoint  | wB97X-D3 / def2-QZVPD            |
| 4 | optimization | wB97X-D3 / def2-SVP              |
| 5 | optimization | wB97X-D3 / def2-TZVP             |
| 6 | singlepoint  | wB97X-D3 / def2-TZVP             |

All six are method only: functional and basis (GOAT and its xTB level
for the conformer searches), without `%pal` / `%maxcore`. Grid,
convergence, RI, solvation, cores and memory are the `advanced`
settings below, whose defaults reproduce the full headers of before
Advanced settings (DEFGRID3, TightSCF, RIJCOSX def2/J, CPCM(MeCN)). A
submission that sets neither `header_*` nor `header_*_id` gets 2, 4 and
6; 5 and 3 are the same method on the larger def2-TZVP/def2-QZVPD basis
pair, kept as a seeded alternative. The defaults request 12 cores × 2000 MB
(optimisation) and 8 cores × 1500 MB (singlepoint), below the CPU
nodes' ~2600 MB/core. Measured on a 45-atom acridine: opt+Freq is 8 %
faster at 2000 than at 1250 MB, UV/Vis and SOC TDDFT are unchanged
between 1000 and 2500 MB, and singlepoints peak at 2–8 GB. The
double-hybrid NMR option runs on its own cores and memory
(`nmr_dh_nprocs` × `nmr_dh_maxcore`).

The headers can be edited / extended in the dashboard's **Headers** page
(full headers of before Advanced settings carry a "legacy" badge and are
not offered on the submit form) or via the `/api/headers` endpoints.
Anyone may use them; only admin creates, edits or deletes a header,
because its text goes into the ORCA input verbatim. A header in use
keeps its text and kind: an edit of either is saved as a new header.
When a submission form or CLI/API call leaves a header slot on its
default, the dashboard's header dropdown preselects the stored row
whose text equals the package default, so what you see selected is what
will actually run.

The same first run also **creates the `admin` account and logs its API
key once**, in a banner. That key is stored only as a hash, so copy it
out of the log — if you miss it, run
`autodft admin rotate-key admin --config config/reaction.toml`.

After upgrading to a build that stores job results, run
`autodft admin backfill-results --config config/reaction.toml [--project P]`
once to store records for jobs judged earlier, on an older parser version,
or without a matching identity. Readers fall back to the files without a
record, but they never save what they parse — so until the backfill runs,
every read of an old job re-parses its files again. Safe to run on the
controller host while the controller keeps going, and safe to repeat.

---

## Run the controller

```bash
autodft admin run --config config/reaction.toml
```

That starts the worker loop (one tick every `loop_interval_seconds`)
and, if `api.enabled = true`, boots the FastAPI dashboard at
`http://<host>:<port>/`. Press Ctrl-C to stop. The standard way to leave
it running on this cluster is inside a `screen` session. The log also
goes to `<data_path>/logs/controller.log` (rotated at 10 MB, five kept).
Each tick logs one line with its duration and each step's
(`Tick 0.84 s: 1 0.02, 2 0.31, …`, steps numbered as in `engine/pipeline.py`),
at INFO when the tick took a tenth of `loop_interval_seconds` or more, else DEBUG.
Production always starts it as
`.venv/bin/python -m autodft admin run --config config/reaction.toml` from the repo root.

Before any scheduler or database work, `admin run` takes `<data_path>/controller.lock`,
which records the host, pid and start time. A second `admin run` exits 1 and names
the holder while the lock names a live pid on this host or names another host;
the message says to delete the lock if no controller is running. A lock left on
this host by a dead pid (a killed controller) is taken over, and one naming this
host and the process's own pid (an NFS `link()` retransmit) counts as taken. The
lock is removed on exit. To move the controller to another host, stop it
there first, or delete a lock whose controller is gone for certain.

For local testing without SLURM:

```bash
autodft admin run --config test.toml --scheduler local --once   # single tick, then exit
```

Never run `--once` against the live controller's database: two submitters
defeat the `SUBMITTING` claim. The controller lock refuses it while the
controller runs.

---

## Authentication

Every route except `/login` and `/logout` needs a credential. There is
exactly one, and it names a person:

* **API key** — `X-AutoDFT-API-Key: adft_…` (or
  `Authorization: Bearer adft_…`) identifies the key's owner. Admin
  included: there is no shared password, because a secret everyone knows
  authenticates a crowd rather than a caller.
* **Session cookie** — `autodft_auth`, set by `/login`, where a browser
  exchanges **username + API key** for it once. 7-day default lifetime;
  `/logout` clears it. The cookie is bound to the key it was issued
  under: rotating that key signs the user out everywhere. Cookies from
  before this binding are refused too, so everyone signs in once again
  after the upgrade.

Lost a key — the admin key included? `autodft admin rotate-key <user> --config config/reaction.toml`
issues a new one; `autodft admin list-users --config config/reaction.toml`
lists the accounts. It needs a shell on the controller, which is the point:
recovery is local rather than a second, weaker credential.

```bash
# Browser flow — visit http://localhost:8085/ and you'll be redirected
# to /login.

# Script flow — header on every request:
curl -s http://localhost:8085/api/overview \
     -H "X-AutoDFT-API-Key: adft_7Kq2XnR4..." | jq .

# Which account am I, and what do I own?
curl -s http://localhost:8085/api/whoami \
     -H "X-AutoDFT-API-Key: adft_7Kq2XnR4..." | jq .
```

Keys are minted by admin — Admin → Users in the dashboard, or
`POST /api/admin/users` — and shown **once**, at creation or rotation.
Unauthenticated `/api/*` requests get 401; browser requests get a 303 to
`/login`. The example scripts under `examples/` read their credential
from the `AUTODFT_API_KEY` environment variable.

Field-level detail on credentials, namespaces and account management is
in [`docs/API.md`](docs/API.md) §0.

---

## Dashboard

The single-page UI at `http://<host>:8085/` has a left sidebar with five
pages. Everything on them is filtered to the signed-in account; admin
sees the whole database:

* **Job Submission** — the submission form. SMILES (validated live —
  RDKit error or canonical / atom-count / charge / mult shown inline
  before you can submit), project, priority, request flags
  (Skip-confsearch / T1 / ox / red / Vertical excitations), per-state
  conformer-count inputs that appear only for the states you've
  requested (default **1 per state**), three kind-filtered header
  dropdowns (legacy full headers left out) and a collapsed **Advanced**
  section: grid, SCF / geometry convergence, RI, auxiliary basis,
  solvation, cores and memory per stage plus the imaginary-frequency
  tolerance, pre-filled from the config defaults. The Submit button is
  disabled while the SMILES isn't valid; the server re-validates anyway,
  so direct API users also get HTTP 400 on bad input. The Author field
  is pre-filled with your username and is read-only unless you are
  admin, and the project you type lands in your own namespace.
* **Current Status** — five live stat cards (Queued / Pending /
  Running / Failed / Molecules), three tables (queued entrypoints,
  SLURM-pending jobs, currently running jobs), and a **Failed
  Entrypoints** widget for SMILES the controller couldn't expand into
  tasks.
* **Project Overview** — pick a project from the dropdown to see its
  molecules, submission progress, success rate, and per-row task counts.
  Subpages: **Summary**, **Molecules** (per-conformer status, conformers
  numbered as in the exports with an unsuccessful optimisation shown as "—",
  with a rendered structure, drawn by RDKit.js 2026.9.1 from unpkg, pinned
  with SRI and fetched on the first structure shown; the SMILES text stays
  if it cannot load; three tickboxes, unticked on every project load: **Show
  energies** puts E (Eh) under every successful singlepoint but NMR/UV-Vis
  and G = E + G−E(el) of the parent opt (raw, no quasi-RRHO) under the
  relaxed one, **Show densities** adds ElDens/SpinDens buttons that open a
  3Dmol pop-up, **Show downloads** adds `.out` buttons to successful opts
  and singlepoints and `.xyz` to opts), **State Analysis** (triplet / redox
  energies, E vs SCE only when the opt and singlepoint of both states ran in
  MeCN, otherwise ΔG and a note; downloadable as XLSX), **Photophysics**, **Transition states**
  (barriers between a project's species, see
  [docs/TRANSITION_STATES.md](docs/TRANSITION_STATES.md)) and
  **Methods** (read-only: headers, every setting and its source, cutoffs,
  the full ORCA input of every job type and the pipeline settings). The
  Export panel has three buttons: **Export Project**, **Export and Delete**
  and **Delete Project** (see below).
* **Headers** — list computation headers; admin creates, edits and
  soft-deletes them (other users see the page read-only). Each
  has a `kind` (confsearch / optimization / singlepoint / any), a
  free-form description (shown in the submission dropdowns), and the
  raw ORCA block. Multi-line headers including blocks like
  `%xtb XTBInputString "--gxtb" end`, `%cpcm SMD true SMDsolvent "water" end`,
  or `%pal nprocs N end` are supported verbatim. Headers referenced
  by `created` or `pending` tasks can't be deleted; finished
  (successful / failed) references don't block the delete. Anyone
  may use a header; creating, editing or deleting one answers 403 to
  anyone but admin, and headers users made earlier stay usable. A
  deleted header is revoked for users: a new submission naming it (by
  ID or text) answers 400, and so does Extend of a project that uses it;
  what already runs on it keeps running.
  Editing the text or kind of a header any state or task uses saves a
  new header ("In use; saved as new header #N") and leaves the old one
  as it ran; a description edit stays in place.
* **Admin** — wipe one of your projects or a single molecule (each
  shows a preview and wants the exact name typed back), and, for admin
  only, the **Users** section (create an account, rotate a key,
  deactivate), the submission hold, the per-owner failure circuit breaker
  (each tripped owner listed with its own reset button) and the
  database reset.

**Export Project / Export and Delete / Delete Project** — the project page's
three buttons:

| Button | Writes the export | Deletes `comp_data` | DB rows | Afterwards |
|---|---|---|---|---|
| **Export Project** | yes | no | kept | live |
| **Export and Delete** | yes | yes | kept, molecules archived | read-only history |
| **Delete Project** | no | yes | deleted | gone |

The two export buttons open one dialog: **Lowest conformer per state** or
**All conformers**, and **Keep .gbw files**. Both write the same tree into
`<export_data>/<owner>/<project>/`, replacing a previous export there:
`<project>.csv` (reported conformer per state), `<project>_all_conformers.csv`,
`<project>_state_analysis.xlsx`, the photophysics workbook for a project with
photophysics molecules, the reactivity workbook (`_reactivity.xlsx` and
`.json`: sheets `molecular`, `atomic`, `wiberg`, one row set per relaxed and
vertical singlepoint of the conformers chosen in the dialog) for a project
with Reactivity molecules, and `molecules/<mol_id>/` with a `molecule.json`
(the mapping back to the database) and `<state>/conf<N>/opt.inp opt.out
opt.xyz sp.inp sp.out vert_ox.* uvvis.* …`. A molecule holding two states
of one name (resubmitted at other headers, or the NMR reference project's S0
per NMR method) writes them to `<state>__state<state_id>/`, and then both
CSVs add `state_id` and the three header ids to every row. The state analysis
has one row per method family (a molecule's states at one header set). Only
the final files of successful tasks are copied; a conformer with an imaginary
mode gets no folder and is named in the all-conformers CSV. **Export and
Delete** then deletes every `<comp_data>/mol_*/` of the project — everything
not in the tree is gone — flagging each molecule `archived` just before its
folder is deleted; the project stays browsable in Project Overview but can no
longer be exported (409). Refused for a protected project and for one that is
already archived; the dialog asks for the project name to be typed back. From
its start the project gets no new job or `sbatch`, and it waits until every
job the project sent to SLURM has finished and been judged, so a result that
lands during the wait is exported, not deleted; a job whose `sbatch` reported
failure is first looked up in SLURM and, if found, waited for too, and so is
a cube build or `.out`/`.xyz` download of the project already under way. An
archive cut short (a restart, an NFS error) can be re-run: it keeps the
export folders of the molecules already archived, deletes the raw folders
they have left, and exports and deletes the rest. A molecule whose raw data
is gone but which is not flagged (an archive cut short under older code)
keeps its export folder and is flagged. The controller deletes an archived
molecule's raw folder left behind at its next start, if the project's export
folder exists and one of the molecule's job paths lies in that raw folder. A
plain Export Project of such a project keeps those folders too, and so leaves
a molecule whose raw data is gone as it is. While it runs, a molecule wipe,
Delete Project, density cube builds, `.out`/`.xyz` downloads and another
export or archive of the project answer 409 ("Export and Delete is running
for this project."); they work again once it ends, failed or not.
**Delete Project** is the project wipe (below) offered to the owner and
admin: a preview, the project name typed back, refused for a protected
project and with 409 while another wipe runs or the project has an export
or archive running; until its rows are gone, an export or archive of the
project answers 409. "Also delete exported data" starts unticked. The Admin
page keeps its own wipe.

**"Add calculations…" (Extend)** — on the project page, before the project
is archived. It opens the submission form with the project's molecules and
headers: what every molecule already has is ticked and greyed out, and
anything else can be ticked — T1/ox/red, UV/Vis, IR, NMR, ESD with any
Herzberg–Teller mode. Each molecule gains only what it lacks; nothing is
recomputed. A large library can so run its ground states first and its
spectroscopy or ESD later. Densities, NBO and Reactivity run inside the energy
singlepoints and can only be chosen at the first submission; ESD needs the
S0 Hessians, which every optimisation keeps.

Refresh poll is every 5 s; the sidebar footer shows connectivity and
last-refresh time.
The project pages keep the project list and Summary they loaded for up to
30 s: switching between them within that time refetches neither. The refresh
button and an action that changes projects (submit, extend, export, Export
and Delete, a wipe, a database reset) load both afresh; choosing another
project loads its Summary.

A page load or user action that takes longer than 250 ms runs under a
page-blocking loading overlay with real progress; Cancel appears after 60 s.
Polling never shows it.

---

## Submit work

Every submission path (CLI, REST, Python) ends up writing the same
`CalculationEntrypoint` row. The full option matrix is documented in
[`docs/API.md`](docs/API.md#post-apisubmit); the highlights:

* `request_t1 / request_ox / request_red` — extra states beyond S0.
* `skip_confsearch` — skip GOAT, use RDKit's initial geometry for
  optimization directly.
* `seed_from_s0` — T1 / ox / red run no conformer search of their own; once
  every S0 conformer is finished, each optimises from the lowest S0 conformer.
* `verticals_lowest_s0` — S0's vertical singlepoints run on the lowest S0
  conformer only, once every S0 conformer is finished.
* `request_singlepoint_vertical_excitations` (default **true**) —
  vert-ox / vert-red / spin-flip singlepoints on each optimised state.
* `max_conformers_S0 / _T1 / _ox / _red` — per-state conformer cap
  (default **1 per state**). Legacy `max_conformers` still works as a
  blanket override.
* `conformer_diversity_window` (kcal/mol, CLI `--conformer-diversity-window`) —
  instead of the N lowest GOAT conformers, keep the lowest plus the N−1 most
  diverse (farthest-point sampling on symmetry-aware heavy-atom RMSD) within
  this window of it.
* `request_spec_uvvis` / `request_spec_ir` / `request_spec_nmr` / `request_esd`
  — UV/Vis (TDDFT singlepoint on every S0 conformer), IR (from the
  optimisation's frequencies), NMR (`nmr_nuclei` / `--nmr-nuclei` of H, C, F,
  Si, As, N, default H, C, F: ¹H/¹³C shifts referenced to chloroform
  (default, its shift in the calculation's solvent added) or TMS
  (`nmr_reference` / `--nmr-reference`), ¹⁹F to CFCl₃ and ²⁹Si to TMS;
  As and N report shielding and electric field gradient without a
  reference; closed-shell molecules only; `nmr_method` / `--nmr-method`
  `singlepoint` (default, the singlepoint header) or `dh`
  (revDSD-PBEP86-D4/2021 / pcSseg-3, H–Kr; own cores × memory
  `nmr_dh_nprocs` × `nmr_dh_maxcore`, default 12 × 6000 MB); computed in the protected
  `admin/reference_systems` project — the bare name `reference_systems`
  is reserved for every owner, not just admin), and
  ESD (S1/T1 excited-state dynamics — ISC, RISC, fluorescence,
  phosphorescence, IC only with `esd_ic` / `--esd-ic` — via ORCA's ESD module, closed-shell molecules only,
  much more expensive: a numerical S1 Hessian; TDA throughout except IC,
  TightOpt for its optimisations, Herzberg–Teller only where the SOC is
  weak, FC reruns flagging width- and soft-mode-sensitive ISC rates;
  S1→Tn window 0.3 eV by default). Only added to new
  molecules; see [`docs/API.md`](docs/API.md#post-apisubmit). See
  [docs/PHOTOPHYSICS.md](docs/PHOTOPHYSICS.md) for the methods.
* `request_densities` (CLI `--densities`, plus `--no-eldens` /
  `--no-spindens` / `--density-grid` / `--eldens-file` / `--spindens-file`)
  — Gaussian cube files (electron and/or spin density) from a `%plots`
  block added to every state's own energy singlepoint; spin density only
  where the state is open-shell. `request_singlepoint_nbo` (CLI `--nbo`,
  plus `--nbo-keywords`) — natural population analysis via a `%nbo` block
  on the same singlepoint, using ORCA's NBO 7. Both need the energy
  singlepoint stage and apply to **every** state's own singlepoint (S0,
  T1, ox, red — not ESD's S1, which has none), not only S0's. NBO needs
  `[orca].nbo_exe` configured; a submission is refused otherwise. See
  [docs/PHOTOPHYSICS.md](docs/PHOTOPHYSICS.md#densities-and-nbo).
* `request_sp_reactivity` (CLI `--reactivity`) — Hirshfeld, `%elprop`
  polarizability/quadrupole, NBO with Wiberg indices and a kept `.gbw` in
  every relaxed and vertical singlepoint, plus stability analysis on
  open-shell verticals (~350–450 GB of `.gbw` per 1,000 molecules). Needs
  `[orca].nbo_exe` and a singlepoint header without Hirshfeld, NBO,
  `%elprop`, `%nbo` or `STABPerform`; submission only, not Extend.
  Export Project writes the reactivity workbook.
* `imag_freq_tolerance` (CLI `--imag-freq-tolerance`, default **0**,
  −300 to 0) — every optimisation, ESD's S1 included, fails on any
  imaginary mode below it (cm⁻¹) and is retried; exports leave such
  conformers out. `-10` accepts noise modes down to −10 cm⁻¹.
* `advanced` (CLI `--opt-grid`, `--sp-grid`, `--opt-scf-convergence`,
  `--sp-scf-convergence`, `--opt-geom-convergence`, `--opt-ri` / `--sp-ri`,
  `--opt-aux-basis` / `--sp-aux-basis`, `--opt-solvation` / `--sp-solvation`,
  `--opt-solvent` / `--sp-solvent`, `--cs-nprocs` / `--opt-nprocs` /
  `--sp-nprocs`, `--cs-maxcore` / `--opt-maxcore` / `--sp-maxcore`) — grid,
  SCF and geometry convergence, RI and auxiliary basis, solvation, cores
  and memory per stage, rendered into every job; missing ones take the
  config `[advanced.*]` defaults (`GET /api/advanced-defaults`). Headers
  then hold only the method: one with e.g. `DEFGRID3`, `TightSCF`,
  `CPCM(...)`, `Opt`, `Freq`, `KeepDens`, `%pal` or `%maxcore` is refused,
  naming the setting. Without `advanced`, a submission to a project whose
  molecules ran on exactly these (full) headers stays as it was. An existing
  molecule is not resubmitted at the same headers with other method settings
  (cores and memory may differ); Extend takes the molecule's own; see
  [`docs/API.md`](docs/API.md#post-apisubmit).
* `header_confsearch_id / _optimization_id / _singlepoint_id` — pick a
  stored header by ID. Or pass raw `header_*` text; from anyone but
  admin it must be a stored header's or a default's text (403 otherwise),
  and a deleted header answers 400 by ID or text.
  The method-only defaults from `autodft/qm/orca/defaults.py` apply when
  neither is set.

S1 exists only as ESD's state; there is no stand-alone S1 request.

The `project` you send is a **bare** name and lands in your own
namespace: `screening` submitted by `alice` is stored as
`alice/screening`. `author` is always your username — the field is
accepted and ignored, admin included.

### Backpressure and priority

Submission never blocks on the cluster. Every request is accepted the
moment it arrives and parked in `calculation_entrypoints`, so a script can
hand over a library of any size in one pass without hanging — that table
*is* the buffer. Throttling happens downstream, in two places:

* **Jobs → SLURM.** The controller keeps submitting until `squeue` reports
  `priority * queue_slots_per_priority` of **our own jobs waiting for the
  cluster** — jobs slurmctld has evaluated and cannot start yet. A job is
  `PD` from the moment `sbatch` returns, because SLURM schedules on its own
  cycle rather than on submit, so jobs whose pending *reason* is still
  `None` are not counted: doing so made the loop measure its own
  submissions and stop after one capful on an idle partition. Otherwise
  the cap works as before (default 10 per unit of priority, so `priority = 1` allows 10
  queued jobs, `priority = 5` allows 50). Running jobs never count, so on
  an idle partition submission continues until the cluster is full and
  jobs finally begin to queue. The queue depth is re-read from `squeue`
  every few submissions rather than assumed, because a job SLURM starts
  immediately is running, not waiting. Jobs are ordered by priority, so
  higher-priority work claims the slots first.

  One tick yields after `max_submission_seconds_per_tick` so a long
  submission run cannot starve status polling; it resumes on the next
  tick.
* **Entrypoints → jobs.** Expansion pauses once `max_unsubmitted_jobs`
  jobs exist in the database but have not reached SLURM, which keeps the
  on-disk `comp_data/` tree growing in step with what the cluster can
  actually absorb.

A molecule inherits its priority from the entrypoint that created it.
Resubmitting the same molecule at a higher priority raises it; a lower one
never demotes work already in flight.

Only the admin account sets a priority (1 to 1000); the API answers 400 to any
other account that sends one other than the default 10, and the dashboard hides
the field.

### CLI

The CLI writes to the database directly, so it has no API key to
identify itself: `--user` names the account whose namespace the project
lands in, and defaults to `admin`.

```bash
# minimal — defaults all the way (project becomes admin/alcohols)
autodft submit --config config/reaction.toml --smiles CCO --project alcohols

# submit on someone's behalf — project becomes alice/phenols
autodft submit --config config/reaction.toml --smiles CCO --project phenols --user alice

# full coverage of all options
autodft submit --config config/reaction.toml \
    --smiles "c1ccc(O)cc1" \
    --project phenols \
    --priority 20 \
    --request-t1 --request-ox --request-red \
    --no-vert-ex \
    --max-conformers-s0 5 \
    --max-conformers-t1 3 \
    --max-conformers-ox 2 \
    --max-conformers-red 2 \
    --header-confsearch path/to/cs_header.txt \
    --header-opt        path/to/opt_header.txt \
    --header-sp         path/to/sp_header.txt \
    --sp-grid DEFGRID2 --opt-nprocs 16 --sp-solvation SMD --sp-solvent water

# batch from CSV — same flags accepted, same defaults
autodft submit --config config/reaction.toml --file batch.csv --project phenols --priority 20

# skip-confsearch path (RDKit geometry → optimization directly)
autodft submit --config config/reaction.toml --smiles CC --project quick --skip-confsearch

# Extend: add UV/Vis and T1 to every molecule of a project (or only --smiles/--file)
autodft submit --config config/reaction.toml --extend --project phenols --uvvis --request-t1
```

`submit` refuses an invalid SMILES, a priority outside 1-1000 and a
negative conformer limit before anything is queued, and queues the whole
`--file` or nothing. `--dry-run` checks everything and queues nothing.
`--extend` runs at the project's own headers and Advanced settings and
skips molecules that already have what is asked; unlike the dashboard's
Extend, it queues all of the rest or nothing. TS reactions go through the same command
(`--reactions` or `--reactants`/`--products`, see
[docs/TRANSITION_STATES.md](docs/TRANSITION_STATES.md)).

Every molecule flag of `submit`; each maps to the body field of the same name in
[`docs/API.md`](docs/API.md#post-apisubmit):

| Flags | Meaning |
| --- | --- |
| `--smiles` or `--file`, `--project`, `--user` (admin), `--priority` (10) | what, where, whose, how urgent |
| `--extend` | add the requested categories and states to existing molecules |
| `--request-t1`, `--request-ox`, `--request-red` | extra states beyond S0 |
| `--skip-confsearch`, `--seed-from-s0`, `--verticals-lowest-s0` | conformer-search shortcuts (see the list above) |
| `--max-conformers-s0/-t1/-ox/-red` (1), `--conformer-diversity-window` | conformers kept per state |
| `--no-vert-ex` | no vertical ox/red/spin-flip singlepoints |
| `--header-confsearch`, `--header-opt`, `--header-sp` | header files (default: the seeded GOAT g-xTB, wB97X-D3 SVP / TZVP) |
| `--imag-freq-tolerance` (0) | imaginary-mode cutoff, cm⁻¹, −300 to 0 |
| `--uvvis`, `--uvvis-nroots` (20), `--uvvis-tda` | UV/Vis |
| `--ir` | IR from the optimisation's frequencies |
| `--nmr`, `--nmr-nuclei` (H,C,F), `--nmr-reference` (chcl3), `--nmr-method` (singlepoint), `--nmr-dh-nprocs` (12), `--nmr-dh-maxcore` (6000) | NMR |
| `--esd`, `--esd-ic`, `--esd-ht`, `--esd-ht-scope` (all), `--esd-ht-method` (sp), `--esd-temperature` (298.15), `--esd-tn-window` (0.3) | ESD |
| `--densities`, `--no-eldens`, `--no-spindens`, `--density-grid` (75), `--eldens-file`, `--spindens-file` | density cubes |
| `--nbo`, `--nbo-keywords` | NBO 7 in every state's singlepoint |
| `--reactivity` | Reactivity singlepoints |
| `--{opt,sp}-grid`, `--{opt,sp}-scf-convergence`, `--opt-geom-convergence`, `--{opt,sp}-ri`, `--{opt,sp}-aux-basis`, `--{opt,sp}-solvation`, `--{opt,sp}-solvent`, `--{cs,opt,sp}-nprocs`, `--{cs,opt,sp}-maxcore` | Advanced settings; unset ones take `[advanced.*]` |
| `--config` | required |

The top level is the seven verbs of `autodft.service` (see [Python](#python));
`admin` holds the controller and the operator's commands. Each also takes
`--config`; the global `autodft -v` / `--verbose` logs at debug level.

| Command | Flags |
| --- | --- |
| `submit` | above; `--reactions`, `--reactants`, `--products`, `--mult`, `--mapped-smiles` for TS, `--dry-run` |
| `status` | none (overview), `--project` (progress), `--molecule <id>`, `--reaction <id>`, `--operation <id>`, `--view summary\|molecules\|extend` |
| `search <kind>` | kind `projects`, `molecules`, `tasks`, `jobs`, `queue`, `failed_submissions`, `operations`, `reactions` or `headers`; `--project`, `--status`, `--type`, `--task` (jobs), `--limit` (20), `--offset` |
| `results` | `--project`, `--view conformers\|energies\|densities\|state_analysis\|photophysics\|methods\|file`, `--molecule`, `--task`, `--file out\|xyz\|eldens\|spindens` (of `--task`) or `out\|mep\|irc\|interp` (of `--reaction`), `--operation` (an export's file) |
| `export` | `--project`, `--format csv\|json\|files\|xlsx\|photophysics\|reactivity`, `--output`/`-o` (csv, json: the file; files: the root), `--all-conformers`, `--keep-gbw` (files) |
| `rerun` | `--task <id>` [`--force`], `--project`, `--reaction <id>` or `--all`; `--dry-run` |
| `cancel` | `--molecule <id>`, `--project` or `--reaction <id>`; `--confirm`, `--delete-exports` |
| `admin run` | `--scheduler slurm\|local`, `--once` |
| `admin init-db`, `admin list-users`, `admin rotate-key <user>` | — |
| `admin backfill-results` | `--project` |
| `admin cleanup` | `--days` (30) |

`--project` takes the qualified `owner/project`; a bare name that matches no
project exits 1 instead of silently matching nothing (`submit` alone puts a
bare name in `--user`'s namespace). `search queue` lists only the waiting
entrypoints, most urgent first. `cancel` without `--confirm` only shows what
would be deleted and the confirmation to type (the SMILES, the project name or
the reaction SMILES, as on the dashboard).

`--json` prints exactly what the verb returns, as one JSON object; a refusal
prints `{"detail", "code", "status"}` and exits 1. Without `--json`, `results`,
`status --reaction`, `status --operation` and `status --view` print the same object indented.

### REST API

The controller exposes a JSON API on the same port as the dashboard.
Every call carries an API key. The shortest path:

```bash
export AUTODFT_API_KEY=adft_7Kq2XnR4...

curl -X POST http://localhost:8085/api/submit \
     -H "X-AutoDFT-API-Key: $AUTODFT_API_KEY" \
     -H 'Content-Type: application/json' \
     -d '{"smiles": "CCO", "project": "alcohols"}'
```

A full body using every option:

```bash
curl -X POST http://localhost:8085/api/submit \
     -H "X-AutoDFT-API-Key: $AUTODFT_API_KEY" \
     -H 'Content-Type: application/json' \
     -d '{
           "smiles": "c1ccc(O)cc1",
           "project": "phenols",
           "priority": 20,

           "request_t1":  true,
           "request_ox":  true,
           "request_red": true,
           "skip_confsearch": false,
           "request_singlepoint_vertical_excitations": false,

           "max_conformers_S0": 5,
           "max_conformers_T1": 3,
           "max_conformers_ox": 2,
           "max_conformers_red": 2,

           "header_confsearch_id":   2,
           "header_optimization_id": 3,
           "header_singlepoint_id":  4
         }'
```

For anything library-sized use `POST /api/submit-batch`, which takes the
same options with `smiles` replaced by `smiles_list`. One request, one
transaction, and rejections are reported per SMILES instead of failing the
whole call:

```bash
curl -X POST http://localhost:8085/api/submit-batch \
     -H "X-AutoDFT-API-Key: $AUTODFT_API_KEY" \
     -H 'Content-Type: application/json' \
     -d '{"smiles_list": ["CCO", "c1ccccc1"], "project": "alcohols"}'
```

The endpoint returns `400` with the RDKit reason if the SMILES is
invalid — no row is queued. Submit and submit-batch also answer `400` for a
project name that is not bare (`/` or `:` in it, or anything but 1–64
letters, digits, `.`, `_`, `-`) and for a negative `max_conformers*` (Extend
too; `0` asks for none). Submit-batch and Extend reject an entry over 512
characters on its own, in `rejected`. Validate a SMILES without submitting via
`POST /api/validate-smiles`, or up to 100 in order via
`POST /api/validate-smiles-batch` (`{"smiles_list": [...]}`; a line over 512
characters comes back invalid, more than 100 lines answer 422):

```bash
curl -X POST http://localhost:8085/api/validate-smiles \
     -H "X-AutoDFT-API-Key: $AUTODFT_API_KEY" \
     -H 'Content-Type: application/json' -d '{"smiles":"xxx"}'
# -> {"valid": false, "error": "RDKit could not parse 'xxx'.", ...}
```

Full route list. `{name}` is a project, written `owner:project` in a URL
(a bare name means "mine"). `/api/admin/*` is admin-only; everything else
is either scoped to the caller's own projects or deliberately shared
(the headers library, cluster status, SMILES validation):

| Method | Path                                | Purpose                                                       |
| ------ | ----------------------------------- | ------------------------------------------------------------- |
| GET    | `/`                                 | HTML dashboard (SPA)                                          |
| GET/POST | `/login`                          | sign-in form and its submission — no credential needed        |
| GET    | `/logout`                           | clear the session cookie — no credential needed               |
| GET    | `/api/whoami`                       | the signed-in account and the projects it owns                |
| GET    | `/api/cluster`                      | read-only queue depth + the caller's breaker state (admin: any owner's), for every account |
| GET    | `/api/overview`                     | counts of molecules / tasks / jobs / queue                    |
| GET    | `/api/molecules`                    | list molecules (`?project=&limit=&offset=`)                   |
| GET    | `/api/molecules/{id}`               | full molecule with states / tasks / jobs                      |
| GET    | `/api/tasks`                        | list tasks (`?status=&type=&limit=`); 400 for an unknown status or type |
| GET    | `/api/jobs`                         | newest jobs (`?status=&limit=`): a SLURM state or the group `running`/`pending`; `X-Total-Count` counts all matches |
| GET    | `/api/queue`                        | unstarted entrypoints                                         |
| GET    | `/api/entrypoints/failed`           | entrypoints whose processing raised before any task was made  |
| GET    | `/api/headers`                      | seeded defaults + custom headers (`?kind=…&include_deleted=`) |
| GET    | `/api/advanced-defaults`            | the config's `[advanced.*]` defaults and their allowed values |
| POST   | `/api/headers`                      | create a custom header (admin; 403 otherwise)                 |
| PUT    | `/api/headers/{id}`                 | update text / description / kind / validated (admin)         |
| DELETE | `/api/headers/{id}`                 | soft-delete (admin; blocked by in-flight tasks)               |
| POST   | `/api/validate-smiles`              | validate a SMILES string                                      |
| POST   | `/api/validate-smiles-batch`        | validate up to 100 SMILES in order (used by the live form)    |
| POST   | `/api/submit`                       | submit a new SMILES                                           |
| POST   | `/api/submit-batch`                 | submit many SMILES in one request (see below)                 |
| GET    | `/api/projects`                     | list projects with summary counts                             |
| GET    | `/api/projects/{name}`              | per-project molecules + progress + success rate               |
| GET    | `/api/projects/{name}/molecules-detail` | per-conformer status for every molecule                   |
| GET    | `/api/projects/{name}/sp-energies`  | E of successful singlepoints, G on relaxed ones               |
| GET    | `/api/projects/{name}/sp-densities` | which singlepoints have ElDens/SpinDens cubes to show         |
| POST   | `/api/projects/{name}/densities/{task_id}/{kind}` | one cube, built with orca_plot if needed (503 while busy) |
| GET    | `/api/projects/{name}/tasks/{task_id}/files/{out\|xyz}` | a successful opt's/SP's `.out`, an opt's final `.xyz` |
| GET    | `/api/projects/{name}/state-analysis` | triplet / redox / reorganisation energies                   |
| POST   | `/api/projects/{name}/state-analysis/export` | the same, as a multi-sheet XLSX (background job)    |
| GET    | `/api/projects/{name}/photophysics` | UV/Vis, IR, NMR and ESD results per molecule (`?molecule_id=`) |
| GET    | `/api/projects/{name}/methods`      | headers, settings, cutoffs, ORCA inputs, pipeline config      |
| GET    | `/api/projects/{name}/extend-info`  | what the project's molecules already have (for Extend)        |
| POST   | `/api/projects/{name}/extend`       | add categories / states to the project's molecules            |
| POST   | `/api/projects/{name}/export`       | trigger CSV/JSON/files/photophysics/reactivity export (`?format=&all_conformers=&keep_gbw=`) |
| POST   | `/api/projects/{name}/archive`      | **destructive**: the export tree, then wipe `comp_data`        |
| GET    | `/api/projects/{name}/jobs`         | the project's background jobs (exports, archive), newest first |
| GET    | `/api/jobs/{id}`                    | one background job                                            |
| GET    | `/api/jobs/{id}/download`           | the file a finished export produced                           |
| GET    | `/api/projects/{name}/wipe-preview` | what a project wipe would delete — counts only                |
| POST   | `/api/projects/{name}/wipe`         | **destructive**: a project's rows, `comp_data`, exports        |
| GET    | `/api/molecules/{id}/wipe-preview`  | what a molecule wipe would delete — counts only               |
| POST   | `/api/molecules/{id}/wipe`          | **destructive**: one molecule's rows and files                 |
| GET    | `/api/wipe-status`                  | progress of a deletion still running in the background        |
| GET    | `/api/admin/circuit-breaker`        | per-owner breaker states with the failure ratios behind them (admin) |
| POST   | `/api/admin/circuit-breaker/reset`  | clear one owner's breaker (body `{"owner": …}`) or all, and resume their submissions (admin) |
| GET    | `/api/admin/submission-hold`        | whether submission is paused by hand (admin)                  |
| POST   | `/api/admin/submission-hold`        | pause `sbatch` submission (`{"reason": …}`); results keep being processed (admin) |
| POST   | `/api/admin/submission-hold/release`| resume submission on the next tick (admin)                    |
| GET    | `/api/admin/reset-preview`          | everything a database reset would delete — row counts, no files |
| POST   | `/api/admin/reset-database`         | **destructive**: every pipeline table and data directory       |
| GET    | `/api/admin/disk-usage`             | the last disk measurement, or `null` — never starts one (admin) |
| POST   | `/api/admin/disk-usage`             | measure the data directory on a background thread (admin)     |
| GET    | `/api/admin/users`                  | list accounts                                                 |
| POST   | `/api/admin/users`                  | create an account; the response carries its API key, once     |
| POST   | `/api/admin/users/{name}`           | deactivate / reactivate (`?active=false`)                     |
| POST   | `/api/admin/users/{name}/rotate-key`| new key; the old one and its sessions stop working immediately |
| POST   | `/api/admin/projects/{name}/reassign`| move a project, its job rows and export directory to another owner (409 while a job runs or if the target exists) |

### Accounts

One **admin** account reaches everything. Every other account is a
**user**: one API key, their own projects, nothing else. Users sign in
with username + API key, submit with the key in `X-AutoDFT-API-Key`, and
see only their own work. The `author` on a submission is always the
calling account's username and is not editable by anyone, admin included.

Projects are namespaced per owner — stored as `owner/project`, written
`owner:project` in a URL, and submitted as a bare name that lands in the
caller's namespace. Two people can each have a `screening`.

Every caller presents a key that names them. Full detail, including account
management, is in [`docs/API.md`](docs/API.md) §0.

End to end, as a new user (`$K` is the key admin handed you):

```bash
K="X-AutoDFT-API-Key: adft_7Kq2XnR4..."
H="http://localhost:8085"

# 1. who am I?
curl -s -H "$K" $H/api/whoami            # -> {"username":"alice", ...}

# 2. submit — the bare project name lands in your namespace
curl -s -X POST -H "$K" -H 'Content-Type: application/json' \
     -d '{"smiles":"CCO","project":"screening"}' $H/api/submit

# 3. find it — the listing shows the qualified name. It appears once the
#    controller has expanded the entrypoint into a molecule; until then
#    the project is only in /api/whoami.
curl -s -H "$K" $H/api/projects          # -> [{"name":"alice/screening", ...}]

# 4. read it — ':' replaces '/' in the URL (a bare name means yours)
curl -s -H "$K" "$H/api/projects/alice:screening"

# 5. export it — writes <export_data>/alice/screening/screening.csv
curl -s -X POST -H "$K" \
     "$H/api/projects/alice:screening/export?format=csv"
```

Every wipe and the database reset require an exact confirmation string
(the qualified project name, the molecule's SMILES, or `RESET THE
DATABASE`), refuse to run while another one is in flight (409), while
the project (any project, for the reset) has an export or archive running
(409), or while one of its jobs is mid-`sbatch` with no SLURM id to cancel
yet (409). That clears within a tick, but a claim a crash left `SUBMITTING`,
or a job whose `sbatch` reported failure, blocks the wipe of its project,
the wipe of its molecule and the reset until the controller has run again
and resolved it. The rows go first; the jobs SLURM still has are then
`scancel`ed (given up after 60 s, which the response's `scancel_warning`
names), and only then the files are renamed aside and unlinked on a
background thread, so the request returns in well under a second while a
project-sized deletion runs for minutes — poll
`GET /api/wipe-status` for that. `POST /api/projects/{name}/archive` takes the
same `confirm` (the qualified project name; 400 without it), and the Export
and Delete dialog asks for the name to be typed back.

Field-level reference for each endpoint, including every option of
`POST /api/submit`, is in [`docs/API.md`](docs/API.md).

### Python

For embedded use, call the verbs of `autodft.service` that the REST routes
and the CLI call, on the controller host only — see
`examples/01_submit_via_python.py`, which opens the database through
`examples/_database.py`: like the CLI, it exits when `controller.lock`
names another host. Register the settings first: every verb reads them, and
with none registered it raises instead of guessing a database.

```python
from autodft import service
from autodft.api.identity import Identity, local_admin
from autodft.config import load_settings, set_active_settings

set_active_settings(load_settings("config/reaction.toml"))
alice = Identity(username="alice", is_admin=False, user_id=2)
service.submit(alice, service.Submission(smiles_list=["CCO", "CCN"], project="alcohols"), dry_run=True)
service.submit(alice, service.Submission(project="alice/alcohols", extend=True, request_t1=True))
service.status(local_admin(), project="alice/alcohols")
service.export(local_admin(), "alice/alcohols", "csv", wait=True)        # in this process
service.rerun(local_admin(), task_id=42, force=True, dry_run=True)
service.cancel(local_admin(), molecule_id=7)                              # a preview; confirm= deletes
```

| Verb | Does |
| --- | --- |
| `submit(caller, spec, dry_run=False, atomic=False)` | molecules (`smiles`/`smiles_list`), an Extend (`extend`) or TS reactions (`reactions`); `atomic` refuses the whole batch when any line is refused |
| `status(caller, project=, molecule_id=, reaction_id=, operation_id=, view=)` | overview, project detail (`view` `molecules`, `extend`), molecule, reaction, background export |
| `search(caller, kind, ...)` | projects, molecules, tasks, jobs, queue, failed_submissions, operations, reactions, headers |
| `results(caller, project, view, ...)` | conformers, energies, densities, state_analysis, photophysics, methods, file (of a task, a reaction's `reaction_id` or an export's `operation_id`) |
| `export(caller, project, format, archive=, confirm=, wait=, output=)` | a background export or Export and Delete; `wait` runs it here, and it and `output` are admin's |
| `rerun(caller, task_id=, project=, reaction_id=, force=, dry_run=)` | reset a task, requeue failed tasks, retry a reaction |
| `cancel(caller, molecule_id=, project=, reaction_id=, confirm=, dry_run=True)` | wipe a molecule or project, delete a reaction |

Each returns JSON-serialisable data and raises `autodft.refusals.Refused`
(`detail`, `code`, `status`) for a request it declines. `results(view="file")` may
also raise `densities.CubeError` (a 500 over REST) when `orca_plot` cannot build a cube.

### MCP

The seven verbs are also [MCP](https://modelcontextprotocol.io) tools, served by the
dashboard's server at `/mcp` (streamable HTTP, stateless, JSON responses). To enable it,
install the extra and switch it on, then restart the controller:

```bash
pip install -e ".[mcp]"        # the official MCP SDK (mcp==2.3.0) and the webapp
```

```toml
[api]
mcp = true
```

Every request carries an API key (`X-AutoDFT-API-Key` or `Authorization: Bearer`);
the session cookie is not accepted there, and a request with a foreign `Origin` header
is refused (403). A missing key is a plain 401 without `WWW-Authenticate`: there is no
OAuth, so configure the client with the key header rather than letting it discover a login. The key's user is the caller of every tool
and is never a tool argument, so a user sees only their own projects and admin-only
arguments stay admin's. For example, with Claude Code:

```bash
claude mcp add --transport http autodft http://<controller>:<port>/mcp \
    --header "Authorization: Bearer <your API key>"
```

| Tool | Hint | Notes |
| --- | --- | --- |
| `submit(spec, dry_run, atomic)` | write | `spec` is the `Submission` (molecules, Extend or reactions) |
| `status(project, molecule_id, reaction_id, operation_id, view)` | read-only | poll an export or archive with `operation_id` |
| `search(kind, project, status, type, task_id, limit, offset)` | read-only | `status` and `type` are enums; `limit` 1-500 |
| `results(project, view, ..., offset, max_bytes)` | read-only | `view="file"` returns the content (256 KiB per call by default, up to 1 MiB, an xlsx base64), not a server path; a text page ends on a whole character, so `offset + length` is the next |
| `export(project, format, all_conformers, keep_gbw, archive, confirm)` | destructive | always in the background; fetch the file with `results(view="file", operation_id=)` |
| `rerun(task_id, project, reaction_id, all_projects, force, dry_run)` | destructive | tasks are admin's |
| `cancel(molecule_id, project, reaction_id, confirm, dry_run, delete_exports)` | destructive | a preview unless `dry_run=false` with the confirmation |

A refusal is an error result whose structured content is `{"detail", "code", "status"}`;
any other failure has code `internal`; invalid arguments (a bad enum, `max_bytes` over
the cap) are the SDK's plain-text error results. There is no stdio server: one would be a second
process on the database, outside the controller's locks, so local clients connect to
`/mcp` as well.

---

## Transition states

Pick one or two finished species of a project as reactants and one or two as
products (Project Overview → Transition states, `POST /api/projects/{name}/ts`
or `autodft submit --reactants … --products …`); the controller maps the atoms, builds the endpoint
complexes, runs NEB-TS at g-xTB (GFN2-xTB as fallback), OptTS + Freq and IRC
at the species' own opt header, TS conformers by constrained GOAT and their
singlepoints, and reports forward and reverse ΔE‡/ΔG‡ (with the 1 atm → 1 M
correction on two-species sides of solvated families). All species share one
method family and ORCA version; metals, more than 3 + 3 bond changes, single
atoms, MECPs and broken-symmetry singlets are out of scope. A reaction cost
9-22 core-hours in the pilot. Stages, gates, retries, barrier rules, exports,
costs and limits: [docs/TRANSITION_STATES.md](docs/TRANSITION_STATES.md).

## Monitor

The CLI talks to the database directly, with no account behind it, so
`--project` wants the **qualified** name (`admin/phenols`, not
`phenols`) — that is the string stored on every molecule. Each command
reads the database of `--config`, by default the checkout's
`config/reaction.toml`. They, and every writing command, exit 1,
naming the host, when `<data_path>/controller.lock` says the controller runs on
another host: the SQLite database on NFS may be opened from one host only.
Without a lock file they proceed:

```bash
autodft status                                   # totals
autodft search queue                             # waiting entrypoints, most urgent first
autodft search molecules --project admin/phenols
autodft status --molecule 42                     # one molecule's full tree
autodft search tasks --status pending
autodft search jobs --status RUNNING
autodft status --project admin/phenols           # submission / success rate
autodft results --project admin/phenols --view energies --json
```

Or hit the same data over HTTP (`/api/overview`, `/api/tasks?status=…`,
`/api/entrypoints/failed`, …) — see `examples/03_monitor_progress.py`.

---

## Export

Exports are written under `<export_data>/<owner>/<project>/`, and the
CLI takes the qualified project name.

Energy summary:

```bash
# CSV — default destination is <export_data>/admin/phenols/phenols.csv
autodft export --project admin/phenols --config config/reaction.toml

# JSON, all conformers, custom path
autodft export \
    --project admin/phenols --format json --all-conformers \
    --output /tmp/phenols.json --config config/reaction.toml
```

A CSV or JSON export with no results to write prints "Nothing to export" and
removes the old file at the target path; the API job answers the same, with no
download. The command refuses an archived project, whose kept files are the
only copy. Every `export` exits 1 while the project has an archive or
export job running: both write its export directory.

The export tree (summary files and `molecules/<id>/<state>/conf<N>/…`, as
"Export Project" writes it):

```bash
autodft export --format files \
    --project admin/phenols --config config/reaction.toml [--all-conformers] [--keep-gbw]
# -> /mnt/share/dft_calculations/autodft_data/export_data/admin/phenols/
```

Or click **Project Overview → Export Project** in the dashboard, which calls
`POST /api/projects/{name}/export?format=files` and writes into the same
`<export_data>/<owner>/<project>/`.

Programmatically (see `examples/04_export_results.py`):

```python
from autodft import service
from autodft.api.identity import local_admin

# In this process; returns the finished Operation, its result the written path.
service.export(local_admin(), "admin/phenols", "csv", wait=True)
service.export(local_admin(), "admin/phenols", "files", keep_gbw=True, wait=True)  # -> <export_data>/admin/phenols/
```

---

## Failure handling

The pipeline is built to **fail loudly**, not silently:

* SMILES that RDKit/OpenBabel can't turn into a 3-D geometry mark their
  entrypoint with `processing_error` and appear on
  `/api/entrypoints/failed` and the dashboard's "Failed Entrypoints"
  widget. The controller never silently retries them.
* A task normally transitions to `failed` after `pipeline.max_attempts`
  unsuccessful jobs. Before that it remains `pending` while retries are
  still possible — that's what the "Pending" card counts. A job uses an
  attempt when:
  * ORCA's checks fail on its output, or SLURM ends it (`FAILED`,
    `TIMEOUT`, `OUT_OF_MEMORY`, `CANCELLED`, …);
  * 3 consecutive sbatch rejections of its script (an error not on the
    transient list) fail it as `sbatch rejected 3 times`. Transient errors
    (timeouts, slurmctld unreachable, munge/authentication, submit limits)
    are retried for free, and a tick in which every sbatch failed is taken
    as an outage and counts no rejection. A job is marked `SUBMITTING`
    before its sbatch; one a crash leaves so is looked up in SLURM on the
    next tick and adopted, or submitted if SLURM never got it;
  * it is in a SLURM state the pipeline does not know:
    `Unrecognised SLURM state <state>`;
  * neither sacct nor squeue knows its job id on two polls running:
    `SLURM has no record of the job`.
* A task fails at once, without using its remaining attempts, when:
  * its pending job is unsatisfiable: the squeue Reason says the request
    can never run (`PartitionConfig`, `PartitionTimeLimit`,
    `MaxMemPerLimit`, `BadConstraints`, `DependencyNeverSatisfied`). The
    job is scancelled and fails as `unsatisfiable: <Reason>`. If more than
    ten pending jobs show the same Reason in one tick, it is taken as a
    cluster-side change: nothing is cancelled and a critical is logged;
  * the same failure would repeat on every retry (`Excited Root`,
    `LibXC Needed`, `S1 Stays Bound`, `g-xTB Unavailable (ran GFN2-xTB)`:
    a conformer search that asked for `--gxtb` or `GXTB` ran an xtb without
    g-xTB, which falls back to GFN2-xTB silently, see "ORCA versions");
  * a failure no retry strategy changes repeats after one unchanged rerun:
    the job's input, geometry, resources and time limit are what the last
    two failed attempts ran, both failing the same checks
    (`<checks> again after an unchanged rerun`). `Crashed`, `Stalled`,
    `Copy-back` and free-text reasons keep rerunning until the attempts run
    out;
  * building its job fails the same way every time: its state or input
    geometry is missing, its charge/multiplicity cannot be resolved, its
    header conflicts with a category's blocks, it runs NBO while
    `[orca].nbo_exe` is not configured, or its ESD rate inputs cannot be
    built. The reason is the `fail_reason` of a failed job without a
    folder. A failed copy of an ESD rate job's Hessians costs one attempt
    instead (the file system may recover);
  * an NMR MP2-memory retry is already at its cap and would rerun the
    failed job unchanged (`MP2 response memory cap reached`);
  * building its job raised 10 consecutive times
    (`Job build failed 10 times: …`). A failed build costs no attempt;
  * its project is archived: the project's created and pending tasks fail
    as `project archived`, which the circuit breaker does not count.

Check names a job can fail on besides ORCA's own include:

* `NBO Results`: any singlepoint whose input runs NBO is judged by its NPA
  summary, and by its Wiberg indices when `BNDIDX` is asked for (it replaces
  `Reactivity: NBO missing`; an NBO-category energy singlepoint now fails on
  it too). The retry gives NBO `MEMORY=6gb`, then twice the last, within
  half the job's `--mem`;
* `Copy-back`: `submit.cmd` could not copy `output.out`/`input.xyz` back
  from the node's scratch. The scratch directory is kept on the node; the
  job's `slurm-*.err` names it. Rerun unchanged.

An ESD molecule whose rate inputs failed or dissociated settles instead of
waiting: the S1 state's metadata records them under `esd_skipped`, and the
join reopens when such an input is requeued or reset.

A retry after an abnormal termination, timeout or SLURM kill runs on
`pipeline.retry.increased_nprocs` cores or the job's own, whichever is more,
and `increased_time_limit` unless the stage's is longer. It keeps the job's
`%maxcore`. A memory failure (`OUT_OF_MEMORY` or an ORCA out-of-memory
message) instead keeps the job's cores and time limit and raises `%maxcore`
to `increased_mem_per_core` (at most 2500 MB), or 1.5× the job's own when
that is already as high. `max_mem_per_job_mb` (unset: 400 GB) bounds that
rise, and the extra cores of other retries, never below the job's own.
No retry lowers a job's cores or `%maxcore`.
SLURM's `--mem` is cores × (`%maxcore` + 50 MB) on a first attempt. Every
retry keeps the previous job's margin over that (its `--mem` ÷ its cores ×
(`%maxcore` + 50)) and applies it to the new cores × (`%maxcore` + 50); an
`OUT_OF_MEMORY` retry multiplies the margin by 1.25 first (1.25×, 1.5625×, …).
NMR MP2-memory retries keep it too. `--mem` stays within the same ceiling,
for MP2-memory retries too.

An optimisation with an imaginary mode is retried with TightSCF and
`%geom Convergence Tight` from the seed geometry; from the third attempt on,
the last attempt's final geometry is displaced
`pipeline.optimization.displacement` Å (0.1) along its lowest imaginary mode.
An output with several frequency blocks is judged on the last.

Each retried job records which strategies changed its `input.inp` or
`submit.cmd`, and the lines they changed, in `computation_jobs.retry_actions`;
the molecule detail, the exports' `retry_actions` column and `molecule.json`
and the Methods page (retries per strategy) show it.

Recovering:

```bash
# each with --config config/reaction.toml
autodft rerun --task 17                              # failed task to 'created'
autodft rerun --task 17 --force                      # re-run in any status
autodft rerun --project admin/phenols                # bulk requeue (--all: every project)
autodft rerun --reaction 5                           # failed TS reaction, from its failed stage
autodft admin cleanup --days 30                      # purge old completed entrypoints
```

A requeued task gets a fresh set of `pipeline.max_attempts` attempts; its
earlier attempts stay in the job history but no longer count towards failing
it again, and a success among them no longer counts either. A job of the old
run that was built but never sent is marked `superseded by a reset`.

`rerun --task` refuses a task that is not `failed`. With `--force` it takes any
status, e.g. an optimisation to redo with an imaginary mode, and deletes the
task's jobs and every task built on its results: its singlepoints, category
singlepoints and ESD rate tasks, recursively, with their jobs, results,
geometries and folders under `comp_data`. A reset ESD seed (S0*) also
deletes the S1/T1 work and seeds ESD again. Resetting any other S0
conformer's optimisation does not pick S0* again, even if the new energy
would make that conformer the lowest. Once the new job succeeds, the
follow-ups are created again from its geometry.

`rerun --task` refuses, and `rerun --project`/`--all` skips, a task with a job that
SLURM may be running: pending or running, claimed for sbatch (`SUBMITTING`),
or left by an sbatch that reported failure but may have been accepted. Both
also wait for a job that finished in SLURM but has not been judged yet
(next tick). `--force` deletes such a finished job, but refuses when SLURM
may be running a job of any task it would delete. The check and the changes
run under one database write lock, so the controller cannot submit a job in
between. A `SUBMITTING` claim left by a crash blocks a reset or requeue of
its task, and an archive of its project, until the controller runs again and
releases it.

`rerun --task` (with or without `--force`) refuses, and a bulk rerun skips
and counts, a task of an archived project, which nothing can re-run, and of a
project with an archive or export job running.

For an entrypoint that failed before being expanded (e.g. bad SMILES),
fix the SMILES and resubmit; the original `processing_error` row stays
in the queue history for auditing.

---

## Examples

The `examples/` directory contains runnable scripts:

Each file is a normal Python module: configuration lives in named
constants at the top (server URL, project name, etc.), the work is
factored into importable helper functions, and an
`if __name__ == "__main__":` block runs a demo. Use them as starting
points for your own scripts.

| File                          | What it shows                                                    |
| ----------------------------- | ---------------------------------------------------------------- |
| `01_submit_via_python.py`     | `submit()` and `header_by_description()` over `service.submit` and `service.search`; every option of `POST /api/submit`, with its checks; a dry-run pre-flight. |
| `02_submit_via_rest_api.py`   | `submit()`, `validate_smiles()`, `list_headers()`, `overview()`, `queue()`, `failed_entrypoints()`. Stdlib-only HTTP client. |
| `03_monitor_progress.py`      | `snapshot_via_db()`, `snapshot_via_api()`, `watch()`. The `autodft.service` read verbs in-process, and the REST routes that call them. |
| `04_export_results.py`        | `project_progress()` (`service.status`), `export_summary()`, `export_files()`, `archive()` — `service.export(wait=True)`. `archive()` refuses while a controller holds the lock or anything of the project is in flight; use 05 then. |
| `05_export_via_rest_api.py`   | `list_projects()`, `inspect_project()`, `export_project()`, `archive_project()` — same operations over the REST API. |

Each script is documented. 01, 03 (`snapshot_via_db()`) and 04 open the
database through `_database.py` and run only on the controller host.

---

## Project layout

```
autodft/
├── config/
│   ├── default.toml      framework defaults (do not edit)
│   └── reaction.toml     production config (data_path + [orca.versions])
├── autodft/
│   ├── api/              FastAPI routes + SPA dashboard
│   ├── cli/              Typer commands (submit / run / status / admin)
│   ├── engine/           pipeline loop + state machine + SLURM scheduler
│   ├── extraction/       PipelineExtractor (CSV / JSON / files)
│   ├── models/           SQLModel tables
│   ├── qm/orca/          ORCA input/output + seeded default headers
│   ├── accounts.py       users, API keys, project ownership, migration
│   ├── paths.py          project-name validation + safe export paths
│   ├── config.py         Settings dataclasses + TOML/env loader
│   └── db.py             SQLite engine + sessions + header seed
├── docs/                 API.md (REST reference), PHOTOPHYSICS.md (categories)
├── examples/             see table above
└── tests/                pytest suite
```
