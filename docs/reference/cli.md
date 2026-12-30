# CLI reference

```bash
autodft [-v | --verbose] COMMAND [OPTIONS]
```

`-v` logs at debug level. `autodft COMMAND --help` prints the options of a
command. The top level has seven verbs; `admin` holds the controller and the
operator's commands. There are no aliases. `python -m autodft` runs the same
CLI.

Common rules:

- `--config` is required by every command that writes or serves the
  database (`submit`, `export`, `rerun`, `cancel`, every `admin` command).
  `status`, `search` and `results` default to `config/reaction.toml` of the
  checkout they run from, so pass `--config` to them too when you use your
  own file.
- Every command, `admin run` included, exits 1 when
  `<data_path>/controller.lock` names another host.
- `--project` takes the qualified `owner/project`. A bare name that matches no
  project exits 1. A qualified name is not checked: one that matches nothing
  (a typo, or a project with nothing in it yet) reads as an empty project and
  exits 0, as MCP `status` does. Only `submit` puts a bare name into
  `--user`'s namespace.
- `--json` prints exactly what the underlying `autodft.service` call returns.
  A refusal prints `{"detail", "code", "status"}` and exits 1.
- `--dry-run` checks and plans, writing nothing.

## submit

Queue molecules, an Extend or TS reactions: all, or none if any is refused.
See [Submitting](../guide/submitting.md).

| Option | Meaning |
| --- | --- |
| `--project` | project; bare, it lands in `--user`'s namespace (required) |
| `--smiles` / `--file` | one SMILES, or a CSV (`smiles` column with a header row, else the first column) |
| `--extend` | add the requested states and categories to the project's molecules (all, or `--smiles`/`--file`) |
| `--reactions` | TS reactions CSV: `reactants`, `products`, optional `multiplicity`, `mapped_smiles` |
| `--reactants`, `--products`, `--mult`, `--mapped-smiles` | one TS reaction from state IDs |
| `--user` | account to submit as (default `admin`); `--extend` and TS reactions reach only its own projects (else 404 `not_found`), admin reaches every one |
| `--priority` | 1–1000, higher first (default 10) |
| `--request-t1`, `--request-ox`, `--request-red` | extra states |
| `--skip-confsearch`, `--seed-from-s0`, `--verticals-lowest-s0` | conformer-search shortcuts |
| `--max-conformers-s0`, `-t1`, `-ox`, `-red` | conformers per state (default 1) |
| `--conformer-diversity-window` | kcal/mol window for diverse conformers |
| `--sp` / `--no-sp` | energy singlepoints (on); with `--extend`, `--sp` adds them where they did not run |
| `--vert-ex` / `--no-vert-ex` | vertical ox / red / spin-flip singlepoints (on); with `--extend`, the project's unless given |
| `--header-confsearch`, `--header-opt`, `--header-sp` | header files (default: the project's own method family, else GOAT g-xTB, r2SCAN-3c, ωB97X-D3/def2-TZVP) |
| `--imag-freq-tolerance` | cm⁻¹, −300 to 0 (default 0) |
| `--orca-version` | a key of `[orca.versions]` (default: the project's own, else `[orca] default_version`) |
| `--uvvis`, `--uvvis-nroots` (20), `--uvvis-tda` | UV/Vis |
| `--ir` | IR |
| `--nmr`, `--nmr-nuclei` (`H,C,F`), `--nmr-reference` (`chcl3`), `--nmr-method` (`singlepoint`), `--nmr-dh-nprocs` (12), `--nmr-dh-maxcore` (6000) | NMR |
| `--esd`, `--esd-ic`, `--esd-ht`, `--esd-ht-scope` (`all`), `--esd-ht-method` (`sp`), `--esd-temperature` (298.15), `--esd-tn-window` (0.3) | ESD |
| `--densities`, `--no-eldens`, `--no-spindens`, `--density-grid` (75), `--eldens-file`, `--spindens-file` | density cubes |
| `--nbo`, `--nbo-keywords` | NBO 7 |
| `--reactivity` | Reactivity singlepoints |
| `--{opt,sp}-grid`, `--{opt,sp}-scf-convergence`, `--opt-geom-convergence`, `--{opt,sp}-ri`, `--{opt,sp}-aux-basis`, `--{opt,sp}-solvation`, `--{opt,sp}-solvent`, `--{cs,opt,sp}-nprocs`, `--{cs,opt,sp}-maxcore` | Advanced settings; unset method settings take the project's own, else `[advanced.*]`; cores and memory always `[advanced.*]` (time limits: the `[pipeline.*]` stages) |
| `--dry-run`, `--json`, `--config` | |

## status

The overview, or one project, molecule, reaction or export.

| Option | Meaning |
| --- | --- |
| *(none)* | totals of every account (the CLI reads as admin) |
| `--project` | a project's progress |
| `--view` | with `--project`: `summary` (default), `molecules` (per-conformer status) or `extend` (what Extend may add) |
| `--molecule <id>` | a molecule with its states and tasks; with `--json` also each task's jobs |
| `--reaction <id>` | a TS reaction (of `--project` if given) |
| `--operation <id>` | a background export or archive |
| `--json`, `--config` | |

## search

```bash
autodft search KIND [OPTIONS]
```

`KIND` is `projects`, `molecules`, `tasks`, `jobs`, `queue`,
`failed_submissions`, `operations`, `reactions` or `headers`.

| Option | Applies to |
| --- | --- |
| `--project` | molecules, tasks, jobs, queue, failed_submissions; required for operations and reactions |
| `--status` | tasks (`created`, `pending`, `successful`, `failed`), jobs (a SLURM state, or `running` / `pending`), headers (`all` includes deleted) |
| `--type` | tasks (a task type), headers (`confsearch`, `optimization`, `singlepoint`) |
| `--task` | jobs of one task |
| `--limit` (20), `--offset` (0) | paging |
| `--json`, `--config` | |

## results

A project's results as JSON, or where a file is. `--view energies` is keyed by
singlepoint task ID (E in Eh, G for the relaxed ones), without state labels (an
export names the states). `--view file` prints the
file's path and size, not its content (MCP `results` gives its download route).

| Option | Meaning |
| --- | --- |
| `--project` | required |
| `--view` | required: `conformers`, `energies`, `densities`, `state_analysis`, `photophysics`, `methods` or `file` |
| `--molecule` | `conformers`, `photophysics`: one molecule |
| `--task` | `conformers`: one task; `file`: the task whose file to show |
| `--file` | with `--view file`: `out`, `xyz`, `eldens`, `spindens` (of `--task`), or `out`, `mep`, `irc`, `interp` (of `--reaction`) |
| `--reaction` | `file`: of this reaction |
| `--operation` | `file`: the file of a finished export |
| `--json`, `--config` | |

## export

Export a project in this process.

| Option | Meaning |
| --- | --- |
| `--project` | required |
| `--format` | `csv` (default), `json`, `files`, `xlsx`, `photophysics`, `reactivity` |
| `--output`, `-o` | csv/json: the file (default `<export_data>/<owner>/<project>/<project>.<format>`); files: the export root (default `<export_data>`) |
| `--all-conformers` | every conformer, not only the reported one; csv/json go to `<project>_all_conformers.<format>` |
| `--keep-gbw` | files: also copy singlepoint `.gbw` files |
| `--json`, `--config` | |

Export and Delete is not on the CLI; use the dashboard, REST or MCP.

## rerun

Give exactly one of `--task`, `--project`, `--reaction` or `--all`.

| Option | Meaning |
| --- | --- |
| `--task <id>` | a failed task back to created |
| `--force` | with `--task`: any status; deletes its jobs and everything built on its results |
| `--project` | every failed task of the project |
| `--reaction <id>` | a failed TS reaction, restarted at its failed stage |
| `--all` | every project's failed tasks |
| `--dry-run`, `--json`, `--config` | |

## cancel

Delete a molecule, a project or a TS reaction. Without `--confirm` it shows
what would go and the confirmation to type.

| Option | Meaning |
| --- | --- |
| `--molecule <id>` | a molecule; confirm with its SMILES |
| `--project` | a project; confirm with `owner/project` |
| `--reaction <id>` | a TS reaction with its host; confirm with the reaction SMILES |
| `--confirm` | the confirmation string; deletes |
| `--delete-exports` | with `--project`: the export folder too |
| `--json`, `--config` | |

## admin

| Command | Options |
| --- | --- |
| `admin run` | `--scheduler slurm` (default) or `local`, `--once` (one tick) |
| `admin init-db` | |
| `admin list-users` | |
| `admin rotate-key USERNAME` | |
| `admin backfill-results` | `--project` |
| `admin cleanup` | `--days` (30); deletes expanded and failed submissions older than that |

All take `--config` (required). See [Operations](../operations.md#admin-commands).
