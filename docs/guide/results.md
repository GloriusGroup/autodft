# Results and exports

## Dashboard

Open `http://<host>:<port>/` and sign in. Everything is filtered to your
account; admin sees all of it.

| Page | Shows |
| --- | --- |
| **Job Submission** | the submission form, with a live SMILES check |
| **Current Status** | queued, pending, running and failed counts, the SLURM queue, and submissions that could not be expanded |
| **Project Overview → Summary** | progress and success rate of one project, and the export buttons |
| **→ Molecules** | per-conformer status with the structure; tick **Show energies**, **Show densities** (3D cube viewer) or **Show downloads** (`.out`, `.xyz`) |
| **→ State Analysis** | triplet energies, redox free energies and potentials, reorganisation energies; XLSX download |
| **→ Photophysics** | UV/Vis, IR, NMR, ESD and NBO, see [Photophysics](photophysics.md) |
| **→ Transition states** | reactions and barriers, see [Transition states](transition-states.md) |
| **→ Methods** | headers, every setting and its source, the full ORCA input of every job type, retries per strategy |
| **Headers** | the header library (editing is admin's) |
| **Admin** | wipe a project or molecule; for admin also users, the submission hold, the failure breaker and the database reset |

**State Analysis.** E vs SCE is given only when the optimisation and
singlepoint of both states ran in MeCN; otherwise you get ΔG and a note.
Signs: `ox.dG = G(ox) − G(S0)`, `red.dG = G(S0) − G(red)`, and
E vs SCE = ΔG (eV) − 4.42 V (absolute SCE in MeCN).

## Command line

The read commands default to the checkout's `config/reaction.toml`. They take
the **qualified** project name.

```bash
autodft status                                   # your totals
autodft status --project admin/phenols           # progress and success rate
autodft status --project admin/phenols --view molecules   # per-conformer status
autodft status --molecule 42                     # one molecule's states, tasks and jobs
autodft search projects
autodft search molecules --project admin/phenols
autodft search tasks --project admin/phenols --status failed
autodft search jobs --status RUNNING
autodft search queue                             # waiting submissions, most urgent first
autodft search failed_submissions                # SMILES that could not be expanded
```

`results` returns a project's data as the dashboard shows it:

```bash
autodft results --project admin/phenols --view energies
autodft results --project admin/phenols --view state_analysis --json
autodft results --project admin/phenols --view photophysics --molecule 42
autodft results --project admin/phenols --view file --task 1234 --file out
```

Views: `conformers`, `energies`, `densities`, `state_analysis`,
`photophysics`, `methods`, `file`. `--json` prints exactly what the
underlying call returns.

## Exports

```bash
autodft export --config config/reaction.toml --project admin/phenols                  # CSV
autodft export --config config/reaction.toml --project admin/phenols --format json --all-conformers -o /tmp/phenols.json
autodft export --config config/reaction.toml --project admin/phenols --format files --keep-gbw
```

Files go to `<export_data>/<owner>/<project>/` unless you pass `--output`.

| Format | Writes |
| --- | --- |
| `csv` | `<project>.csv`: energies of the reported (lowest) conformer per state |
| `json` | `<project>.json`: the same as JSON |
| `xlsx` | `<project>_state_analysis.xlsx` |
| `photophysics` | `<project>_photophysics.xlsx` and `.json` |
| `reactivity` | `<project>_reactivity.xlsx` and `.json`: sheets `molecular`, `atomic`, `wiberg` |
| `files` | the full export tree, as **Export Project** writes it |

`--all-conformers` includes every valid conformer instead of only the
reported one. `--keep-gbw` (files only) also copies singlepoint `.gbw` files.

The export tree:

```
<export_data>/<owner>/<project>/
  <project>.csv                  # reported conformer per state
  <project>_all_conformers.csv   # every conformer, excluded ones with the reason
  <project>_state_analysis.xlsx
  <project>_photophysics.xlsx    # with .json, if the project has photophysics molecules
  <project>_reactivity.xlsx      # with .json, if the project has Reactivity molecules
  molecules/<mol_id>/
    molecule.json                # SMILES, states, reported conformer, task IDs
    S0/conf1/opt.inp opt.out opt.xyz sp.inp sp.out vert_ox.* uvvis.* nmr.* ...
    T1/ ox/ red/ ...
```

Only the final files of each successful task are copied. A conformer with an
imaginary mode below its cutoff gets no folder and is named in the
all-conformers CSV. The CSVs carry the ORCA release of each job
(`orca_version`) and the retry strategies behind each number
(`retry_actions`).

## Export Project, Export and Delete, Delete Project

The project page has three buttons:

| Button | Writes the export | Deletes `comp_data` | Database rows | Afterwards |
| --- | --- | --- | --- | --- |
| **Export Project** | yes | no | kept | live |
| **Export and Delete** | yes | yes | kept, molecules archived | read-only history |
| **Delete Project** | no | yes | deleted | gone |

**Export and Delete** (REST `POST /api/projects/{name}/archive`) stops new
jobs for the project, waits until every running job has finished and been
judged, writes the export tree, then deletes each molecule's raw folder. The
project stays browsable but cannot be exported again in `csv`, `json`, `files`
or `reactivity`. It is refused for `admin/default`, for an archived project,
and while an NMR reference it needs is pending. An archive cut short can be
re-run safely. Type the project name to confirm.

**Delete Project** is the same as `autodft cancel --project`. See
[Submitting](submitting.md#rerun-and-cancel).

## Over REST

Exports run as background jobs:

```bash
curl -s -X POST -H "X-AutoDFT-API-Key: $AUTODFT_API_KEY" \
     "http://localhost:8085/api/projects/alice:screening/export?format=csv"
# -> 202 with {"job": {"id": 42, ...}}
curl -s -H "X-AutoDFT-API-Key: $AUTODFT_API_KEY" http://localhost:8085/api/jobs/42
curl -s -OJ -H "X-AutoDFT-API-Key: $AUTODFT_API_KEY" http://localhost:8085/api/jobs/42/download
```

The scripts in `examples/` show the same over Python and REST.
