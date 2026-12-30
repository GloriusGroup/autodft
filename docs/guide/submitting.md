# Submitting

You can submit from the dashboard (**Job Submission**), the CLI
(`autodft submit`), the REST API (`POST /api/submit`, `/api/submit-batch`), MCP
(the `submit` tool) or Python (`autodft.service.submit`). All of them run the
same checks and queue the same work. This page uses the CLI; every flag maps
to a REST field of the same meaning (table at the end).

## Projects

A project groups molecules. You send a **bare** name; it is stored in your
namespace as `owner/project`, so two users can each have a `screening`.

```bash
autodft submit --config config/local.toml --smiles CCO --project screening              # admin/screening
autodft submit --config config/local.toml --smiles CCO --project screening --user alice # alice/screening
```

The CLI has no API key, so `--user` (default `admin`) names the account; it
must exist. Over
REST and MCP the key's owner is the account. Names are 1–64 letters, digits,
`.`, `_` or `-`. `reference_systems` is reserved for the NMR references.

Every other command takes the **qualified** name, e.g.
`--project alice/screening`. In a URL it is written `alice:screening`.

## SMILES rules

- At most 512 characters. Charge comes from the formal charges.
- **Radicals: one dot per bracketed atom.** Write a radical centre the way
  ChemDraw does, as a bracketed atom (`C[CH2]`, `[O]`, `C[C](C)C`). Each such
  atom counts as one unpaired electron, whatever valences it leaves open; the
  open valences are filled with hydrogen. Multiplicity is the number of
  radical centres plus one.
- A **diradical** (two centres) runs as a triplet only. T1, ox and red are
  refused for it. Three or more centres give a warning: pin the hydrogens
  (`[CH2]`) on atoms that are not meant to be radicals.
- **Single atoms and atomic ions** (`[F-]`, `[Na+]`, `[Cl]`, `[Ar]`) are
  accepted with a warning. They skip the conformer search, their
  "optimisation" runs as a frequency job, and ESD and IR are refused. A bare
  nucleus (`[H+]`), an open-shell d- or f-block atom or ion (`[Fe+2]`) and an
  atom whose SMILES spin contradicts Hund's rule are refused.
- Check a SMILES without submitting: `POST /api/validate-smiles`, or the live
  check in the dashboard form.

## States

Every molecule gets S0, the state the SMILES describes. Add more with flags:

| Flag | State | Notes |
| --- | --- | --- |
| `--request-t1` | T1 | from a closed-shell singlet only |
| `--request-ox` | ox, charge +1 | |
| `--request-red` | red, charge −1 | |

Each state runs conformer search → optimisation + frequencies → energy
singlepoint. Options that shape this:

| Flag | Default | Effect |
| --- | --- | --- |
| `--max-conformers-s0` / `-t1` / `-ox` / `-red` | 1 | conformers optimised per state |
| `--conformer-diversity-window` | off | keep the lowest plus the N−1 most diverse conformers within this many kcal/mol, instead of the N lowest |
| `--skip-confsearch` | off | optimise the RDKit geometry directly |
| `--seed-from-s0` | off | T1/ox/red skip their own conformer search and start from the lowest S0 conformer |
| `--verticals-lowest-s0` | off | S0's vertical singlepoints run on its lowest conformer only |
| `--no-sp` | on | turn off the energy singlepoints (and with them the verticals) on each optimised state |
| `--no-vert-ex` | on | turn off the vertical ox / red / spin-flip singlepoints on each optimised state |
| `--imag-freq-tolerance` | 0 | an optimisation with an imaginary mode below this (cm⁻¹, −300 to 0) fails and is retried; exports leave such conformers out |

With or without the window, a conformer within 0.1 Å heavy-atom RMSD
(symmetry-aware) of a lower one already kept is a copy, such as a methyl
rotamer GOAT keeps apart, and is not optimised; a state may end with fewer
than N conformers. This is not an option. Molecules queued before this rule
keep every copy. A comparison that runs over 10 s (very symmetric molecules)
keeps the N lowest (within the window, if one is set).

S1 exists only as part of ESD.

## Methods: headers and Advanced settings

A **header** is the method part of an ORCA input. `init-db` seeds seven:

| ID | Kind | Method |
| --- | --- | --- |
| 1 | confsearch | GOAT GFN2-xTB |
| 2 | confsearch | GOAT g-xTB (default) |
| 3 | singlepoint | ωB97X-D3 / def2-QZVPD |
| 4 | optimization | ωB97X-D3 / def2-SVP (the default before r2SCAN-3c) |
| 5 | optimization | ωB97X-D3 / def2-TZVP |
| 6 | singlepoint | ωB97X-D3 / def2-TZVP (default) |
| 7 | optimization | r2SCAN-3c (default) |

Rows 5 and 6 share their text; a header is matched by text and kind. A
project keeps the IDs its states already hold, so one that ran before kinds
were matched may show the default singlepoint as ID 5.

Default: the project's own method family, else r2SCAN-3c. What a submission
leaves unnamed (a header slot, an Advanced setting, the ORCA version) is taken
from the project when all its molecules (archived ones aside) share it: the
header per slot (a live, method-only header), that stage's Advanced settings
with it, and the ORCA version. A new project, or one that differs there, gets
the defaults, and Methods flags it (mixed headers, mixed Advanced settings,
mixed ORCA releases). The submit form shows what applies
(`GET /api/submit-defaults?project=...`) and sends only what you change.
Extend always runs the project's own. UV/Vis, NMR and the other singlepoint categories stay on the
singlepoint header. ESD optimises S1 at the optimisation header, and ORCA 7
has no TDDFT gradients for r2SCAN-3c: ESD on the default header needs
`--orca-version 6.1` or a hybrid optimisation header (ωB97X-D3/def2-SVP).

Pick a stored header by ID (REST `header_*_id`) or pass a header file
(`--header-confsearch`, `--header-opt`, `--header-sp`). Only admin may send
header text that is not already stored. Only admin creates or edits headers,
in the dashboard's **Headers** page.

Headers hold the method only. Grid, SCF and geometry convergence, RI and
auxiliary basis, solvation, cores and memory are **Advanced settings**, with
defaults from `[advanced.*]` in the config (DEFGRID3, TightSCF, RIJCOSX def2/J,
CPCM(MeCN)). A 3c composite such as r2SCAN-3c brings its own basis
(def2-mTZVPP), RI-J auxiliary basis (def2-mTZVPP/J), D4 and gCP: its stage runs
without the RI and auxiliary-basis settings, and asking for one is refused
(leave them at `omit`). A header that sets any of them (`DEFGRID3`, `TightSCF`, `CPCM(...)`,
`Opt`, `Freq`, `%pal`, `%maxcore`, …) is refused, except in a project whose
molecules already ran on such full headers before Advanced settings existed.
Override per submission:

```bash
autodft submit --config config/local.toml --smiles CCO --project test \
    --sp-grid DEFGRID2 --sp-solvation SMD --sp-solvent water --opt-nprocs 16
```

Every Advanced flag is listed in the [CLI reference](../reference/cli.md#submit);
each choice also accepts `omit` (ORCA's default).

**ORCA version.** `--orca-version 6.1` or `7.0` (REST `orca_version`); the
default is `[orca] default_version`. All states of a molecule run on one
version.

## Categories

Categories add work on top of the states. Details and methods are in
[Photophysics](photophysics.md).

| Flag | Category | Runs |
| --- | --- | --- |
| `--uvvis` | UV/Vis | TDDFT singlepoint on every S0 conformer |
| `--ir` | IR | read from the S0 optimisation's frequencies, no extra job |
| `--nmr` | NMR | shielding singlepoint on every S0 conformer, shifts vs computed references |
| `--esd` | ESD | S1 and T1 from the lowest S0 conformer, SOC, ORCA ESD rates |
| `--densities` | Densities | electron/spin density cubes from every state's energy singlepoint |
| `--nbo` | NBO | NBO 7 in every state's energy singlepoint (needs `[orca] nbo_exe`) |
| `--reactivity` | Reactivity | Hirshfeld, polarizability, quadrupole, NBO with Wiberg indices and a kept `.gbw` in every relaxed and vertical singlepoint (needs `nbo_exe`) |

Each category's options and defaults are in the
[CLI reference](../reference/cli.md#submit).

## Batches

Submit a CSV file: the `smiles` column if the file has a header row, else the
first column.

```bash
autodft submit --config config/local.toml --file batch.csv --project library --uvvis
```

The CLI queues the whole file or nothing: if any line is refused, it prints
why and queues none. Over REST, `POST /api/submit-batch` takes the same body
with `smiles_list` (up to 10 000) instead of `smiles`. It queues the valid
lines and reports each refused one in `rejected` (`smiles`, `detail`, `code`). In Python and MCP,
`atomic=True` gives the all-or-nothing behaviour.

## Dry run

`--dry-run` runs every check and writes nothing:

```bash
autodft submit --config config/local.toml --file batch.csv --project library --dry-run
```

`dry_run=True` does the same in Python and MCP.

## Extend a project

Add states or categories to molecules that already exist, without
recomputing anything:

```bash
autodft submit --config config/local.toml --extend --project admin/phenols --uvvis --request-t1
```

Extend runs at the project's own headers, Advanced settings and ORCA version,
and its new states skip conformer copies only if S0 does.
It applies to all molecules of the project, or only those named with
`--smiles`/`--file`. Each molecule gains only what it lacks. Densities, NBO and
Reactivity run inside the energy singlepoints and can only be chosen at the
first submission; states an Extend adds get them as S0 has them. In the
dashboard, use **Add calculations…** on the project page; over REST,
`POST /api/projects/{name}/extend`.

New states follow S0's energy singlepoint and vertical settings unless the
Extend gives `--sp`/`--no-sp` or `--vert-ex`/`--no-vert-ex`
(`request_singlepoint`, `request_singlepoint_vertical_excitations`). A project
submitted with `--no-sp` gets its energy singlepoints with
`--extend --sp`: every finished conformer of its states gains one (with
verticals as each state asks); verticals are not added to singlepoints that
already ran. Categories are checked at the stages the molecule will have, as
for a new submission: ESD (like Densities, NBO and Reactivity) needs the
energy singlepoints, so an ESD Extend of a project without them is refused
unless it also gives `--sp`. A molecule with nothing to add is listed in
`skipped` with the reason (`it already has everything requested`,
`an Extend already queued covers it`, `listed twice`).

Resubmitting an existing molecule to the same project, or one still queued
for it, is refused when it would change what it already has: a new category,
other category options, other Advanced method settings at the same headers, or
another ORCA version. Use Extend instead (once it has left the queue). At
other headers it gets new states of its own.

## Priority and backpressure

Submitting never waits for the cluster: every request is queued at once.
The controller throttles downstream:

- It keeps submitting a job to SLURM while fewer than
  `priority × queue_slots_per_priority` autodft jobs are waiting in the queue,
  using the priority of the job's submission (default 10 slots per unit, so
  priority 10 allows 100 waiting jobs). Running jobs do not count. Higher
  priority is served first.
- It pauses expanding queued molecules into jobs while
  `max_unsubmitted_jobs` jobs exist that SLURM has not received yet.

Only admin sets a priority (1 to 1000, default 10): over REST and MCP a user's
key is refused with one. The CLI runs as the operator on the controller host,
so `submit --priority` works with any `--user`. Resubmitting a molecule at a
higher priority raises it; a lower one never demotes it.

## Rerun and cancel

To rerun failed tasks or delete a molecule or project, see
[Rerun and cancel](../operations.md#rerun-and-cancel).

## CLI flags and REST fields

| CLI | REST field |
| --- | --- |
| `--smiles` / `--file` | `smiles` / `smiles_list` |
| `--request-t1`, `--request-ox`, `--request-red` | `request_t1`, `request_ox`, `request_red` |
| `--max-conformers-s0` … | `max_conformers_S0`, `_T1`, `_ox`, `_red` |
| `--sp` / `--no-sp` | `request_singlepoint` |
| `--vert-ex` / `--no-vert-ex` | `request_singlepoint_vertical_excitations` |
| `--uvvis`, `--ir`, `--nmr`, `--esd` | `request_spec_uvvis`, `request_spec_ir`, `request_spec_nmr`, `request_esd` |
| `--esd-ht` | `request_esd_ht` |
| `--densities`, `--nbo`, `--reactivity` | `request_densities`, `request_singlepoint_nbo`, `request_sp_reactivity` |
| `--nmr-nuclei H,C,F` | `nmr_nuclei: ["H", "C", "F"]` (a list) |
| `--no-eldens`, `--no-spindens` | `density_eldens: false`, `density_spindens: false` |
| `--eldens-file`, `--spindens-file` | `density_eldens_file`, `density_spindens_file` |
| `--esd-temperature`, `--esd-tn-window` | `esd_temperature_k`, `esd_tn_window_ev` |
| `--header-confsearch`, `--header-opt`, `--header-sp` | `header_confsearch`, `header_optimization`, `header_singlepoint` (text) or `header_*_id` |
| `--opt-grid DEFGRID2` and the other Advanced flags | `advanced: {"optimization": {"grid": "DEFGRID2", …}, "singlepoint": {…}, "confsearch": {…}}` |

Other options keep their name, with `_` for `-` (`--uvvis-nroots` →
`uvvis_nroots`). REST also takes `request_optimization` and
`request_singlepoint` (both default true). An unknown field is refused with
422. The full schema is at `/docs` on the dashboard.
