# Transition states

Pick one or two finished species of a project as reactants and one or two as
products. The controller maps the atoms, builds the endpoint complexes, runs
an NEB-TS at g-xTB, refines the TS at the species' own DFT level, confirms it
by IRC, searches TS conformers and reports forward and reverse barriers. Each
step is an ordinary task and SLURM job.

## Species and what may be combined

A *species* is any state (S0, T1, ox, red, …) of a molecule in the project
whose work has finished, with a reported conformer that kept its bonds and
has an energy singlepoint. Single atoms and atomic ions count, so
F⁻ + CH₃Cl → CH₃F + Cl⁻ works.

| Check | Rule |
| --- | --- |
| Stoichiometry | 1→1, 2→1, 1→2 or 2→2; a species may appear twice on a side |
| Conservation | same atoms and elements, equal total charge |
| Spin | the two sides' total-spin sets must intersect; the TS multiplicity is picked from it (default the lowest). Spin-forbidden steps are refused |
| Method family | same three header IDs and the same Advanced settings |
| ORCA version | all species on the same version |
| Metals | refused |
| Bond changes | at most 3 formed and 3 broken |
| Who | the project owner and admin |

A side of two doublets at multiplicity 1 is an open-shell singlet. It runs
restricted, which describes it poorly, so its barriers are flagged as
unreliable.

## Creating reactions

**Dashboard:** Project Overview → **Transition states**. Pick the family, the
reactants and a product from the candidates, check the multiplicity, and
**Preview** the mapping before **Start**. A mapped reaction SMILES (atom maps
on every atom, H included) overrides the automatic mapping.
The product menu lists the finished species whose atoms, charge and spin match
the reactants. A product whose reaction (same direction, no mapping) already
exists at every allowed multiplicity is greyed out as *reaction exists*; a
multiplicity already taken is greyed out in the multiplicity menu. Hovering or
arrowing through a reactant or product menu shows that species in 2D beside the
list (Enter picks, Esc closes, typing jumps to a match). Under the menus, 2D
structures of the picked reactants and products show each species' SMILES,
state, multiplicity and its E(SP) and G in Eh.

The reactions list shows per reaction its scheme in 2D, status, ΔG_r and the
forward and reverse ΔG‡ (— until known). The chevron opens the details under
the row: barriers and profile, NEB, the tasks, TS conformers (ν‡, IRC, active
bonds), the imaginary-mode viewer, downloads, and Retry/Delete.

**CLI:** reactants and products are state IDs; list them with
`GET /api/projects/{name}/ts/species` or the dashboard picker.

```bash
autodft submit --config config/local.toml --project admin/p --reactants 12,15 --products 31
autodft submit --config config/local.toml --project admin/p --reactions reactions.csv
autodft search reactions --config config/local.toml --project admin/p
autodft status --config config/local.toml --reaction 7
autodft rerun --config config/local.toml --reaction 7      # restart at the failed stage
autodft cancel --config config/local.toml --reaction 7     # preview; add --confirm '<reaction SMILES>'
```

`--mult` sets the TS multiplicity and `--mapped-smiles` the mapping. The CSV
has a header row with `reactants`, `products` and optionally `multiplicity`
and `mapped_smiles`; IDs within a cell are separated by `,` (quoted), `;` or
spaces. A batch is created all or nothing. `--dry-run` checks without
creating and returns the planned reactions in `reactions`
(`{"id": null, "reaction", "multiplicity", "reactants", "products"}`).
A reaction identical to one the project has (same reactants, products,
multiplicity and mapping) is refused with 409 `conflict`: retry or delete that
one. The reverse reaction is a separate request; it finds the same transition
state, and either reports both barriers.

**API:** see the `/api/projects/{name}/ts…` routes in the
[REST reference](../reference/rest.md#transition-states).

Deleting a species deletes the reactions built on it.

## Stages

| # | Stage | Job | Gate |
| --- | --- | --- | --- |
| 1 | mapping | none | a mapping with at most 3 + 3 bond changes, fewest changes first, ties by smallest RMSD |
| 2 | endpoints | g-xTB constrained optimisation | each end keeps its bond graph, no contact below 1.8 Å; one retry at 3.5 Å |
| 3 | neb | `! XTB NEB-TS Freq`, g-xTB, 12 images, gas phase | converged, one imaginary mode below −50 cm⁻¹ with active-bond character ≥ 0.4, no intermediate, climbing image ≥ 1.0 kcal/mol above the higher end |
| 4 | ts_opt | `OptTS Freq` at the species' opt header | one imaginary mode, below −100 cm⁻¹, active-bond character ≥ 0.4 |
| 5 | irc | `IRC` at the opt header | the two ends match the reactant and product graphs |
| 6 | confsearch | GOAT with the active bonds held, `MAXEN 3.0` | a failed GOAT keeps conformer 0 only |
| 7 | conf_opt | up to 4 more OptTS | each distinct conformer within 3 kcal/mol, gated as stage 4 |
| 8 | singlepoint | the species' sp header | starts per conformer as soon as its OptTS passes, running beside stages 5–7; duplicates (0.1 Å, 0.1 kcal/mol) are skipped |
| 9 | irc_lowest | IRC | only when another conformer than the stage-4 TS has the lowest G |

Endpoints: for 2→1 the product with its formed bonds stretched to 3.2 Å is
the reactant complex (1→2 mirrored); for 2→2 the second reactant is placed
3.0 Å from the first. The *active-bond character* of a mode is the share of
its bond stretches that falls on the formed and broken bonds; it rejects
saddles on methyl rotors or ring flips.

### Retries and fallbacks

Each task gets `[pipeline] max_attempts` jobs with the generic strategies,
plus:

| Task | Failure | Attempt 2 | Attempt 3 |
| --- | --- | --- | --- |
| NEB | not converged or no TS mode | `NImages 16`, `Reparam 3` | `NImages 24` |
| OptTS | no TS mode or not converged | `Recalc_Hess 5` | also `TS_Mode` on the bond changing most |
| OptTS | TS Mode Too Soft | `%geom Convergence Tight` | none |

After that, a failed g-xTB NEB is rerun once at GFN2-xTB (flagged
`neb_level: gfn2`), and a failed OptTS once from the NEB's climbing image.
Species with elements outside g-xTB's coverage run the NEB at GFN2-xTB from
the start. A reaction that still fails stops at that stage; **Retry** or
`autodft rerun --reaction` restarts it there.

## Barriers

- G = E(sp) + (G − E(el)) of the OptTS frequency job, for the lowest-G TS
  conformer and for each species' own reported conformer. ΔE uses E(sp).
- Forward = TS − Σ reactants, reverse = TS − Σ products,
  reaction = Σ products − Σ reactants.
- Solvated families get the 1 atm → 1 M correction, −RT ln 24.46 =
  −1.89 kcal/mol at 298.15 K, on every barrier whose starting side has two
  species, and (n_products − n_reactants) × 1.89 kcal/mol on ΔG_r. Raw values
  are reported beside the corrected ones. ΔE is never corrected.
- Barriers are reported only once the reported TS's own IRC confirms it.

## Results and export

The page lists the reactions (stage, barriers, ν‡, IRC verdict, NEB level).
Each reaction card shows barriers in kcal/mol, kJ/mol or eV, an R–TS–P
diagram, the NEB profile, the TS conformers, the animated imaginary mode, and
downloads (TS `.xyz`, OptTS `.out`, NEB path and interpolation, IRC
trajectory). From the CLI:

```bash
autodft results --config config/local.toml --project admin/p --view file --reaction 7 --file irc
```

**Export Project** adds `<project>_transition_states.json`,
`<project>_transition_states.xlsx` and `transition_states/<id>/<stage>_<task>/`
with each task's input, output and geometry files (see
[Results and exports](results.md#export-project-export-and-delete-delete-project)).

## Cost

Measured on a pilot with the then-default headers (g-xTB GOAT, ωB97X-D3/def2-SVP
opt, ωB97X-D3/def2-TZVP sp, CPCM(MeCN)) on a shared node:

| Reaction | Atoms | Kind | Wall time | Core-hours |
| --- | --- | --- | --- | --- |
| butadiene + ethylene → cyclohexene | 16 | 2→1 | 80 min | 21.5 |
| vinyl alcohol → acetaldehyde | 7 | 1→1 | 41 min | 9.0 |
| CH₃• + C₂H₆ → CH₄ + C₂H₅• | 12 | 2→2 | 79 min | 18.3 |
| CH₃• + C₂H₄ → n-propyl• | 10 | 2→1 | 45 min | 12.8 |
| F⁻ + CH₃Cl → CH₃F + Cl⁻ | 6 | 2→2 | 21 min | 5.5 |

The DFT IRC and the TS conformer search dominate; expect the IRC and the
per-conformer OptTS to grow fastest with size.

## Limits

- No minimum-energy crossing points: spin-forbidden steps are refused.
- No broken-symmetry UKS for open-shell singlet sides.
- No metals; at most 3 formed and 3 broken bonds. A mechanism that is not the
  minimal bond change needs a mapped SMILES.
- The NEB runs in the gas phase at xTB. A poor xTB path can leave the DFT
  OptTS on a soft saddle; the reaction then fails as `TS Mode Too Soft` rather
  than report a wrong barrier.
- Mirror-image TS conformers are not merged. They cost an extra OptTS and do
  not change the barrier.
