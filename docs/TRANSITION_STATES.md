# Transition states

The **Transition states** page (Project Overview) finds the transition state
(TS) between computed species of a project and reports forward and reverse
barriers. You pick one or two finished species as reactants and one or two as
products; the controller maps the atoms, builds the endpoints, runs an NEB-TS at
g-xTB, refines the TS at the species' own DFT level, confirms it by IRC,
searches TS conformers and computes the barriers. Each step is an ordinary
autodft task and SLURM job, run on a hidden *host* molecule that belongs to the
reaction.

Nothing here changes a project without reactions: the reactions live in their
own table (`ts_reactions`), the host molecules are hidden from every species
reader, and the new task types (`ts_*`) are never created for ordinary
submissions.

## Species and what may be combined

A *species* is any state (S0, T1, ox, red, …) of a molecule in the project
whose work has finished, with a reported conformer that kept its bonds and has
an energy singlepoint. The reaction runs at the species' own optimisation and
singlepoint headers, Advanced settings and ORCA version, so all picked species
must share them (one *method family*; the picker groups species by family).

| Check | Rule |
| --- | --- |
| Stoichiometry | 1→1, 2→1, 1→2 or 2→2; the same species may appear twice on a side |
| Conservation | same atom count and elements, equal total charge |
| Spin | the reactant and product sides' total-spin sets must intersect; the TS multiplicity is picked from that intersection (default: the lowest). A spin-forbidden step (e.g. T1 → S0) is refused |
| Method family | same three header ids and the same Advanced settings |
| ORCA version | all species on the same version (`metadata.orca_version`); the reaction runs every stage on it. Species on 6.1 and 7.0 cannot be combined: they are never listed as candidates and creation answers 400 |
| Metals | refused (the connectivity perception that the mapping relies on drops metal bonds) |
| Bond changes | at most 3 formed and 3 broken bonds |
| Priority | fixed at the project default (the highest of the picked species' molecules) |
| Who | the project owner and admin; others get 404 |

A side of two doublets at multiplicity 1 is an open-shell singlet. Restricted
DFT and g-xTB describe it poorly, so the page warns that its barriers are
unreliable; broken-symmetry UKS is not done.

Single atoms and atomic ions (F⁻, Cl⁻, H•, …) can be species: they run without
a conformer search and with a frequency job instead of an optimisation, so
reactions such as F⁻ + CH₃Cl → CH₃F + Cl⁻ work.

## Creating reactions

* **Dashboard:** Project Overview → Transition states. Pick the family, one or
  two reactants, then a product from the candidates (only spin-allowed products
  of the same family and version are listed), check the multiplicity, and
  **Preview** the mapping (formed and broken bonds in 3D) before **Start**.
  A mapped reaction SMILES (atom-map numbers on every atom, H included)
  overrides the automatic mapping.
* **API:** `GET /api/projects/{name}/ts/species`, `…/ts/candidates?reactants=a,b`,
  `POST …/ts/preview`, `POST …/ts` (one reaction or `{"reactions": [...]}`,
  all-or-nothing), `GET …/ts`, `GET …/ts/{id}`, `POST …/ts/{id}/retry`,
  `GET …/ts/{id}/delete-preview` + `POST …/ts/{id}/delete`, and
  `GET …/ts/{id}/files/{xyz|out|mep|interp|irc}`. A refused gate answers 400
  with the reason; writes answer 409 while the project is archived or busy.
* **CLI:**

  ```bash
  autodft submit --config C --project owner/p --reactants 12,15 --products 31 [--mult 1] [--mapped-smiles S]
  autodft submit --config C --project owner/p --reactions reactions.csv   # header: reactants,products[,multiplicity][,mapped_smiles]
  # both take --dry-run (check, create nothing) and --json
  autodft search reactions --config C --project owner/p
  autodft status --reaction 7 --config C                   # one reaction
  autodft rerun  --reaction 7 --config C                   # retry from the failed stage
  autodft cancel --reaction 7 --config C [--confirm 'reaction SMILES']
  ```

  Ids are state ids (`/ts/species` lists them). In the CSV, ids within a cell
  are separated by `,` (quoted), `;` or spaces.

Wiping a species deletes the reactions built on it (the wipe preview lists
them). Deleting a reaction cancels its jobs and removes its host's files.

## Stages

| # | Stage | Job | What it does | Gate (on failure) |
| --- | --- | --- | --- | --- |
| 1 | `mapping` | none (controller, ≤ 10 s) | maps reactant atoms onto product atoms by the fewest bond changes, H included; ties broken by the smallest Kabsch RMSD | ≥ 1 mapping with ≤ 3 + 3 bond changes, or a valid mapped SMILES ("no mapping: …") |
| 2 | `endpoints` | `ts_endpoints` (g-xTB constrained Opt) | 2→1: the product with its formed bonds stretched to 3.2 Å is the reactant complex; 1→2 the mirror image; 2→2: B placed 3.0 Å from A, optimised with the formed bonds held (reactant complex), then the product complex from it with the formed bonds at their product lengths and the broken ones at 3.0 Å; 1→1: the product renumbered and aligned, no job | each end keeps its side's bond graph and no inter-fragment contact is below 1.8 Å; one retry at 3.5 Å, then fail |
| 3 | `neb` | `ts_neb` (`! XTB NEB-TS Freq`, g-xTB, 12 images, `PreOpt`, IDPP; gas phase) | path and xTB saddle between the two ends | converged NEB and TS, exactly one imaginary mode below −50 cm⁻¹ with active-bond character ≥ 0.4, no intermediate on the path, climbing image ≥ 1.0 kcal/mol above the higher path end ("NEB Flat Path"; not retried: g-xTB goes to GFN2 once, a flat GFN2 path fails "NEB path is flat: no barrier at xTB") |
| 4 | `ts_opt` | `ts_opt` (species' opt header with `OptTS Freq`, `Calc_Hess true`, `TS_Active_Atoms`, `MaxIter 150`) | DFT TS from the xTB saddle | exactly one imaginary mode, below −100 cm⁻¹ ("TS Mode Too Soft" above), active-bond character ≥ 0.4, no other mode below the state's `imag_freq_tolerance` (0 by default, i.e. no second imaginary mode) |
| 5 | `irc` | `ts_irc` (opt header, `IRC`, `MaxIter 60`, the stage-4 Hessian) | follows the TS both ways | one end has the reactant (complex) graph and the other the product (complex) graph; otherwise the reaction is flagged "connects other species" (or "IRC failed") and gets no barrier |
| 6 | `confsearch` | `ts_confsearch` (species' confsearch header, else the default g-xTB GOAT; active bonds held at their TS lengths; `MAXEN 3.0`) | conformers of the constrained TS | a failed GOAT leaves conformer 0 only, with a warning |
| 7 | `conf_opt` | ≤ 4 `ts_opt` | each GOAT conformer within 3 kcal/mol that is not the stage-4 TS (RMSD ≥ 0.25 Å) re-optimised as a TS | as stage 4; failed conformers are dropped |
| 8 | `singlepoint` | `ts_singlepoint` (species' sp header) | E(sp) per distinct TS conformer | a conformer within 0.1 Å RMSD and 0.1 kcal/mol of an earlier one is a duplicate and gets no singlepoint |
| 9 | `irc_lowest` | `ts_irc` | when a conformer other than 0 has the lowest G, its own IRC, so the IRC on record always covers the reported TS | as stage 5 |

Conformer 0 is always the stage-4 TS. RMSDs are all-atom after a Kabsch fit in
mapped order, with each atom's terminal H relabelled to their closest order, so
a TS that differs only by a turned methyl counts as the same TS.

The **active-bond character** of a mode is the norm of the stretches of the
formed and broken bonds along it divided by the norm of the stretches of every
bond in the union of the reactant and product graphs. It rejects a saddle on a
methyl rotor or a ring flip.

### Retries and fallbacks

Each task gets `[pipeline] max_attempts` (3) jobs; the generic memory, time and
SCF strategies apply as for any task, plus:

| Task | Failure | Attempt 2 | Attempt 3 |
| --- | --- | --- | --- |
| `ts_neb` | NEB not converged or no TS mode | `NImages 16`, `Reparam 3` | `NImages 24` |
| `ts_opt` | no TS mode or not converged | `Recalc_Hess 5` | also `TS_Mode {B i j} end` on the *mode bond* |
| `ts_opt` | TS Mode Too Soft | `%geom Convergence Tight` | none: a retry that would rerun the failed input unchanged (already Tight or VeryTightOpt) fails the task |

The *mode bond* is the active bond whose length changes most between the two
NEB ends. Beyond the three attempts the engine escalates once more by creating
a new task:

* **GFN2-xTB:** a g-xTB NEB that fails (ladder exhausted, or xtb fell back to
  GFN2 on its own) is rerun once at `! XTB2` between the same ends, and the
  reaction is flagged `neb_level: gfn2`. Species with an element outside g-xTB's
  coverage (Z 59-70, 90-91, > 92) run the NEB at GFN2 from the start.
* **Climbing image:** a failed stage-4 OptTS is rerun once from the NEB's
  climbing image (`input_NEB-CI_converged.xyz`).

A reaction that still fails stops at that stage with the reason; **Retry** on
the page (or `POST …/ts/{id}/retry`) restarts it there.

## Barriers

* **Energies:** G = E(sp) + G − E(el) of the OptTS frequency job, for the
  reported TS (the lowest-G conformer) and for each *separated* species' own
  reported conformer, in its own state and multiplicity. ΔE uses E(sp).
* **Directions:** forward = TS − Σ reactants, reverse = TS − Σ products,
  reaction = Σ products − Σ reactants.
* **Standard state:** when the family is solvated (the opt or sp header
  carries CPCM/SMD/…), every barrier whose starting side has two species gets
  the 1 atm → 1 M correction, −RT ln 24.46 = −1.89 kcal/mol at 298.15 K; ΔG_r
  gets (n_products − n_reactants) × 1.89 kcal/mol. So 2→1 gets −1.89 forward
  and on ΔG_r, 1→2 −1.89 in reverse and +1.89 on ΔG_r, 2→2 −1.89 in both
  directions and nothing on ΔG_r, 1→1 nothing. Gas-phase families get none. The raw
  values are always reported and exported beside the corrected ones; ΔE is
  never corrected.
* **When:** only once the reported TS's own IRC has confirmed it. A flagged
  reaction keeps its TS conformers but reports no barrier.

The NEB profile (xTB, gas phase) is shown as a sparkline for orientation only.

## Results and export

The page shows a table of reactions (stage, barriers, ν‡, IRC verdict, NEB
level) and a card per reaction: species, barriers in kcal/mol, kJ/mol or eV,
an R–TS–P diagram, the NEB profile, the TS conformers (E, G, ν‡, character,
RMSD, active-bond lengths), the animated imaginary mode, and downloads (TS
`.xyz`, OptTS `.out`, NEB path and interpolation, IRC trajectory).

**Export Project** and **Export and Delete** add `<project>_transition_states.json`,
`<project>_transition_states.xlsx` (sheets Reactions, Species, TS conformers)
and `transition_states/<reaction id>/<stage>_<task id>/` with each settled
task's input, output, `.xyz` and `.interp` files. Export and Delete freezes each
reaction's results first, so the page keeps the barriers, conformers and mode
after the raw files are gone.

## Cost (pilot, 2026-12-28)

Measured on the E2E pilot with the production default headers (g-xTB GOAT,
ωB97X-D3/def2-SVP opt, ωB97X-D3/def2-TZVP sp, CPCM(MeCN)) on ORCA 7.0.0
(keto-enol on 6.1.1). Almost every job ran on `worker.additive_1`
(CPU_Express, EPYC 7552) while it was shared with other work, so wall times are
pessimistic.

| Reaction | Atoms | Kind | End to end | Core-hours | of which IRC | of which GOAT |
| --- | --- | --- | --- | --- | --- | --- |
| butadiene + ethylene → cyclohexene | 16 | 2→1 | 80 min | 21.5 | 10.8 | 9.3 |
| vinyl alcohol → acetaldehyde | 7 | 1→1 | 41 min | 9.0 | 6.1 | 1.6 |
| CH₃• + C₂H₆ → CH₄ + C₂H₅• | 12 | 2→2 | 79 min | 18.3 | 11.7 (2 IRCs) | 4.4 |
| CH₃• + C₂H₄ → n-propyl• | 10 | 2→1 | 45 min | 12.8 | 4.5 | 6.5 |
| F⁻ + CH₃Cl → CH₃F + Cl⁻ (single-atom species) | 6 | 2→2 | 21 min | 5.5 | 2.2 | 2.5 |

Endpoints (20-40 s) and the g-xTB NEB-TS (1-2.5 min on 8 cores) are cheap.
The DFT IRC (12 cores, up to 2 × 60 steps) and the TS GOAT (32 cores)
dominate; each OptTS with `Calc_Hess` took 1.5-4 min on 12 cores at these
sizes. Expect the IRC and the per-conformer OptTS to grow fastest with size.

## Limits

* No minimum-energy crossing points (MECP): a spin-forbidden step is refused.
* No broken-symmetry UKS: open-shell singlet sides are run restricted and
  flagged.
* Molecules with metals are refused.
* At most 3 formed and 3 broken bonds; a mechanism that is not the minimal
  bond change needs a mapped SMILES.
* All species of a reaction share one method family and one ORCA version.
* The NEB runs in the gas phase at g-xTB (or GFN2-xTB); the DFT stages use the
  species' solvation. A poor xTB path can leave the DFT OptTS on a wrong, soft
  saddle: the pilot's forced GFN2 run of CH₃• + C₂H₄ found a near-flat path and
  every OptTS ended "TS Mode Too Soft", and the reaction failed with that reason
  rather than report a wrong barrier.
* Mirror-image TS conformers (e.g. the two enantiomeric TSs of a non-planar
  1,3-H shift) are not merged; they cost one extra OptTS and singlepoint and
  do not change the barrier.
