# Photophysics

UV/Vis, IR, NMR, ESD, Densities and NBO are opt-in categories. Tick them in
the dashboard or pass `--uvvis`, `--ir`, `--nmr`, `--esd`, `--densities`,
`--nbo` (REST: `request_spec_uvvis`, `request_spec_ir`, `request_spec_nmr`,
`request_esd`, `request_densities`, `request_singlepoint_nbo`).

UV/Vis, IR, NMR and ESD work on S0 and can be added later with
[Extend](submitting.md#extend-a-project). Densities and NBO attach to every
state's energy singlepoint and can only be chosen at the first submission.
Results appear on the project's **Photophysics** page, in
`GET /api/projects/{name}/photophysics` and in the photophysics export.

## Header rules

UV/Vis, NMR and ESD build on the singlepoint header, so it must be a DFT
method and must not already contain `%tddft`, `%cis`, `%eprnmr`, `%esd`, the
`NMR` or `ESD` keyword, a frequency keyword (`Freq`, `NumFreq`, `AnFreq`) or an
optimisation keyword (`Opt`, `OptTS`, `OptH`, …). Such a submission is
refused.

## UV/Vis

Each optimised S0 conformer gets a TDDFT singlepoint: the singlepoint header
plus

```
%tddft nroots <uvvis_nroots> tda <uvvis_tda> end
```

Defaults: `nroots 20` (1–100), `tda false`. Only spin-allowed transitions are
kept. A job whose output has no absorption table fails its
`Absorption Spectrum` check and is retried.

## IR

IR needs no extra job: it is read from the S0 optimisation's frequencies.
Frequencies are harmonic and stored unscaled. The dashboard plot applies a
scale factor (default 0.95) for display only.

## NMR

Each optimised S0 conformer gets one NMR singlepoint, in one of two methods
(`--nmr-method`):

- `singlepoint` (default): the singlepoint header with `NMR` added to its
  `!` line, so its own functional, basis, grid, solvent and RI.
- `dh` (high accuracy): `!revDSD-PBEP86-D4/2021 PCSSEG-3 AUTOAUX NMR
  NOFROZENCORE TightSCF`, plus only the singlepoint header's solvation. It
  runs on its own `--nmr-dh-nprocs` × `--nmr-dh-maxcore` (default and
  recommended 12 × 6000 MB) and the `[pipeline.nmr_dh]` stage limits.
  pcSseg-3 covers H–Kr only, so `dh` is refused for heavier elements. The
  shieldings come from the relaxed MP2 density. An MP2 response that runs out
  of memory is retried with `%maxcore` raised by what ORCA reports missing
  (÷ 0.8, rounded up to 500 MB), capped at 16000 MB per core and 400 GB per job;
  at the cap the task fails as `MP2 response memory cap reached`.

**Nuclei** (`--nmr-nuclei`, default `H,C,F`): H, C, F, Si, As, N. As and N
(¹⁴N) report shielding and electric field gradient without a reference.

**Shifts.** δ = σ_ref − σ + δ_ref, with σ_ref the mean isotropic shielding of
that element in a reference compound and δ_ref its experimental shift vs TMS:

| Nucleus | Reference | δ_ref |
| --- | --- | --- |
| ¹H, ¹³C, `--nmr-reference chcl3` (default) | chloroform, `ClC(Cl)Cl` | chloroform's shift in the NMR solvent matching the implicit solvent (Fulmer et al., *Organometallics* 2010, 29, 2176), e.g. CD₃CN 7.58 / 79.17, CDCl₃ 7.26 / 77.36, DMSO-d₆ 8.32 / 79.16 ppm; the CDCl₃ values for gas phase, water and untabulated solvents |
| ¹H, ¹³C, `--nmr-reference tms` | TMS, `C[Si](C)(C)C` | 0 |
| ¹⁹F | CFCl₃, `FC(Cl)(Cl)Cl` | 0 |
| ²⁹Si | TMS | 0 |

The pipeline computes the references itself, in the same method, once per
header pair, NMR method, Advanced method settings and ORCA version, in the
protected project `admin/reference_systems`. A failed reference shows as
`failed`; revive it with
`autodft rerun --config <config> --project admin/reference_systems`. Avoid
exporting or archiving that project while references are pending: it pauses
every user's pending references.

Signals are grouped by topological symmetry (RDKit), so diastereotopic CH₂
protons and similar are averaged. NMR needs a closed-shell singlet.

## ESD

Excited-state dynamics through ORCA's ESD module: S1→S0 fluorescence, S1→Tn
ISC, T1→S1 RISC, T1→S0 ISC, phosphorescence, and S1→S0 internal conversion
with `--esd-ic`. Closed-shell singlets only. Much more expensive than the
other categories: the S1 Hessian is always numerical.

**Flow.** Once every S0 task has finished, the S0 conformer with the lowest G
(S0\*) seeds an S1 optimisation (optimisation header plus
`%tddft nroots 5 iroot 1 tda true cpcmeq true`, lowest root, no root
following) and a T1 (UKS) optimisation. All ESD optimisations run at least
`TightOpt`. SOC TDDFT singlepoints (`nroots 10 iroot 1 triplets true dosoc true
tda true`, plus `cpcmeq true` when solvated) run on S0\*, S1 and T1. Every ESD
TDDFT job uses TDA except IC. Each rate job starts as soon as its two states
are ready.

**ESD's triplet.** Without `--request-t1`, ESD's triplet is the molecule's T1
state with the normal T1 follow-ups. With `--request-t1`, the requested T1
keeps its own conformers and ESD runs a separate `T1_esd` state from S0\*.

**Energies.** ΔE and DELE are TDDFT-consistent: at each geometry the ground
state is the final energy minus the followed root's excitation energy. The
UKS ΔE_ST is reported for comparison only.

**SOC matrix elements.** |⟨T|H_SO|S⟩| is summed over the three triplet
sublevels for singlet→triplet, and that sum divided by √3 for triplet→singlet,
from the SOC table at the final state's geometry.

**S1→Tn.** Every Tn up to `--esd-tn-window` eV above S1 (default 0.3, 0–1)
uses the T1 Hessian and geometry. The reported k_ISC sums every channel.

**Franck–Condon and Herzberg–Teller.** Rates are FC by default. `--esd-ht`
adds HT where it matters: fluorescence and phosphorescence always; an ISC or
RISC channel only when its total SOCME is below 5 cm⁻¹; RISC more than 10 kT
uphill stays FC; IC never. `--esd-ht-scope s1` limits HT to fluorescence and
S1→Tn ISC. `--esd-ht-method opt` runs the HT jobs at the optimisation header's
method (several times cheaper; measured on 9-phenylacridine, fluorescence
−6 %, T1→S0 ISC −17 %, weakest phosphorescence sublevel 11× too high), so
prefer `s1` scope with `opt`. HT jobs take 3N−6 or more displaced TDDFT+SOC
singlepoints per sublevel: hours to days. A rate with several HT sublevel
jobs runs as parallel parts that retry independently.

**Lineshape and diagnostics.** ISC-type and IC rates use `LINES GAUSS` and
`INLINEW 100`. Every ISC-type channel also gets cheap FC reruns at
`INLINEW` 25 and 250 and with `TCUTFREQ 300`. A channel is flagged
*width-sensitive* when the 25 and 250 cm⁻¹ rates differ by more than 3×, and
*soft-mode dominated* when the TCUTFREQ rate is below a tenth of the baseline.
The reruns never change the reported rate.

**Resources.** FC ISC-type rate jobs run on `[pipeline.esd]` (1 core, 1 day).
IC, fluorescence, phosphorescence and every HT job run TDDFT on
`[pipeline.esd_tddft]` (10 days). S1 optimisations run on
`[pipeline.excited_optimization]` (10 days); check that against the
partition's `MaxTime`, since `sbatch` refuses longer jobs.

**Refused or stopped up front.**

- Native B88-exchange functionals (B3LYP, BLYP, BP86, B3PW91, …) and ORCA's
  native ωB97X-D4 / ωB97X-D3BJ have no TDDFT gradients: an optimisation header
  using one is refused for ESD. Use `!LibXC(B3LYP)` etc. Any other functional
  ORCA cannot differentiate fails once as `LibXC Needed`. ωB97X-D3 works.
- ORCA 7 has no TDDFT gradients for the r2SCAN family (r2SCAN, r2SCAN0,
  r2SCANh, also with a -D4 suffix, and r2SCAN-3c), the default optimisation header: ESD on ORCA 7 with one is
  refused, also when an Extend adds it. Submit on ORCA 6.1 (`--orca-version 6.1`),
  which has them, or pick a hybrid optimisation header such as ωB97X-D3/def2-SVP.
- Elements past Kr carry an ECP in def2, which has no SOC integrals. ESD is
  refused for them unless the singlepoint header asks for ZORA, DKH or X2C
  with matching basis sets.
- An S1 optimisation that collapses onto S0 (`Excited Root`) or dissociates
  (`S1 Stays Bound`: the gap to S0 fell below 1 eV and below 30 % of its start)
  is not retried; the S1 rates are reported as blocked, the T1 rates still run.

**Caveats.** Rates are harmonic. Large Duschinsky rotations, negative rates
(clamped to 0), soft imaginary modes, an SOCME printed as `0.00` cm⁻¹ and
k_RISC more than 10 kT uphill are flagged. SOCMEs come from ORCA's
two-decimal printout, so a coupling around 0.02 cm⁻¹ carries up to ±50 %
rounding error. IC rates are order-of-magnitude at best. Phosphorescence
assumes SOC roots 1–3 at S0\* are T1's sublevels, which fails for an
inverted-gap (S1 < T1) molecule.

## Densities and NBO

Both attach to **every state's own energy singlepoint** (S0, and T1, ox, red
when requested), not to ESD's S1. Both need the energy singlepoint, and are
refused if the singlepoint header already carries the block they add.

**Densities** add a `%plots` block writing Gaussian cubes: electron density
(`ElDens.cube`) and spin density (`SpinDens.cube`, open-shell states only), on
a grid of `--density-grid` points per axis (default 75, 10–300). Turn either
off with `--no-eldens` / `--no-spindens`; rename with `--eldens-file` /
`--spindens-file`. A job whose cubes are missing or empty is rerun once, then
accepted for its energy with a warning. The dashboard's Molecules page shows
the cubes (**Show densities**).

**NBO** adds the `NBO` keyword and, with `--nbo-keywords` (e.g. `BNDIDX`), a
`%nbo` block, for NBO 7. It needs `[orca] nbo_exe` configured; otherwise the
submission is refused. The natural charges of the first NPA summary are
stored, Boltzmann-weighted per state like the spectra, and reported per atom
with the most negative and most positive atom (and natural spin density on
open-shell states). An NBO job that prints no NPA summary is retried with more
NBO memory (`MEMORY=6gb`, then twice the last).

## Broken bonds

Every successful optimisation is compared with the molecule's SMILES: bonds
are perceived from covalent radii and the bond graphs compared (bond orders,
charges and bonds to metals ignored). A geometry that lost a bond (fell apart,
an H shift) is flagged `lost`; one that only formed a bond is flagged too.
The flag shows as **⚠ bonds** on the Molecules page and in the State Analysis
and photophysics data. It changes no energy or conformer pick. ESD never seeds
from an S0 conformer that lost bonds and creates no rate on a broken S1 or T1
geometry.

## Weighting

Conformers are Boltzmann-weighted at 298.15 K by g·exp(−E/kT):

- on **G** (singlepoint energy plus the optimisation's G − E(el)) when a
  conformer has a thermal correction,
- else on the singlepoint energy (`weighting: "E_sp"`),
- else equally (`weighting: "equal"`).

g is GOAT's degeneracy of the starting conformer (1 when not from GOAT).
Optimisations that ended within 0.1 Å heavy-atom RMSD and 0.1 kcal/mol in
singlepoint energy (else the optimisation's; G is left out, its soft modes are
noisy) of one another re-found one conformer; a chain of such pairs is one
group. The member lowest on the weighting energy stands for the group with the
group's largest g, and the others are left out (`duplicates`, listed in
`duplicate_conformers` with the conformer they repeat). The weights apply to
UV/Vis, IR, NMR and NBO; the CSV and State Analysis still report the lowest
conformer. Archived projects keep the averages they were frozen with.

## Exports

The photophysics export (`autodft export --format photophysics`, or part of
**Export Project**) writes `<project>_photophysics.xlsx` and
`<project>_photophysics.json`. The workbook always has a Summary sheet; the
others appear only when they have rows: UV-Vis, UV-Vis sticks, IR, IR sticks,
NMR, ESD, ESD jobs, ESD diagnostics, NBO and Broken bonds. The file export copies each UV/Vis,
NMR, SOC and ESD rate job's input, geometry and output, and the density
cubes. For Export and Delete, see
[Results and exports](results.md#export-project-export-and-delete-delete-project).
