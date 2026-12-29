# autodft

autodft runs molecular DFT calculations for you. You submit molecules as
SMILES; a controller turns each into ORCA jobs on a SLURM cluster, retries
what fails, parses the outputs and keeps everything in one SQLite database.
You read the results in a web dashboard, over a REST or MCP API, or with the
`autodft` command line, and export them as CSV, JSON, Excel or raw ORCA files.

## The pipeline

```mermaid
flowchart LR
    A[SMILES] --> B[3D geometry<br/>RDKit]
    B --> C[Conformer search<br/>GOAT, g-xTB]
    C --> D[Optimisation + Freq<br/>DFT]
    D --> E[Energy singlepoint<br/>DFT]
    E --> F[Optional categories<br/>verticals, UV/Vis, IR, NMR,<br/>ESD, NBO, densities]
    F --> G[Results<br/>dashboard, API, exports]
```

1. Each molecule gets a ground state (S0) and, on request, a triplet (T1),
   an oxidised (ox) and a reduced (red) state.
2. Each state runs a conformer search, then optimises the lowest conformers
   with frequencies, then runs an energy singlepoint on each.
3. Optional categories add spectra, excited-state rates, population analyses
   and more. Transition states between finished species are a separate
   workflow.
4. Failed jobs are retried with more resources or adjusted settings, up to a
   fixed number of attempts.

## Where to start

- New here: [Getting started](getting-started.md) takes you from install to
  your first result.
- Submitting work: [Submitting](guide/submitting.md),
  [Photophysics](guide/photophysics.md),
  [Transition states](guide/transition-states.md).
- Reading results: [Results and exports](guide/results.md).
- Running the controller: [Operations](operations.md).
- Lookups: [CLI](reference/cli.md), [REST and MCP API](reference/api.md),
  [Configuration](reference/configuration.md).
- Changing the code: [Development](development.md).
