# autodft

Automated molecular DFT on a SLURM cluster. Submit molecules as SMILES; a
controller runs conformer search, optimisation and singlepoints with ORCA
(plus optional UV/Vis, IR, NMR, excited-state dynamics, NBO, densities and
transition states), retries what fails, and keeps everything in one SQLite
database. Read the results in a web dashboard, over REST or MCP, or with the
`autodft` CLI, and export them as CSV, JSON, Excel or raw ORCA files.

## Quickstart

Copy `config/reaction.toml` to `config/local.toml` and set `[storage]
data_path` (a filesystem the compute nodes share) and `[orca.versions]`; see
[Getting started](docs/getting-started.md#configure) for the rest. Then:

```bash
pip install -e ".[webapp]"
autodft admin init-db --config config/local.toml      # logs the admin API key once
autodft admin run --config config/local.toml
autodft submit --config config/local.toml --smiles CCO --project alcohols
autodft status --config config/local.toml --project admin/alcohols
```

## Documentation

- [Overview](docs/index.md)
- [Getting started](docs/getting-started.md)
- Guide: [Submitting](docs/guide/submitting.md),
  [Photophysics](docs/guide/photophysics.md),
  [Transition states](docs/guide/transition-states.md),
  [Results and exports](docs/guide/results.md)
- [Operations](docs/operations.md)
- Reference: [CLI](docs/reference/cli.md),
  [REST API](docs/reference/rest.md), [MCP](docs/reference/mcp.md),
  [Python API](docs/reference/python.md),
  [Configuration](docs/reference/configuration.md)
- [Development](docs/development.md)

The same pages are built with MkDocs (`mkdocs serve`) and published to GitHub
Pages from `main`.

## Requirements

Python 3.10+, SLURM, ORCA 6.1.1 and/or 7.0.0 on the compute nodes, and a
shared filesystem. RDKit is installed with the package.
