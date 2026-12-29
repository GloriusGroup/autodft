# Getting started

This page takes you from a fresh checkout to your first finished molecule.

## Prerequisites

- **Python 3.10 or newer** on the controller host.
- **SLURM** (`sbatch`, `squeue`, `sacct`, `scancel`) reachable from the
  controller.
- **ORCA 6.1.1 and/or 7.0.0** on the compute nodes, one install per version.
  The default conformer search uses g-xTB, which needs an ORCA build whose
  `otool_xtb` knows `--gxtb` (see [ORCA versions](operations.md#orca-versions)).
- **A shared filesystem** (NFS, Lustre, BeeGFS) that the controller and every
  compute node can reach. All data lives under one directory on it.
- Optional: **NBO 7** for the NBO and Reactivity categories, and **OpenBabel**
  as a fallback for SMILES that RDKit cannot embed (e.g. SF5 groups).

RDKit is installed with the package. Without it no SMILES can be turned into
a geometry.

## Install

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[webapp]"
```

The `webapp` extra serves the dashboard and the REST API. Add more extras as
needed:

| Extra | Adds |
| --- | --- |
| `webapp` | dashboard and REST API (FastAPI, uvicorn) |
| `mcp` | the MCP endpoint at `/mcp` (includes `webapp`) |
| `openbabel` | OpenBabel fallback embedding; needs `libXrender` on the host |
| `dev` | `webapp` plus pytest and httpx |
| `docs` | MkDocs Material, to build these docs |

## Configure

A config file only needs the keys you change; everything else comes from
`config/default.toml`. A minimal one:

```toml
[storage]
data_path = "/shared/autodft_data"   # database, job folders and exports

[orca.versions]
"6.1" = "/opt/orca-6.1.1/orca"
"7.0" = "/opt/orca-7.0.0/orca"

[slurm]
partition = "CPU"

[api]
port = 8085
```

`config/reaction.toml` is the production config of the reference cluster and
a good template. Every key is listed in
[Configuration](reference/configuration.md). Unknown keys and wrong types stop
every command with an error.

## Create the database

```bash
autodft admin init-db --config config/reaction.toml
```

This creates `data_path`, its `comp_data/` and `export_data/` folders, the
database and the six seeded ORCA headers. On the first run it also creates
the `admin` account and logs its API key **once**, in a banner. Copy the key
now. If you lose it:

```bash
autodft admin rotate-key admin --config config/reaction.toml
```

## Start the controller

```bash
python -m autodft admin run --config config/reaction.toml
```

This runs the worker loop and, with `[api] enabled = true`, the dashboard at
`http://<host>:<port>/`. Keep it running in `screen` or `tmux`; Ctrl-C stops
it. See [Operations](operations.md) for details.

The dashboard speaks plain HTTP. From outside the cluster network, use an SSH
tunnel:

```bash
ssh -L 8085:localhost:8085 <controller-host>
```

## Accounts and API keys

Sign in at `http://<host>:<port>/login` with a username and that account's API
key. Every other account is created by admin, in **Admin → Users** or over the
API:

```bash
curl -s -X POST http://localhost:8085/api/admin/users \
     -H "X-AutoDFT-API-Key: $ADMIN_KEY" \
     -H 'Content-Type: application/json' \
     -d '{"username": "alice"}'
```

The response carries the new key once. A user sees only their own projects;
admin sees everything.

## Your first submission

Submit ethanol into project `alcohols`:

```bash
autodft submit --config config/reaction.toml --smiles CCO --project alcohols
```

The CLI submits as `admin` unless you pass `--user`, so the project is stored
as `admin/alcohols`. Over REST, the project lands in the namespace of the key's
owner:

```bash
curl -s -X POST http://localhost:8085/api/submit \
     -H "X-AutoDFT-API-Key: $AUTODFT_API_KEY" \
     -H 'Content-Type: application/json' \
     -d '{"smiles": "CCO", "project": "alcohols"}'
```

Follow its progress:

```bash
autodft status --project admin/alcohols
autodft search tasks --project admin/alcohols
```

Once the singlepoints have finished, read the energies and export a CSV:

```bash
autodft results --project admin/alcohols --view energies
autodft export --project admin/alcohols --config config/reaction.toml
# -> <data_path>/export_data/admin/alcohols/alcohols.csv
```

Or open **Project Overview** in the dashboard. Next: [Submitting](guide/submitting.md).
