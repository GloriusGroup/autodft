# Getting started

This page takes you from a fresh checkout to your first finished molecule.

## Prerequisites

- **Python 3.10 or newer** on the controller host.
- **SLURM** (`sbatch`, `squeue`, `sacct`, `scancel`) reachable from the
  controller.
- **ORCA 6.1.1 and/or 7.0.0** on the compute nodes, one install per version.
  The default conformer search uses g-xTB, which needs a g-xTB-patched build;
  with a stock ORCA, see [Stock ORCA](#stock-orca-without-g-xtb).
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

Copy the reference cluster's config to a file of your own and edit the copy:

```bash
cp config/reaction.toml config/local.toml
```

Set at least:

- `[storage] data_path`: a directory on the shared filesystem. It holds the
  database, the job folders and the exports.
- `[orca.versions]`: the ORCA binary of each version on the compute nodes.
- `[slurm] partition` and `[api] port`, if yours differ.

Then review the settings that are specific to the reference cluster:

| Key | Reference value | Change it to |
| --- | --- | --- |
| `[orca] nbo_exe` | an NBO 7 path on that cluster | your NBO 7 binary, or delete the line (NBO and Reactivity are then refused) |
| `[orca] extra_args` | `--bind-to none` | what your MPI needs, or `""` |
| `[pipeline.retry] max_mem_per_job_mb` | 75200 | the memory of your partition's largest node in MB, or 0 |
| `[pipeline.<stage>] time_limit` | 2–3 days | within your partition's `MaxTime` |
| `[orca] stall_minutes`, `sync_output_minutes` | 240, 10 | 0 turns the watchdog and the output sync off |

Every key is listed in [Configuration](reference/configuration.md); keys you
delete take their default. Unknown keys and wrong types stop every command
with an error.

**Pass your file to every command.** `status`, `search` and `results` fall
back to `config/reaction.toml` without `--config`, so with your own file you
pass it to them too. The examples below use `--config config/local.toml`.

## Stock ORCA without g-xTB

The default conformer search asks for g-xTB, which only a g-xTB-patched ORCA
build runs (see [ORCA versions](operations.md#orca-versions)). On a stock
ORCA it fails as `g-xTB Unavailable (ran GFN2-xTB)`. Use the seeded GFN2-xTB
header instead. Save it as `gfn2.inp`:

```
!GOAT XTB2
%GOAT
MAXEN 10.0
ENDIFF 0.2
RMSD 0.15
FREEZECISTRANS TRUE
CONFDEGEN AUTO
END
```

and add `--header-confsearch gfn2.inp` to `autodft submit`. Over REST, send
`"header_confsearch_id": 1` (its ID on a fresh database; check with
`autodft search headers --type confsearch --config config/local.toml`).

## Create the database

```bash
autodft admin init-db --config config/local.toml
```

This creates `data_path`, its `comp_data/` and `export_data/` folders, the
database and the six seeded ORCA headers. On the first run it also creates
the `admin` account and logs its API key **once**, in a banner:

```
  username : admin
  api key  : adft_...
```

Copy the key now and keep it in your shell for the examples below:

```bash
export ADMIN_KEY=adft_...
```

If you lose it, `autodft admin rotate-key admin --config config/local.toml`
prints a new one.

## Start the controller

```bash
autodft admin run --config config/local.toml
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
key. Admin creates every other account, in **Admin → Users** or over the API:

```bash
curl -s -X POST http://localhost:8085/api/admin/users \
     -H "X-AutoDFT-API-Key: $ADMIN_KEY" \
     -H 'Content-Type: application/json' \
     -d '{"username": "alice"}'
```

The response's `api_key` is shown once; hand it to the user, who keeps it as
`export AUTODFT_API_KEY=adft_...` (the name the examples and `examples/`
scripts use; the scripts that open the database also need
`AUTODFT_CONFIG=config/local.toml`, see [Python API](reference/python.md#examples)). A
user sees only their own projects; admin sees everything.

## Your first submission

Submit ethanol into project `alcohols`:

```bash
autodft submit --config config/local.toml --smiles CCO --project alcohols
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
autodft status --config config/local.toml --project admin/alcohols
autodft search tasks --config config/local.toml --project admin/alcohols
```

Once the singlepoints have finished, read the energies and export a CSV:

```bash
autodft results --config config/local.toml --project admin/alcohols --view energies
autodft export --config config/local.toml --project admin/alcohols
# -> <data_path>/export_data/admin/alcohols/alcohols.csv
```

Or open **Project Overview** in the dashboard. Next: [Submitting](guide/submitting.md).
