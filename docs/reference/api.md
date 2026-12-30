# REST and MCP API

The controller serves a JSON API on the dashboard's host and port
(`[api] host`, `[api] port`) while `[api] enabled = true`. It needs the
`webapp` extra. The OpenAPI schema with every field is at `/docs` and
`/openapi.json` once you are signed in.

## Authentication

Every route except `/login`, `/logout` and `/static/*` needs a credential:

| Credential | Sent as |
| --- | --- |
| API key | `X-AutoDFT-API-Key: adft_…` or `Authorization: Bearer adft_…` |
| Session cookie | `autodft_auth`, set by `POST /login` (form fields `username`, `password` = the API key) |

```bash
curl -s http://localhost:8085/api/whoami -H "X-AutoDFT-API-Key: $AUTODFT_API_KEY"
```

- Keys are shown once, when an account is created or its key rotated, and
  stored only as a hash. Rotating a key ends every session signed in with it.
- A request signed in by cookie that is not `GET`/`HEAD`/`OPTIONS` must also
  send `X-Requested-With` (any value), else 403.
- Unauthenticated `/api/*` requests get 401; browsers are redirected to
  `/login`.
- The server speaks plain HTTP. Use an SSH tunnel or a TLS proxy from outside
  the cluster network.

**Accounts.** Admin (the `admin` account `init-db` creates, or one created
with role `admin`) reaches everything. A user reaches only their own projects
and never `/api/admin/*`. Another user's project answers
404, not 403.

**Projects.** Stored as `owner/project`, written `owner:project` in a URL
(`/api/projects/alice:screening`), and sent as a bare name in a submit body.
A bare name in a URL means yours.

## Errors

Errors are JSON: `{"detail": "...", "code": "..."}`. Codes:
`invalid_request`, `invalid_option`, `invalid_smiles`, `invalid_name`,
`confirmation_required`, `unauthenticated`, `forbidden`, `not_found`,
`conflict`, `project_busy`, `unavailable`. A malformed body or an unknown field
is FastAPI's 422.

## Routes

`{name}` is a project. "Admin" routes answer 403 to everyone else.

### Account and cluster

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/whoami` | your account and the bare names of your projects |
| GET | `/api/cluster` | queue length and whether your failure breaker is tripped |
| GET | `/api/overview` | counts of your molecules, tasks, jobs and queue |
| GET | `/api/molecules` | molecules (`?project=&limit=&offset=`) |
| GET | `/api/molecules/{id}` | one molecule with states, tasks, jobs and `retry_actions` |
| GET | `/api/tasks` | tasks (`?status=&type=&limit=`) |
| GET | `/api/jobs` | newest jobs (`?status=&limit=`, at most 500); `X-Total-Count` counts all |
| GET | `/api/queue` | submissions not expanded yet |
| GET | `/api/entrypoints/failed` | submissions that could not be expanded |

### Submission

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/api/validate-smiles` | check one SMILES (`{"smiles"}`) |
| POST | `/api/validate-smiles-batch` | check up to 100 (`{"smiles_list"}`) |
| GET | `/api/advanced-defaults` | the Advanced defaults and choices, the ORCA versions |
| GET | `/api/submit-defaults?project=` | the headers, Advanced settings and ORCA version a Submit naming none of them gets in the project, and which came from the project |
| POST | `/api/submit` | queue one molecule; 400 with the reason if refused |
| POST | `/api/submit-batch` | queue up to 10 000 (`smiles_list`); refused lines come back in `rejected` |
| GET | `/api/projects/{name}/extend-info` | what the project's molecules already have |
| POST | `/api/projects/{name}/extend` | add states and categories to the project's molecules |

The submit body fields are described in
[Submitting](../guide/submitting.md#cli-flags-and-rest-fields).

```bash
curl -s -X POST http://localhost:8085/api/submit-batch \
     -H "X-AutoDFT-API-Key: $AUTODFT_API_KEY" -H 'Content-Type: application/json' \
     -d '{"smiles_list": ["c1ccccc1", "Cc1ccccc1"], "project": "aromatics", "request_spec_uvvis": true}'
```

A molecule already in the project, or still queued for it, without UV/Vis
comes back in `rejected` with the reason (see
[resubmitting](../guide/submitting.md#extend-a-project)).

### Projects and results

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/projects` | your projects with counts (qualified names) |
| GET | `/api/projects/{name}` | progress, success rate, one row per molecule |
| GET | `/api/projects/{name}/molecules-detail` | per-conformer status |
| GET | `/api/projects/{name}/sp-energies` | singlepoint energies, G on relaxed ones |
| GET | `/api/projects/{name}/sp-densities` | which singlepoints have density cubes |
| POST | `/api/projects/{name}/densities/{task_id}/{kind}` | one cube (`eldens`, `spindens`), built if needed; 503 while busy |
| GET | `/api/projects/{name}/tasks/{task_id}/files/{kind}` | a successful task's `out` or an optimisation's `xyz` |
| GET | `/api/projects/{name}/state-analysis` | triplet, redox and reorganisation energies |
| POST | `/api/projects/{name}/state-analysis/export` | the same as XLSX (background job) |
| GET | `/api/projects/{name}/photophysics` | UV/Vis, IR, NMR, ESD and NBO (`?molecule_id=` for detail) |
| GET | `/api/projects/{name}/methods` | headers, settings, ORCA inputs, pipeline config |

### Exports and background jobs

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/api/projects/{name}/export` | start an export (`?format=&all_conformers=&keep_gbw=`); 202 |
| POST | `/api/projects/{name}/archive` | Export and Delete; body `{"confirm": "<owner/project>", "all_conformers", "keep_gbw"}`; 202 |
| GET | `/api/projects/{name}/jobs` | the project's background jobs, newest first |
| GET | `/api/jobs/{id}` | one background job |
| GET | `/api/jobs/{id}/download` | the file a finished export wrote |

`format` is `csv`, `json`, `files`, `xlsx`, `photophysics` or `reactivity`
(see [Exports](../guide/results.md#exports)).

### Transition states

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/projects/{name}/ts/species` | species that can take part, by method family |
| GET | `/api/projects/{name}/ts/candidates?reactants=a,b` | allowed products, with the existing reactions to each |
| POST | `/api/projects/{name}/ts/preview` | the atom mapping and bond changes |
| POST | `/api/projects/{name}/ts` | create one reaction, or `{"reactions": [...]}` all or nothing |
| GET | `/api/projects/{name}/ts` | the project's reactions |
| GET | `/api/projects/{name}/ts/{id}` | one reaction with its results |
| POST | `/api/projects/{name}/ts/{id}/retry` | restart at the failed stage |
| GET / POST | `/api/projects/{name}/ts/{id}/delete-preview`, `…/delete` | delete a reaction |
| GET | `/api/projects/{name}/ts/{id}/files/{kind}` | `xyz`, `out`, `mep`, `interp`, `irc` |

### Headers

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/headers` | defaults and stored headers (`?kind=&include_deleted=`) |
| POST | `/api/headers` | create (admin) |
| PUT | `/api/headers/{id}` | edit (admin); a header in use is saved as a new one |
| DELETE | `/api/headers/{id}` | soft-delete (admin); 409 while an unfinished task uses it |

### Deleting

Each delete has a preview that only counts, and a `POST` that needs an exact
`confirm` string.

| Method | Path | Confirm with |
| --- | --- | --- |
| GET / POST | `/api/projects/{name}/wipe-preview`, `/api/projects/{name}/wipe` | the qualified project name; `delete_exports: true` also removes the export folder |
| GET / POST | `/api/molecules/{id}/wipe-preview`, `/api/molecules/{id}/wipe` | the molecule's SMILES |
| GET / POST | `/api/admin/reset-preview`, `/api/admin/reset-database` | `RESET THE DATABASE` (admin) |
| GET | `/api/wipe-status` | progress of a deletion still running |

### Admin

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/admin/users` | accounts |
| POST | `/api/admin/users` | create (`{"username", "display_name", "role"}`); the response carries the key once |
| POST | `/api/admin/users/{username}` | `{"active": false}` deactivates, `true` reactivates |
| POST | `/api/admin/users/{username}/rotate-key` | new key; the old one stops working |
| POST | `/api/admin/projects/{name}/reassign` | move a project to `{"owner": ...}` |
| GET | `/api/admin/circuit-breaker` | per-owner breaker states |
| POST | `/api/admin/circuit-breaker/reset` | reset `{"owner": ...}`, or every owner without a body |
| GET / POST | `/api/admin/submission-hold` | read or set the manual hold (`{"reason"}`) |
| POST | `/api/admin/submission-hold/release` | resume submission |
| GET / POST | `/api/admin/disk-usage` | the last measurement / start a new one |

## MCP

The seven verbs are also [MCP](https://modelcontextprotocol.io) tools, at
`/mcp` on the dashboard's server (streamable HTTP, stateless, JSON responses).
Enable it:

```bash
pip install -e ".[mcp]"
```

```toml
[api]
mcp = true
```

Then restart the controller. Every request needs an API key header; the
session cookie is not accepted, and a foreign `Origin` is refused. There is no
OAuth. The key's owner is the caller of every tool. With Claude Code:

```bash
claude mcp add --transport http autodft http://<controller>:<port>/mcp \
    --header "Authorization: Bearer <your API key>"
```

| Tool | Kind | Notes |
| --- | --- | --- |
| `submit(spec, dry_run, atomic)` | write | `spec` is the submission (molecules, `extend` or `reactions`) |
| `status(project, molecule_id, reaction_id, operation_id, view)` | read | poll an export with `operation_id` |
| `search(kind, project, status, type, task_id, limit, offset)` | read | `limit` 1–500, default 50 |
| `results(project, view, molecule_id, task_id, file, reaction_id, operation_id, offset, max_bytes)` | read | `view="file"` returns the content, 256 KiB per call by default, up to 1 MiB; an xlsx comes base64 |
| `export(project, format, all_conformers, keep_gbw, archive, confirm)` | destructive | always in the background; fetch the file with `results(view="file", operation_id=…)` |
| `rerun(task_id, project, reaction_id, all_projects, force, dry_run)` | destructive | task reruns are admin's |
| `cancel(molecule_id, project, reaction_id, confirm, dry_run, delete_exports)` | destructive | a preview unless `dry_run=false` with the confirmation |

A refusal is an error result with `{"detail", "code", "status"}`; an argument
a tool does not take is refused with `invalid_request`, naming it. There is no
stdio server. Over REST, MCP and the CLI a refusal's `detail` is cut after
1000 characters, so a huge input is not echoed back in full.

## Python

On the controller host you can call the same verbs in-process. Register the
settings first:

```python
from autodft import service
from autodft.api.identity import local_admin
from autodft.config import load_settings, set_active_settings
from autodft.db import init_db

settings = load_settings("config/local.toml")
set_active_settings(settings)
init_db(settings)

admin = local_admin()
service.submit(admin, service.Submission(smiles_list=["CCO", "CCN"], project="alcohols"), dry_run=True)
service.status(admin, project="admin/alcohols")
service.export(admin, "admin/alcohols", "csv", wait=True)
```

Each verb returns JSON-serialisable data and raises
`autodft.refusals.Refused` (`detail`, `code`, `status`) when it declines. See
`examples/01_submit_via_python.py`, which also refuses to run while the
controller lock names another host.

The examples that open the database (`01`, `03`, `04`) have no default
config: set `AUTODFT_CONFIG` (read by the examples only) to the file you pass
the CLI as `--config`, or pass `open_database(config_path)`:

```bash
AUTODFT_CONFIG=config/local.toml python examples/01_submit_via_python.py
```

The REST examples (`02`, `05`) take `BASE_URL` at the top and the key from
`AUTODFT_API_KEY`; a user's key is enough, and `05` waits for each export
job before starting the next.
