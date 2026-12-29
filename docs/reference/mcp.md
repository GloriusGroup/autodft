# MCP

The seven verbs of the [Python API](python.md) are also
[MCP](https://modelcontextprotocol.io) tools, `autodft_submit`,
`autodft_status`, `autodft_search`, `autodft_results`, `autodft_export`,
`autodft_rerun` and `autodft_cancel`, served at `/mcp` on the
dashboard's host and port (streamable HTTP, stateless, JSON responses). There
is no stdio server.

## Enable

```bash
pip install -e ".[mcp]"
```

```toml
[api]
mcp = true
```

Then restart the controller. `config/reaction.toml` has it on; see
[`[api]`](configuration.md#api).

## Authentication

Every request sends an API key, as `X-AutoDFT-API-Key: adft_…` or
`Authorization: Bearer adft_…` (see [REST authentication](rest.md#authentication)
for keys and accounts). The session cookie is not accepted, a request with a
foreign `Origin` is refused (403), and there is no OAuth. The key's owner is
the caller of every tool; no tool takes a user.

## Client setup

Claude Code:

```bash
claude mcp add --transport http autodft http://<controller>:<port>/mcp \
    --header "Authorization: Bearer <your API key>"
```

A client configured in JSON (for Claude Code, a project's `.mcp.json`):

```json
{
  "mcpServers": {
    "autodft": {
      "type": "http",
      "url": "http://<controller>:<port>/mcp",
      "headers": {"Authorization": "Bearer <your API key>"}
    }
  }
}
```

## Tools

| Tool | Kind | Notes |
| --- | --- | --- |
| `autodft_submit(spec, dry_run, atomic, detail)` | write | `spec` is the submission (molecules, `extend` or `reactions`) |
| `autodft_status(project, molecule_id, reaction_id, operation_id, view, detail)` | read | poll an export with `operation_id` |
| `autodft_search(kind, project, status, type, task_id, limit, offset)` | read | `limit` 1–500, default 50; reactions need no project |
| `autodft_results(project, view, molecule_id, task_id, file, reaction_id, operation_id, detail)` | read | `view="file"` names a file and its download route |
| `autodft_export(project, format, all_conformers, keep_gbw, archive, confirm)` | destructive | always in the background; `files` downloads as one zip |
| `autodft_rerun(task_id, project, reaction_id, all_projects, force, dry_run)` | destructive | task reruns are admin's |
| `autodft_cancel(molecule_id, project, reaction_id, confirm, dry_run, delete_exports, unfinished)` | destructive | a preview unless `dry_run=false` with the confirmation; `unfinished=true` takes a project's molecules with work still open, confirmed with `unfinished in <owner/project>` |

`spec` takes the fields of the REST submit body (see
[Submitting](../guide/submitting.md#cli-flags-and-rest-fields)).

## Playbook

An agent sees only what the server sends, so the playbook is in the
`initialize` instructions:

- **Library:** `autodft_submit` with `dry_run=True` and read `rejected`;
  `autodft_submit`; poll `autodft_status(project)` until its status is
  `complete` (or `complete_with_failures`), which lists the molecule ids;
  then `autodft_results`. `autodft_submit` returns queue entries
  (`queue_id`), not molecules: the controller makes the molecule when it
  expands the entry (an Extend's entries name their `molecule_id`).
- **Transition states:** every species must be a finished molecule of the
  project, so submit and wait first; submit `spec.reactions` with the state
  ids from `autodft_status(molecule_id)`; poll `autodft_status(reaction_id)`, which holds the
  barriers.
- `autodft_cancel` and `autodft_export(archive=True)` need `confirm`, the exact value a
  refusal names.
- The agent cannot download files or see the user's API key: it gives the
  user the download route.
- Answer the user in plain language, without tool-call syntax.

Each tool description starts with when to use it and the usual next step.

## Output policy

Tool results carry values (energies, barriers, rates, shifts, statuses, ids),
never file content. `autodft_results(view="file")` returns the file's `filename`,
`bytes` and `download` (`method`, the REST `path`, the `url` on this server,
and `auth`, the header that carries the key); the user fetches it with their
API key, sent as `Authorization: Bearer <key>` or `X-AutoDFT-API-Key: <key>`. A failed task's
`out` and a conformer search's `out` and ensemble `xyz` are named too.
`autodft_export` writes files on the server; once `autodft_status(operation_id)` is
`successful`, it carries `download`: the file, or for `files` the tree as one
zip (`bytes` is null, `result.downloadable` true). A path on the server is labelled `server_path`; the
client cannot read it.

A failed job carries `orca_error`, ORCA's own error lines (for example
`INPUT ERROR / UNRECOGNIZED OR DUPLICATED KEYWORD(S) IN SIMPLE INPUT LINE / …`),
in `autodft_status(molecule_id)` and `autodft_search(kind="jobs")`. `autodft_results(view="energies")`
names each singlepoint's molecule, SMILES, state and type, and an Extend lists
per molecule what it `adds` and how many tasks it keeps (`kept_tasks`); it
never reruns them. Wherever a failed task or job shows an input-error
`orca_error` (`autodft_status(molecule_id)` concise or detailed,
`autodft_search` tasks and jobs), it carries `next`: resubmit with a different
header, which makes new states that re-run their own optimisation too; a rerun
repeats the same input, and task reruns are admin-only.

Energies, photophysics and reactions name their `method`, the singlepoint
level and solvation (for example `wB97X-D3/def2-TZVP, CPCM(MeCN)`). A reaction
names its current `stage` and `stage_started_at`. The overview
(`autodft_status` with no target) has `server_time`, `open_tasks` per project,
`open_molecules` per project (the count and up to ten ids and SMILES with work
still open) and `typical_runtime_minutes` per task type (the median of your latest
successful jobs). A confirmed `autodft_cancel(unfinished=true)` lists per
molecule what was deleted and the SLURM jobs cancelled, with totals.

## Detail

`autodft_submit`, `autodft_status` and `autodft_results` take `detail`: `concise` (the default) or
`detailed` (the payload the REST API returns). Concise changes only the large
views; the rest are the same either way.

| Call | Concise keeps |
| --- | --- |
| `autodft_submit` | the SMILES checks with a warning |
| `autodft_status(project, view="molecules")` | per state: task status counts, failed task ids, conformers that lost bonds |
| `autodft_status(molecule_id)` | the molecule's states with counts; each task's id, state, type, status and a failed one's `fail_reason` and `orca_error` |
| `autodft_status(reaction_id)` | the reaction without its conformers' xyz and mode vectors |
| `autodft_results(view="conformers")` | energies, exclusion and the compact observables; `omitted` names the rest |
| `autodft_results(view="state_analysis")` | per molecule the lowest-energy triplet, ox and red values and the picked conformers |
| `autodft_results(view="methods")` | headers, Advanced settings, categories and pipeline settings, without the generated ORCA inputs |

## Resources

The docs pages are read-only resources, `text/markdown`, read from the
repository's `docs/` at each request: `autodft://docs/index`,
`autodft://docs/guide/submitting`, `autodft://docs/guide/transition-states`,
`autodft://docs/guide/photophysics`, `autodft://docs/guide/results`,
`autodft://docs/reference/mcp` and `autodft://docs/reference/configuration`.
An install without the repository's `docs/` offers none. A refusal that
points at `docs/<page>.md` means the resource `autodft://docs/<page>`.

## Discovery

- **`initialize`** returns the server name `autodft`, its version and the
  playbook.
- **`tools/list`** gives each tool's description, an input schema in which
  every argument and every `spec` field (`$defs`) has a description, an
  output schema, and hints: `autodft_status`, `autodft_search` and `autodft_results` are
  `readOnlyHint` (and idempotent); `autodft_submit` writes but is not destructive;
  `autodft_export`, `autodft_rerun` and `autodft_cancel` are `destructiveHint`. No tool is
  open-world.
- **`resources/list`** and **`resources/read`** serve the docs pages.
- **`tools/call`** returns `structuredContent`, with the same JSON as text
  content.

A refusal is an error result (`isError`) whose structured content is
`{"detail", "code", "status", ...}`, with the [REST error codes](rest.md#errors).
Refusals met in normal use say what to do next: an unknown id points at
`autodft_search`, a missing confirmation names the exact value, and an invalid SMILES,
a species not ready for a reaction or a refused Extend points at its docs page.
An argument a tool does not take is refused with `invalid_request`, naming it.
Other invalid arguments are the SDK's plain-text error results, and any other
failure has code `internal` (status 500).
