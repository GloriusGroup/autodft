# MCP

The seven verbs of the [Python API](python.md) are also
[MCP](https://modelcontextprotocol.io) tools, served at `/mcp` on the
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
| `submit(spec, dry_run, atomic, detail)` | write | `spec` is the submission (molecules, `extend` or `reactions`) |
| `status(project, molecule_id, reaction_id, operation_id, view, detail)` | read | poll an export with `operation_id` |
| `search(kind, project, status, type, task_id, limit, offset)` | read | `limit` 1–500, default 50; reactions need no project |
| `results(project, view, molecule_id, task_id, file, reaction_id, operation_id, detail)` | read | `view="file"` names a file and its download route |
| `export(project, format, all_conformers, keep_gbw, archive, confirm)` | destructive | always in the background; `files` downloads as one zip |
| `rerun(task_id, project, reaction_id, all_projects, force, dry_run)` | destructive | task reruns are admin's |
| `cancel(molecule_id, project, reaction_id, confirm, dry_run, delete_exports, unfinished)` | destructive | a preview unless `dry_run=false` with the confirmation; `unfinished=true` takes a project's molecules with work still open, confirmed with `unfinished in <owner/project>` |

`spec` takes the fields of the REST submit body (see
[Submitting](../guide/submitting.md#cli-flags-and-rest-fields)).

## Playbook

An agent sees only what the server sends, so the playbook is in the
`initialize` instructions:

- **Library:** `submit` with `dry_run=True` and read `rejected`; `submit`;
  poll `status(project)` until its status is `complete` (or
  `complete_with_failures`); then `results`.
- **Transition states:** every species must be a finished molecule of the
  project, so submit and wait first; submit `spec.reactions` with the state
  ids from `status(molecule_id)`; poll `status(reaction_id)`, which holds the
  barriers.
- `cancel` and `export(archive=True)` need `confirm`, the exact value a
  refusal names.
- Answer the user in plain language, without tool-call syntax.

Each tool description starts with when to use it and the usual next step.

## Output policy

Tool results carry values (energies, barriers, rates, shifts, statuses, ids),
never file content. `results(view="file")` returns the file's `filename`,
`bytes` and `download` (`method`, the REST `path`, and the `url` on this
server); fetch it there with your API key. A failed task's `out` is named too.
`export` writes files on the server; once `status(operation_id)` is
`successful`, it carries `download`: the file, or for `files` the tree as one
zip (`bytes` is null). A path on the server is labelled `server_path`; the
client cannot read it.

A failed job carries `orca_error`, ORCA's own error lines (for example
`INPUT ERROR / UNRECOGNIZED OR DUPLICATED KEYWORD(S) IN SIMPLE INPUT LINE / …`),
in `status(molecule_id)` and `search(kind="jobs")`. `results(view="energies")`
names each singlepoint's molecule, SMILES, state and type, and an Extend lists
per molecule what it `adds` and how many tasks it keeps (`kept_tasks`); it
never reruns them.

## Detail

`submit`, `status` and `results` take `detail`: `concise` (the default) or
`detailed` (the payload the REST API returns). Concise changes only the large
views; the rest are the same either way.

| Call | Concise keeps |
| --- | --- |
| `submit` | the SMILES checks with a warning |
| `status(project, view="molecules")` | per state: task status counts, failed task ids, conformers that lost bonds |
| `status(molecule_id)` | the molecule's states with counts; each task's id, state, type, status and a failed one's `fail_reason` and `orca_error` |
| `status(reaction_id)` | the reaction without its conformers' xyz and mode vectors |
| `results(view="conformers")` | energies, exclusion and the compact observables; `omitted` names the rest |
| `results(view="state_analysis")` | per molecule the lowest-energy triplet, ox and red values and the picked conformers |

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
  output schema, and hints: `status`, `search` and `results` are
  `readOnlyHint` (and idempotent); `submit` writes but is not destructive;
  `export`, `rerun` and `cancel` are `destructiveHint`. No tool is
  open-world.
- **`resources/list`** and **`resources/read`** serve the docs pages.
- **`tools/call`** returns `structuredContent`, with the same JSON as text
  content.

A refusal is an error result (`isError`) whose structured content is
`{"detail", "code", "status", ...}`, with the [REST error codes](rest.md#errors).
Refusals met in normal use say what to do next: an unknown id points at
`search`, a missing confirmation names the exact value, and an invalid SMILES,
a species not ready for a reaction or a refused Extend points at its docs page.
An argument a tool does not take is refused with `invalid_request`, naming it.
Other invalid arguments are the SDK's plain-text error results, and any other
failure has code `internal` (status 500).
