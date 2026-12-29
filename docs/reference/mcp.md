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
| `submit(spec, dry_run, atomic)` | write | `spec` is the submission (molecules, `extend` or `reactions`) |
| `status(project, molecule_id, reaction_id, operation_id, view)` | read | poll an export with `operation_id` |
| `search(kind, project, status, type, task_id, limit, offset)` | read | `limit` 1–500, default 50 |
| `results(project, view, molecule_id, task_id, file, reaction_id, operation_id, offset, max_bytes)` | read | `view="file"` returns the content, 256 KiB per call by default, up to 1 MiB; an xlsx comes base64 |
| `export(project, format, all_conformers, keep_gbw, archive, confirm)` | destructive | always in the background; fetch the file with `results(view="file", operation_id=…)` |
| `rerun(task_id, project, reaction_id, all_projects, force, dry_run)` | destructive | task reruns are admin's |
| `cancel(molecule_id, project, reaction_id, confirm, dry_run, delete_exports)` | destructive | a preview unless `dry_run=false` with the confirmation |

`spec` takes the fields of the REST submit body (see
[Submitting](../guide/submitting.md#cli-flags-and-rest-fields)).

## Discovery

A client learns everything from the server:

- **`initialize`** returns the server name `autodft`, its version and short
  instructions: what autodft does, that projects are `owner/project` (a bare
  name is yours), and that `cancel` and `export(archive)` preview or need
  `confirm`.
- **`tools/list`** gives each tool a description whose first line says when to
  use it, an input schema in which every argument and every `spec` field
  (`$defs`) has a description, an output schema, and hints: `status`,
  `search` and `results` are `readOnlyHint` (and idempotent); `submit` writes
  but is not destructive; `export`, `rerun` and `cancel` are
  `destructiveHint`. No tool is open-world.
- **`tools/call`** returns `structuredContent`, with the same JSON as text
  content.

A refusal is an error result (`isError`) whose structured content is
`{"detail", "code", "status", ...}`, with the [REST error codes](rest.md#errors);
an argument a tool does not take is refused with `invalid_request`, naming it.
Other invalid arguments are the SDK's plain-text error results, and any other
failure has code `internal` (status 500).
