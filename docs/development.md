# Development

## Layout

| Path | Contents |
| --- | --- |
| `autodft/service.py` | the seven verbs every interface calls |
| `autodft/cli/` | the Typer CLI |
| `autodft/api/` | FastAPI routes, the dashboard, the MCP server |
| `autodft/engine/` | controller loop, state machine, SLURM scheduler |
| `autodft/qm/orca/` | ORCA input generation, output parsers, retry strategies, default headers |
| `autodft/analysis/`, `autodft/extraction/` | analyses and exports |
| `autodft/ts/` | transition-state mapping and endpoints |
| `autodft/models/` | SQLModel tables |
| `config/` | `default.toml` (every key) and `reaction.toml` (production) |
| `examples/` | runnable Python and REST scripts |
| `tests/` | the pytest suite |

## Tests

Install the `dev` extra (add `mcp` to run the MCP tests, which skip without
the SDK):

```bash
pip install -e ".[dev,mcp]"
```

Run the suite from the repository root:

```bash
.venv/bin/python -m pytest -q
```

The tests need no SLURM, ORCA or network; they run on fixtures under
`tests/fixtures/`.

**REST goldens.** `tests/test_rest_goldens.py` compares the API's responses
with stored snapshots. After a reviewed change to a response, regenerate
them and commit the diff:

```bash
REGEN_GOLDENS=1 .venv/bin/python -m pytest tests/test_rest_goldens.py
```

**ORCA fixtures.** `tests/fixtures/orca6` and `orca7` hold the same outputs
from both versions, trimmed with `tests/fixtures/trim_orca.py`;
`tests/test_orca_versions.py` runs every parser on both.

Two tests keep these docs in step with the code:
`tests/test_config_defaults.py` checks that
[Configuration](reference/configuration.md) names every config key, and
`tests/test_failure_docs.py` that [Operations](operations.md#failure-handling)
names every way a task fails.

## Docs

The docs are plain Markdown in `docs/`, readable on GitHub and built with
MkDocs Material:

```bash
pip install -e ".[docs]"
mkdocs serve                # http://127.0.0.1:8000
mkdocs build --strict       # what CI runs
```

Use relative links between pages (`[x](guide/submitting.md)`) so they work
in both places. A push to `main` builds the site and deploys it to GitHub
Pages (`.github/workflows/docs.yml`). Set the repository's **Settings → Pages →
Source** to **GitHub Actions** once; `enablement: true` in the workflow can
only do that with a token that has admin rights.
