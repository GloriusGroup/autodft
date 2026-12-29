# Python API

On the controller host you can call the same verbs as the REST API and MCP
in-process, through `autodft.service`. Register the settings first:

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
`autodft.refusals.Refused` (`detail`, `code`, `status`) when it declines; the
codes are the [REST error codes](rest.md#errors). The verbs are the
[MCP tools](mcp.md#tools); `export` also takes `wait` and `output` (admin's).

## Examples

`examples/01_submit_via_python.py` also refuses to run while the controller
lock names another host. The examples that open the database (`01`, `03`,
`04`) have no default config: set `AUTODFT_CONFIG` (read by the examples only)
to the file you pass the CLI as `--config`, or pass `open_database(config_path)`:

```bash
AUTODFT_CONFIG=config/local.toml python examples/01_submit_via_python.py
```
