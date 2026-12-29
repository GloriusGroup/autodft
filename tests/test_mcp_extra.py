"""Without the mcp extra the library and the dashboard work unchanged; `autodft admin run` asks for it only for /mcp."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Imports of the mcp extra raise, as if it were not installed.
_BLOCK = textwrap.dedent("""
    import sys

    class _NoMcp:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in {"mcp", "mcp_types"}:
                raise ImportError(f"No module named {name!r} (mcp extra blocked)")

    sys.meta_path.insert(0, _NoMcp())
""")


def _python(code: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", _BLOCK + textwrap.dedent(code)], cwd=cwd, capture_output=True,
                          text=True, env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(REPO)}, timeout=300)


def test_the_dashboard_works_without_the_mcp_extra(tmp_path):
    result = _python(f"""
        from fastapi.testclient import TestClient
        from autodft.api.app import create_app
        from autodft.config import Settings
        from autodft.db import init_db

        settings = Settings()
        settings.storage.data_path = {str(tmp_path / "data")!r}
        init_db(settings)
        client = TestClient(create_app(settings))
        assert client.get("/login").status_code == 200
        # Off, /mcp is a path like any other: to the sign-in page.
        response = client.post("/mcp", json={{}}, follow_redirects=False)
        assert response.status_code == 303 and response.headers["location"] == "/login?next=/mcp"
        assert "mcp" not in sys.modules
        print("ok")
    """, tmp_path)
    assert result.returncode == 0 and result.stdout.strip() == "ok", result.stderr


def test_run_needs_the_extra_only_for_mcp(tmp_path):
    config = tmp_path / "site.toml"
    config.write_text(f'[storage]\ndata_path = "{tmp_path / "data"}"\n[api]\nmcp = true\n')
    result = _python(f"""
        from typer.testing import CliRunner
        from autodft.cli.main import app
        out = CliRunner().invoke(app, ["admin", "run", "--config", {str(config)!r}, "--scheduler", "local", "--once"])
        print(out.exit_code, out.output)
    """, tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("1 ") and "mcp extra" in result.stdout
    assert not (tmp_path / "data" / "autodft.db").exists()


def test_an_mcp_without_mcpserver_is_not_the_extra(tmp_path):
    (tmp_path / "fake" / "mcp").mkdir(parents=True)
    (tmp_path / "fake" / "mcp" / "__init__.py").write_text("")
    code = "from autodft.cli.run import _mcp_installed; print(_mcp_installed())"
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=300,
                            env={"PATH": "/usr/bin:/bin", "PYTHONPATH": f"{tmp_path / 'fake'}:{REPO}"})
    assert result.returncode == 0 and result.stdout.strip() == "False", result.stderr
