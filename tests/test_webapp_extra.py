"""The library and the CLI work without the webapp extra; `autodft admin run` asks for it only for the dashboard."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# Imports of the webapp extra raise, as if it were not installed.
_BLOCK = textwrap.dedent("""
    import sys

    class _NoWebapp:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in {"fastapi", "starlette", "uvicorn", "multipart", "python_multipart"}:
                raise ImportError(f"No module named {name!r} (webapp extra blocked)")

    sys.meta_path.insert(0, _NoWebapp())
""")


def _python(code: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", _BLOCK + textwrap.dedent(code)], cwd=cwd, capture_output=True,
                          text=True, env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(REPO)}, timeout=300)


def test_the_library_imports_without_the_webapp_extra(tmp_path):
    result = _python("""
        import autodft.service, autodft.cli.main, autodft.engine.pipeline
        import autodft.extraction.extractor, autodft.analysis.state_analysis, autodft.qm.orca.input_generator
        assert "fastapi" not in sys.modules and "starlette" not in sys.modules
        try:
            import fastapi
        except ImportError:
            print("ok")
    """, tmp_path)
    assert result.returncode == 0 and result.stdout.strip() == "ok", result.stderr


@pytest.mark.parametrize("enabled", [False, True])
def test_run_needs_the_extra_only_for_the_dashboard(tmp_path, enabled):
    config = tmp_path / "site.toml"
    config.write_text(f'[storage]\ndata_path = "{tmp_path / "data"}"\n[api]\nenabled = {str(enabled).lower()}\n')
    result = _python(f"""
        from typer.testing import CliRunner
        from autodft.cli.main import app
        out = CliRunner().invoke(app, ["admin", "run", "--config", {str(config)!r}, "--scheduler", "local", "--once"])
        print(out.exit_code, out.output)
    """, tmp_path)
    assert result.returncode == 0, result.stderr
    if enabled:
        assert result.stdout.startswith("1 ") and "webapp extra" in result.stdout
        assert not (tmp_path / "data" / "autodft.db").exists()
    else:
        assert result.stdout.startswith("0 ") and "Tick complete" in result.stdout
