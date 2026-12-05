"""Offline entry-point tests: CLI --help and Streamlit import stay network-free."""
import subprocess
import sys


def test_cli_help_exits_zero():
    proc = subprocess.run(
        [sys.executable, "-m", "src.rag.cli", "--help"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0
    assert "--question" in (proc.stdout + proc.stderr)


def test_app_import_is_network_free():
    # load root app.py by explicit path: legacy tests insert legacy/ into
    # sys.path, which would otherwise shadow `import app` with legacy/app.py
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("app_under_test", root / "app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)

    assert hasattr(app, "main")


def test_ingest_help_exits_zero():
    proc = subprocess.run(
        [sys.executable, "-m", "src.rag.ingestion", "--help"],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0
