"""Offline repo hygiene tests: community files, tooling, CI, compose wiring."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_community_files_present():
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "MIT License" in license_text
    for name in ("CONTRIBUTING.md", "SECURITY.md", "CODE_OF_CONDUCT.md"):
        content = (ROOT / name).read_text(encoding="utf-8").strip()
        assert content, f"{name} must not be empty"
    issue_templates = list((ROOT / ".github" / "ISSUE_TEMPLATE").glob("*.md"))
    assert len(issue_templates) >= 2
    assert (ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md").exists()
    checklist = (ROOT / "docs" / "release-checklist.md").read_text(encoding="utf-8")
    assert "HF" in checklist
    assert "个人信息" in checklist


def _load_commit_style_module():
    import importlib.util

    path = ROOT / "scripts" / "check_commit_style.py"
    spec = importlib.util.spec_from_file_location("check_commit_style", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_commit_style_regex():
    mod = _load_commit_style_module()
    assert mod.is_conventional("feat: add hybrid retrieval")
    assert mod.is_conventional("docs: add P2 evaluation harness implementation plan")
    assert not mod.is_conventional("update stuff")
    assert mod.is_conventional("Merge branch 'x' into y")  # merges are skipped


def test_commit_style_on_recent_range():
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_commit_style.py"),
         "ee6a68b..HEAD"],
        capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_ci_workflow_parses():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "ruff check" in ci
    assert "pytest tests" in ci
    for job in ("lint", "commit-style", "test"):
        assert job in ci
    assert "python-version" in ci


def test_compose_stack_parses_and_wired():
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "ollama" in compose
    assert "app" in compose
    assert "OLLAMA_BASE_URL=http://ollama:11434" in compose
    assert (ROOT / "Dockerfile").exists()
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "OLLAMA_BASE_URL" in env_example


def test_heavy_artifacts_untracked_but_on_disk():
    import subprocess

    proc = subprocess.run(
        ["git", "ls-files", "--", "results", "legacy/knowledge_index.json"],
        capture_output=True, text=True, timeout=60, cwd=str(ROOT),
    )
    assert proc.stdout.strip() == ""
    # untracked paths stay on the local working copy; fresh clones have none
    import pytest

    for p in (ROOT / "results", ROOT / "legacy" / "knowledge_index.json"):
        if not p.exists():
            pytest.skip("heavy artifacts not on disk (fresh checkout)")
