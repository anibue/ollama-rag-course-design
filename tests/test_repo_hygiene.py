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
