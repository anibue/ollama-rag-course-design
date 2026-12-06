"""Conventional Commits gate: verify subjects in a git revision range.

Usage: python scripts/check_commit_style.py <rev-range>   (e.g. ee6a68b..HEAD)
Exit codes: 0 all subjects conform; 1 violations found; 2 git/usage error.
"""
import re
import subprocess
import sys

SUBJECT_RE = re.compile(
    r"^(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)"
    r"(\([^)]+\))?!?: .+"
)


def is_conventional(subject: str) -> bool:
    """Merge commits carry no style of their own; the rest must match."""
    if subject.startswith("Merge "):
        return True
    return bool(SUBJECT_RE.match(subject))


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python scripts/check_commit_style.py <rev-range>", file=sys.stderr)
        return 2
    try:
        proc = subprocess.run(
            ["git", "log", "--format=%s", sys.argv[1]],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
    except OSError as exc:
        print(f"git failed: {exc}", file=sys.stderr)
        return 2
    if proc.returncode != 0:
        print(proc.stderr.strip(), file=sys.stderr)
        return 2
    subjects = [line for line in proc.stdout.splitlines() if line.strip()]
    bad = [s for s in subjects if not is_conventional(s)]
    if bad:
        print("non-conventional commit subjects:")
        for s in bad:
            print(f"  {s}")
        return 1
    print(f"OK: {len(subjects)} subjects conform")
    return 0


if __name__ == "__main__":
    sys.exit(main())
