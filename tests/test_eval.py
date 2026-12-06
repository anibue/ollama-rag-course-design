"""Offline tests for the eval harness: question set v2, mapping, runners."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

EXPECTED_HEADER = ["id", "category", "question", "reference_answer", "expected_source"]


def test_questions_v2_structure():
    csv_path = DATA / "eval_questions_v2.csv"
    assert csv_path.exists(), "data/eval_questions_v2.csv must exist"
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 55, "30 legacy rows plus ~25 new public_kb rows"
    assert list(rows[0].keys()) == EXPECTED_HEADER
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "ids must be unique"
    for r in rows:
        assert r["question"].strip(), f"empty question on id {r['id']}"
        assert list(DATA.rglob(r["expected_source"])), (
            f"expected_source not found under data/: {r['expected_source']}"
        )
