"""Evaluation harness: retrieval metrics, citation check, judge scoring (P2)."""
import csv
from pathlib import Path
from typing import Dict, List

from llama_index.core.evaluation import RetrieverEvaluator

from src.rag import retrieval

METRICS = ["hit_rate", "mrr", "recall", "ndcg"]
BASE_COLUMNS = ["task", "id", "success", "error"] + METRICS + ["expected_source_hit"]


def load_questions(csv_path) -> List[Dict]:
    """Load question rows; an empty file is a caller error, not an empty run."""
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"questions CSV is empty: {csv_path}")
    return rows


def source_to_node_ids(index) -> Dict[str, List[str]]:
    """Map each source filename to the node ids it produced (spec amendment #4)."""
    mapping: Dict[str, List[str]] = {}
    for node_id, node in index.docstore.docs.items():
        source = node.metadata["source"]
        mapping.setdefault(source, []).append(node_id)
    return mapping


def run_retrieval(index, embed_model, questions, out_csv, top_k, config_cols, resume=False):
    """Four retrieval metrics per question; fault-tolerant, incremental, resumable."""
    mapping = source_to_node_ids(index)
    vector, bm25 = retrieval.build_retrievers(index, top_k)
    fused = retrieval.fuse(vector, bm25, top_k)
    evaluator = RetrieverEvaluator.from_metric_names(METRICS, retriever=fused)

    done = set()
    if resume and Path(out_csv).exists():
        with open(out_csv, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("task") == "retrieval" and row.get("success") == "True":
                    done.add(row.get("id"))

    fieldnames = BASE_COLUMNS + list(config_cols.keys())
    is_new = not Path(out_csv).exists()
    with open(out_csv, "a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if is_new:
            writer.writeheader()
        for q in questions:
            if q["id"] in done:
                continue
            row = {c: "" for c in fieldnames}
            row.update({"task": "retrieval", "id": q["id"]})
            row.update(config_cols)
            try:
                expected_ids = mapping[q["expected_source"]]
                result = evaluator.evaluate(
                    query=q["question"], expected_ids=expected_ids
                )
                metrics = result.metric_dict
                retrieved = fused.retrieve(q["question"])
                got_sources = {n.node.metadata["source"] for n in retrieved}
                row.update(
                    {
                        "success": True,
                        "expected_source_hit": q["expected_source"] in got_sources,
                        **{m: float(metrics[m]) for m in METRICS},
                    }
                )
            except Exception as exc:  # one bad row must not kill the run (spec §5)
                row.update({"success": False, "error": str(exc)})
            writer.writerow(row)


CITATION_COLUMNS = ["task", "id", "success", "error", "citations", "citation_ok", "n_sources"]


def run_citation(index, embed_model, llm, questions, out_csv, prompt_variant, config_cols, resume=False):
    """Every [N] in the answer must resolve to a retrieved source (spec §5).

    No citations counts as not ok: the prompts demand them. embed_model is
    accepted for signature parity with the other runners (index is embedded).
    """
    import json
    import re

    from src.rag.pipeline import RAGPipeline

    done = set()
    if resume and Path(out_csv).exists():
        with open(out_csv, "r", encoding="utf-8-sig", newline="") as f:
            for prev in csv.DictReader(f):
                if prev.get("task") == "citation" and prev.get("success") == "True":
                    done.add(prev.get("id"))

    fieldnames = CITATION_COLUMNS + list(config_cols.keys())
    pipe = RAGPipeline(index, llm, prompt_variant=prompt_variant)
    is_new = not Path(out_csv).exists()
    with open(out_csv, "a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if is_new:
            writer.writeheader()
        for q in questions:
            if q["id"] in done:
                continue
            row = {c: "" for c in fieldnames}
            row.update({"task": "citation", "id": q["id"]})
            row.update(config_cols)
            try:
                out = pipe.chat(q["question"])
                answer = "".join(out["stream"].response_gen)
                citations = [int(n) for n in re.findall(r"\[(\d+)\]", answer)]
                n_sources = len(out["sources"])
                ok = bool(citations) and all(1 <= n <= n_sources for n in citations)
                row.update(
                    {
                        "success": True,
                        "citations": json.dumps(citations),
                        "citation_ok": ok,
                        "n_sources": n_sources,
                    }
                )
            except Exception as exc:  # one bad row must not kill the run (spec §5)
                row.update(
                    {
                        "success": False,
                        "error": str(exc),
                        "citations": "[]",
                        "citation_ok": False,
                        "n_sources": 0,
                    }
                )
            writer.writerow(row)
