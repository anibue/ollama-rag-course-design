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


def run_citation(
    index, embed_model, llm, questions, out_csv, prompt_variant, config_cols, resume=False
):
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
            pipe.reset_memory()  # each eval row is an independent turn (review I-1)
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


JUDGE_COLUMNS = ["task", "id", "success", "error", "faithful", "relevant"]


def run_judge(
    index,
    embed_model,
    judge_llm,
    questions,
    out_csv,
    prompt_variant,
    config_cols,
    resume=False,
):
    """Judge answers for faithfulness and relevancy (spec §5).

    The same LLM plays generator and judge — the local default; the model
    name travels via config_cols. Judge output that does not parse simply
    scores 0.0: the row itself still succeeds (spec §5).
    """
    import asyncio

    from llama_index.core.evaluation import FaithfulnessEvaluator, RelevancyEvaluator

    from src.rag.pipeline import RAGPipeline

    faithful_eval = FaithfulnessEvaluator(llm=judge_llm)
    relevant_eval = RelevancyEvaluator(llm=judge_llm)

    def _score(res) -> float:
        if getattr(res, "score", None) is not None:
            return float(res.score)
        return float(bool(res.passing))

    done = set()
    if resume and Path(out_csv).exists():
        with open(out_csv, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("task") == "judge" and row.get("success") == "True":
                    done.add(row.get("id"))

    fieldnames = JUDGE_COLUMNS + list(config_cols.keys())
    pipe = RAGPipeline(index, judge_llm, prompt_variant=prompt_variant)
    is_new = not Path(out_csv).exists()
    with open(out_csv, "a", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if is_new:
            writer.writeheader()
        for q in questions:
            if q["id"] in done:
                continue
            pipe.reset_memory()  # each eval row is an independent turn (review I-1)
            row = {c: "" for c in fieldnames}
            row.update({"task": "judge", "id": q["id"]})
            row.update(config_cols)
            try:
                out = pipe.chat(q["question"])
                answer = "".join(out["stream"].response_gen)
                contexts = out["contexts"]
                f_res = asyncio.run(
                    faithful_eval.aevaluate(
                        query=q["question"], response=answer, contexts=contexts
                    )
                )
                r_res = asyncio.run(
                    relevant_eval.aevaluate(
                        query=q["question"], response=answer, contexts=contexts
                    )
                )
                row.update(
                    {
                        "success": True,
                        "faithful": _score(f_res),
                        "relevant": _score(r_res),
                    }
                )
            except Exception as exc:  # judge parse failure ≠ row failure (spec §5)
                row.update(
                    {
                        "success": False,
                        "error": str(exc),
                        "faithful": 0.0,
                        "relevant": 0.0,
                    }
                )
            writer.writerow(row)


def main() -> None:
    """CLI: run evaluation tasks against the local knowledge base."""
    import argparse

    from src.rag import config

    parser = argparse.ArgumentParser(
        prog="src.rag.eval",
        description="Run P2 evaluation tasks (retrieval/citation/judge) on the local RAG pipeline.",
        epilog=(
            "resume is append-only (last row wins per id); judge/citation tasks "
            "need a running Ollama — live runs are deferred until you start one."
        ),
    )
    parser.add_argument(
        "--tasks",
        default="retrieval,citation,judge",
        help="comma-separated subset of: retrieval,citation,judge",
    )
    parser.add_argument("--csv", default="data/eval_questions_v2.csv")
    parser.add_argument("--out", default="results/p2_eval.csv")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument(
        "--prompt",
        default="stepwise",
        choices=["baseline", "stepwise", "reflective"],
    )
    args = parser.parse_args()

    # everything below needs Ollama; --help exits before this line
    config.setup_proxy()
    from llama_index.embeddings.ollama import OllamaEmbedding
    from llama_index.llms.ollama import Ollama

    from src.rag.ingestion import load_index

    llm = Ollama(
        model=config.LLM_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=config.TEMPERATURE,
    )
    embed = OllamaEmbedding(
        model_name=config.EMBED_MODEL, base_url=config.OLLAMA_BASE_URL
    )
    index = load_index(str(config.CHROMA_DIR), config.COLLECTION_NAME, embed)
    questions = load_questions(Path(args.csv))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    config_cols = {
        "llm_model": config.LLM_MODEL,
        "embed_model": config.EMBED_MODEL,
        "prompt_variant": args.prompt,
        "top_k": args.top_k,
        "rerank_backend": config.RERANK_BACKEND,
    }
    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        if task == "retrieval":
            run_retrieval(
                index, embed, questions, out,
                top_k=args.top_k, config_cols=config_cols, resume=args.resume,
            )
        elif task == "citation":
            run_citation(
                index, embed, llm, questions, out,
                args.prompt, config_cols, resume=args.resume,
            )
        elif task == "judge":
            run_judge(
                index, embed, llm, questions, out,
                args.prompt,
                {**config_cols, "judge_model": config.LLM_MODEL},
                resume=args.resume,
            )
        else:
            raise SystemExit(f"unknown task: {task!r} (known: retrieval, citation, judge)")


if __name__ == "__main__":
    main()
