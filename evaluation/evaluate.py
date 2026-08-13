"""
Evaluation runner.

Runs the full evaluation suite (retrieval quality, latency, faithfulness)
against a live RAGPipeline using a labeled evaluation dataset, then writes
CSV reports and matplotlib/seaborn charts to `data/eval_reports/`.

Usage:
    python -m evaluation.evaluate
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless rendering, required inside Docker
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from rich.console import Console
from rich.table import Table

from evaluation.faithfulness import FaithfulnessCase, evaluate_faithfulness
from evaluation.latency import measure_latency
from evaluation.retrieval_metrics import RetrievalEvalCase, evaluate_retrieval
from app.services.rag.pipeline import RAGPipeline
from app.utils.config import get_settings
from app.utils.logger import get_logger

logger = get_logger("evaluate")
console = Console()

DEFAULT_EVAL_SET_PATH = Path(__file__).parent / "eval_dataset.json"


def load_eval_dataset(path: Path) -> list[dict]:
    """
    Load a labeled evaluation dataset.

    Expected JSON schema (list of objects):
        {
            "question": str,
            "relevant_chunk_ids": [str, ...]   // optional, for retrieval metrics
        }

    If the file does not exist, a small default set of generic questions is
    used so the evaluation script always runs end to end (without retrieval
    precision/recall/MRR, which require labeled chunk IDs).
    """
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    logger.warning(f"No eval dataset found at {path}; using generic fallback questions.")
    return [
        {"question": "What is covered in this document?"},
        {"question": "Summarize the key policies described here."},
        {"question": "What are the main obligations described in the document?"},
    ]


def run_evaluation(pipeline: RAGPipeline, dataset: list[dict], top_k: int = 5) -> dict:
    queries = [item["question"] for item in dataset]

    console.rule("[bold cyan]Running Latency Evaluation")
    latency_results = measure_latency(pipeline, queries)

    console.rule("[bold cyan]Running Retrieval + Faithfulness Evaluation")
    retrieval_cases: list[RetrievalEvalCase] = []
    faithfulness_cases: list[FaithfulnessCase] = []

    for item in dataset:
        question = item["question"]
        result = pipeline.answer_query(question, top_k=top_k)
        retrieved_ids = [s.chunk_id for s in result.sources]

        if "relevant_chunk_ids" in item:
            retrieval_cases.append(
                RetrievalEvalCase(
                    query=question,
                    relevant_chunk_ids=set(item["relevant_chunk_ids"]),
                    retrieved_chunk_ids=retrieved_ids,
                )
            )

        query_vector = pipeline.embedding_service.embed_query(question)
        supporting_chunks = pipeline.vector_store.search(query_vector, top_k=top_k)
        context_text = "\n\n".join(chunk_meta.text for chunk_meta, _ in supporting_chunks)
        faithfulness_cases.append(
            FaithfulnessCase(question=question, answer=result.answer, context=context_text)
        )

    retrieval_summary = (
        evaluate_retrieval(retrieval_cases, k=top_k)
        if retrieval_cases
        else {"precision_at_k": None, "recall_at_k": None, "mrr": None, "num_cases": 0}
    )
    faithfulness_summary = evaluate_faithfulness(faithfulness_cases)

    return {
        "latency": latency_results,
        "retrieval": retrieval_summary,
        "faithfulness": faithfulness_summary,
    }


def write_reports(results: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Latency CSV + chart ---
    latency_df = pd.DataFrame(results["latency"]["samples"])
    latency_csv_path = output_dir / "latency_report.csv"
    latency_df.to_csv(latency_csv_path, index=False)

    if not latency_df.empty:
        plt.figure(figsize=(10, 6))
        sns.set_theme(style="whitegrid")
        melted = latency_df.melt(
            id_vars=["query"],
            value_vars=["retrieval_time_ms", "llm_time_ms", "total_time_ms"],
            var_name="stage",
            value_name="milliseconds",
        )
        sns.barplot(data=melted, x="query", y="milliseconds", hue="stage")
        plt.xticks(rotation=30, ha="right")
        plt.title("Query Latency by Stage")
        plt.tight_layout()
        plt.savefig(output_dir / "latency_chart.png", dpi=150)
        plt.close()

    # --- Faithfulness CSV + chart ---
    faithfulness_per_case = results["faithfulness"].get("per_case", [])
    faithfulness_df = pd.DataFrame(faithfulness_per_case)
    faithfulness_csv_path = output_dir / "faithfulness_report.csv"
    faithfulness_df.to_csv(faithfulness_csv_path, index=False)

    if not faithfulness_df.empty:
        plt.figure(figsize=(10, 6))
        melted = faithfulness_df.melt(
            id_vars=["question"],
            value_vars=["faithfulness", "groundedness"],
            var_name="metric",
            value_name="score",
        )
        sns.barplot(data=melted, x="question", y="score", hue="metric")
        plt.xticks(rotation=30, ha="right")
        plt.title("Faithfulness & Groundedness by Query")
        plt.tight_layout()
        plt.savefig(output_dir / "faithfulness_chart.png", dpi=150)
        plt.close()

    # --- Retrieval summary CSV ---
    retrieval_summary_df = pd.DataFrame([results["retrieval"]])
    retrieval_summary_df.to_csv(output_dir / "retrieval_summary.csv", index=False)

    # --- Combined summary JSON ---
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "retrieval": results["retrieval"],
                "faithfulness": {
                    k: v for k, v in results["faithfulness"].items() if k != "per_case"
                },
                "latency": {
                    k: v
                    for k, v in results["latency"].items()
                    if k != "samples"
                },
            },
            f,
            indent=2,
        )

    logger.info(f"Evaluation reports written to {output_dir}")


def print_summary_table(results: dict) -> None:
    table = Table(title="Evaluation Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")

    latency = results["latency"]["total_time_ms"]
    table.add_row("Latency p50 (ms)", f"{latency['p50']:.2f}")
    table.add_row("Latency p95 (ms)", f"{latency['p95']:.2f}")
    table.add_row("Latency p99 (ms)", f"{latency['p99']:.2f}")

    retrieval = results["retrieval"]
    if retrieval.get("num_cases"):
        table.add_row("Precision@K", f"{retrieval['precision_at_k']:.3f}")
        table.add_row("Recall@K", f"{retrieval['recall_at_k']:.3f}")
        table.add_row("MRR", f"{retrieval['mrr']:.3f}")
    else:
        table.add_row("Retrieval metrics", "skipped (no labeled chunk IDs in eval set)")

    faithfulness = results["faithfulness"]
    table.add_row("Avg. Faithfulness", f"{faithfulness['average_faithfulness']:.3f}")
    table.add_row("Avg. Groundedness", f"{faithfulness['average_groundedness']:.3f}")

    console.print(table)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Enterprise Knowledge AI evaluation suite.")
    parser.add_argument("--eval-set", type=Path, default=DEFAULT_EVAL_SET_PATH, help="Path to eval dataset JSON.")
    parser.add_argument("--top-k", type=int, default=5, help="Top-K chunks to retrieve per query.")
    args = parser.parse_args()

    settings = get_settings()
    pipeline = RAGPipeline()
    dataset = load_eval_dataset(args.eval_set)

    if pipeline.vector_store.total_chunks == 0:
        console.print(
            "[bold yellow]Warning:[/bold yellow] No documents are indexed. "
            "Upload documents via the API before running evaluation for meaningful results."
        )

    results = run_evaluation(pipeline, dataset, top_k=args.top_k)
    write_reports(results, settings.eval_report_dir)
    print_summary_table(results)


if __name__ == "__main__":
    main()
