"""Render Markdown tables from ``benchmark_beir_matrix.py`` checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ORDER = (
    "nfcorpus",
    "scifact",
    "arguana",
    "fiqa",
    "scidocs",
    "trec-covid",
    "webis-touche2020",
    "quora",
    "cqadupstack",
    "nq",
    "msmarco",
)
VARIANTS = ("bm25s-0.3.9", "bm25-f-sol", "bm25-fq", "bm25-fq-sol")


def load_results(directory: Path) -> list[dict]:
    results = {}
    for path in directory.glob("*.json"):
        result = json.loads(path.read_text())
        results[result["dataset"]] = result
    missing = set(ORDER) - results.keys()
    if missing:
        raise RuntimeError(f"missing results: {', '.join(sorted(missing))}")
    return [results[dataset] for dataset in ORDER]


def print_performance(results: list[dict]) -> None:
    print(
        "| Dataset | Docs | Queries | 0.3.9 QPS | F-Sol QPS | "
        "FQ QPS | FQ-Sol QPS | vs FQ | vs 0.3.9 |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for result in results:
        qps = result["queries_per_second"]
        speedup = result["speedup_of_adaptive"]
        print(
            f"| {result['dataset']} | {result['stats']['num_docs']:,} | "
            f"{result['stats']['num_queries']:,} | {qps['bm25s-0.3.9']:.1f} | "
            f"{qps['bm25-f-sol']:.1f} | {qps['bm25-fq']:.1f} | "
            f"**{qps['bm25-fq-sol']:.1f}** | **{speedup['bm25-fq']:.2f}x** | "
            f"**{speedup['bm25s-0.3.9']:.2f}x** |"
        )

    total_queries = sum(result["stats"]["num_queries"] for result in results)
    total_seconds = {
        variant: sum(result["median_seconds"][variant] for result in results)
        for variant in VARIANTS
    }
    aggregate_qps = {
        variant: total_queries / total_seconds[variant] for variant in VARIANTS
    }
    print(
        f"| **Aggregate** | - | **{total_queries:,}** | "
        f"{aggregate_qps['bm25s-0.3.9']:.1f} | "
        f"{aggregate_qps['bm25-f-sol']:.1f} | "
        f"{aggregate_qps['bm25-fq']:.1f} | "
        f"**{aggregate_qps['bm25-fq-sol']:.1f}** | "
        f"**{total_seconds['bm25-fq'] / total_seconds['bm25-fq-sol']:.2f}x** | "
        f"**{total_seconds['bm25s-0.3.9'] / total_seconds['bm25-fq-sol']:.2f}x** |"
    )


def print_quality(results: list[dict]) -> None:
    print()
    print(
        "| Dataset | Exact NDCG@10 | FQ-Sol NDCG@10 | Delta | "
        "Exact Recall@1000 | FQ-Sol Recall@1000 | Delta |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for result in results:
        exact = result["metrics"]["bm25s-0.3.9"]
        adaptive = result["metrics"]["bm25-fq-sol"]
        print(
            f"| {result['dataset']} | {exact['ndcg_at_10']:.7f} | "
            f"{adaptive['ndcg_at_10']:.7f} | "
            f"{adaptive['ndcg_relative_delta_percent']:+.3f}% | "
            f"{exact['recall_at_k']:.7f} | {adaptive['recall_at_k']:.7f} | "
            f"{adaptive['recall_relative_delta_percent']:+.3f}% |"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    results = load_results(parser.parse_args().result_dir)
    print_performance(results)
    print_quality(results)


if __name__ == "__main__":
    main()
