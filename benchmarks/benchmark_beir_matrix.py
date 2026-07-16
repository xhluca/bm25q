"""Benchmark all bm25s preview retrieval modes on one BEIR collection.

The runner deliberately prepares one preview index and gives its score arrays
to every retrieval kernel. Preview indexes are bit-identical to bm25s 0.3.9,
so this avoids repeatedly tokenizing/indexing the same corpus and isolates the
query-time change under test.

The timed calls pass the corpus-ID array and therefore include conversion of
top-k integer positions to document IDs, matching the bm25-benchmarks harness.

Each invocation handles one dataset and writes a checkpoint JSON file. Running
datasets in separate processes releases the large corpus/index allocations
between collections and makes a full sweep safely resumable.

Example
-------
python benchmarks/benchmark_beir_matrix.py \
    --data-root ../bm25-benchmarks/datasets \
    --dataset nq --output-dir /tmp/beir-matrix
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import Stemmer
import numba
from numba import get_num_threads, set_num_threads

import bm25s as bm25s_release
import bm25s_fast_preview as bm25s_preview
from bm25s.numba.retrieve_utils import (
    _retrieve_numba_functional as retrieve_release,
)
from bm25s_fast_preview.numba.retrieve_utils import (
    _ADAPTIVE_MAX_SHIFT,
    _ADAPTIVE_MIN_ONE_BYTE_FRACTION,
    _adaptive_query_shifts,
    _retrieve_numba_functional as retrieve_preview,
)


VARIANTS = (
    "bm25s-0.3.9",
    "bm25-f-sol",
    "bm25-fq",
    "bm25-fq-sol",
)


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open() as handle:
        next(handle)
        for line in handle:
            query_id, document_id, relevance = line.rstrip("\n").split("\t")
            qrels.setdefault(query_id, {})[document_id] = int(relevance)
    return qrels


def load_dataset(path: Path):
    split = "dev" if path.name == "msmarco" else "test"
    qrels = load_qrels(path / "qrels" / f"{split}.tsv")

    document_ids: list[str] = []
    documents: list[str] = []
    with (path / "corpus.jsonl").open() as handle:
        for line in handle:
            record = json.loads(line)
            document_ids.append(record["_id"])
            documents.append(
                f"{record.get('title') or ''} {record.get('text') or ''}".strip()
            )

    query_ids: list[str] = []
    queries: list[str] = []
    with (path / "queries.jsonl").open() as handle:
        for line in handle:
            record = json.loads(line)
            if record["_id"] in qrels:
                query_ids.append(record["_id"])
                queries.append(record["text"])

    missing = qrels.keys() - set(query_ids)
    if missing:
        raise RuntimeError(f"{len(missing)} qrel queries are absent from queries.jsonl")
    return document_ids, documents, query_ids, queries, qrels


def evaluate(
    retrieved: np.ndarray,
    query_ids: list[str],
    qrels: dict[str, dict[str, int]],
    k: int,
) -> tuple[float, float]:
    ndcg = 0.0
    recall = 0.0
    for row, query_id in enumerate(query_ids):
        relevant = {
            document_id: relevance
            for document_id, relevance in qrels[query_id].items()
            if relevance > 0
        }
        ranked = [document_id for document_id in retrieved[row] if document_id != query_id]
        dcg = sum(
            (2 ** relevant.get(document_id, 0) - 1) / math.log2(rank + 2)
            for rank, document_id in enumerate(ranked[:10])
        )
        ideal = sorted(relevant.values(), reverse=True)[:10]
        idcg = sum(
            (2**relevance - 1) / math.log2(rank + 2)
            for rank, relevance in enumerate(ideal)
        )
        ndcg += dcg / idcg if idcg else 0.0
        recall += len(set(ranked[:k]) & relevant.keys()) / len(relevant)
    return ndcg / len(query_ids), recall / len(query_ids)


def relative_delta(candidate: float, reference: float) -> float:
    return 100.0 * (candidate - reference) / reference if reference else 0.0


def atomic_write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
    temporary.replace(path)


def run(args: argparse.Namespace) -> None:
    output_path = args.output_dir / f"{args.dataset}.json"
    if output_path.exists() and not args.force:
        print(f"Skipping {args.dataset}: {output_path} already exists", flush=True)
        return
    if bm25s_release.__version__ != "0.3.9":
        raise RuntimeError(
            f"Expected released bm25s 0.3.9, found {bm25s_release.__version__}"
        )

    started = time.time()
    dataset_path = args.data_root / args.dataset
    print(f"[{args.dataset}] loading dataset", flush=True)
    document_ids, documents, query_ids, queries, qrels = load_dataset(dataset_path)
    num_docs = len(document_ids)
    print(
        f"[{args.dataset}] {num_docs:,} documents, "
        f"{len(query_ids):,} qrels-split queries",
        flush=True,
    )

    tokenizer = bm25s_preview.tokenization.Tokenizer(
        stopwords="en", stemmer=Stemmer.Stemmer("english")
    )
    print(f"[{args.dataset}] tokenizing with {args.prepare_jobs} workers", flush=True)
    corpus_tokens = tokenizer.tokenize(
        documents,
        update_vocab=True,
        return_as="tuple",
        show_progress=False,
        n_jobs=args.prepare_jobs,
    )
    query_tokens = tokenizer.tokenize(
        queries,
        update_vocab=False,
        return_as="ids",
        show_progress=False,
    )
    del documents, queries

    original_threads = get_num_threads()
    set_num_threads(args.prepare_jobs)
    print(f"[{args.dataset}] building shared preview index", flush=True)
    model = bm25s_preview.BM25(backend="numba", k1=1.5, b=0.75)
    model.index(corpus_tokens, show_progress=False)
    del corpus_tokens
    set_num_threads(args.threads)
    k = min(args.k, num_docs)
    corpus_ids = np.asarray(document_ids)
    del document_ids

    common = dict(
        query_tokens_ids=query_tokens,
        scores=model.scores,
        corpus=corpus_ids,
        k=k,
        show_progress=False,
        n_threads=args.threads,
    )

    def run_release():
        return retrieve_release(**common)

    def run_preview(mode):
        return retrieve_preview(**common, quantize=mode)

    functions = {
        "bm25s-0.3.9": run_release,
        "bm25-f-sol": lambda: run_preview(False),
        "bm25-fq": lambda: run_preview(True),
        "bm25-fq-sol": lambda: run_preview("adaptive"),
    }

    # Full untimed calls initialize lazy quantized postings, compile every hot
    # specialization, and put all variants on equal warm-cache footing.
    print(f"[{args.dataset}] warming four full-query variants", flush=True)
    warmup_seconds = {}
    for name in VARIANTS:
        before = time.perf_counter()
        functions[name]()
        warmup_seconds[name] = time.perf_counter() - before
        print(
            f"[{args.dataset}] warm {name}={warmup_seconds[name]:.6f}s",
            flush=True,
        )
    expected_quantized_arrays = {"data_q", "q_step"}
    if num_docs >= 1_000_000:
        expected_quantized_arrays.update(
            {"data_q_adaptive", "q_step_adaptive", "q_column_max_adaptive"}
        )
    missing_arrays = expected_quantized_arrays - model.scores.keys()
    if missing_arrays:
        raise RuntimeError(
            "quantization warmup did not build: " + ", ".join(sorted(missing_arrays))
        )

    adaptive_dispatch = {
        "eligible_one_byte_queries": 0,
        "eligible_one_byte_fraction": 0.0,
        "one_byte_queries": 0,
        "fallback_queries": len(query_tokens),
        "one_byte_fraction": 0.0,
    }
    if "q_column_max_adaptive" in model.scores:
        query_pointers = np.cumsum(
            [0] + [len(query) for query in query_tokens], dtype=np.int32
        )
        query_tokens_flat = np.concatenate(query_tokens).astype(np.int32)
        query_shifts = _adaptive_query_shifts(
            query_tokens_flat,
            query_pointers,
            model.scores["q_column_max_adaptive"],
        )
        eligible = int(np.count_nonzero(query_shifts <= _ADAPTIVE_MAX_SHIFT))
        eligible_fraction = eligible / len(query_tokens)
        one_byte_queries = (
            eligible
            if eligible_fraction >= _ADAPTIVE_MIN_ONE_BYTE_FRACTION
            else 0
        )
        adaptive_dispatch = {
            "eligible_one_byte_queries": eligible,
            "eligible_one_byte_fraction": eligible_fraction,
            "one_byte_queries": one_byte_queries,
            "fallback_queries": len(query_tokens) - one_byte_queries,
            "one_byte_fraction": one_byte_queries / len(query_tokens),
        }

    timings = {name: [] for name in VARIANTS}
    outputs: dict[str, np.ndarray] = {}
    gc.collect()
    gc.disable()
    try:
        for repetition in range(args.repetitions):
            offset = repetition % len(VARIANTS)
            order = VARIANTS[offset:] + VARIANTS[:offset]
            for name in order:
                before = time.perf_counter()
                documents_out, _ = functions[name]()
                elapsed = time.perf_counter() - before
                timings[name].append(elapsed)
                outputs[name] = documents_out
                print(
                    f"[{args.dataset}] rep {repetition + 1}/{args.repetitions} "
                    f"{name}={elapsed:.6f}s",
                    flush=True,
                )
    finally:
        gc.enable()
        set_num_threads(original_threads)

    metrics = {}
    reference_ndcg = reference_recall = None
    for name in VARIANTS:
        ndcg, recall = evaluate(outputs[name], query_ids, qrels, k)
        if name == "bm25s-0.3.9":
            reference_ndcg, reference_recall = ndcg, recall
        metrics[name] = {
            "ndcg_at_10": ndcg,
            "recall_at_k": recall,
        }
    assert reference_ndcg is not None and reference_recall is not None
    for name in VARIANTS:
        metrics[name]["ndcg_relative_delta_percent"] = relative_delta(
            metrics[name]["ndcg_at_10"], reference_ndcg
        )
        metrics[name]["recall_relative_delta_percent"] = relative_delta(
            metrics[name]["recall_at_k"], reference_recall
        )

    adaptive_delta = max(
        abs(metrics["bm25-fq-sol"]["ndcg_relative_delta_percent"]),
        abs(metrics["bm25-fq-sol"]["recall_relative_delta_percent"]),
    )
    medians = {name: statistics.median(timings[name]) for name in VARIANTS}
    result = {
        "dataset": args.dataset,
        "versions": {
            "bm25s": bm25s_release.__version__,
            "bm25s_fast_preview": bm25s_preview.__version__,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "numba": numba.__version__,
            "machine": platform.machine(),
            "processor": platform.processor(),
            "hostname": platform.node(),
            "cpu_count": os.cpu_count(),
        },
        "protocol": {
            "threads": args.threads,
            "prepare_jobs": args.prepare_jobs,
            "k": k,
            "repetitions": args.repetitions,
            "statistic": (
                "single warmed measurement"
                if args.repetitions == 1
                else "median"
            ),
            "rotating_variant_order": args.repetitions > 1,
            "full_query_warmup": True,
            "quantization_built_before_timing": True,
        },
        "stats": {
            "num_docs": num_docs,
            "num_queries": len(query_ids),
            "num_postings": len(model.scores["data"]),
        },
        "adaptive_dispatch": adaptive_dispatch,
        "timing_seconds": timings,
        "warmup_seconds": warmup_seconds,
        "median_seconds": medians,
        "queries_per_second": {
            name: len(query_ids) / medians[name] for name in VARIANTS
        },
        "speedup_of_adaptive": {
            name: medians[name] / medians["bm25-fq-sol"]
            for name in VARIANTS[:-1]
        },
        "metrics": metrics,
        "adaptive_max_abs_relative_metric_delta_percent": adaptive_delta,
        "wall_seconds_including_preparation": time.time() - started,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_path, result)
    print(
        f"[{args.dataset}] wrote {output_path}; adaptive max metric delta "
        f"{adaptive_delta:.4f}%",
        flush=True,
    )
    if adaptive_delta > args.max_relative_delta:
        raise RuntimeError(
            f"{args.dataset} exceeded the {args.max_relative_delta:.3f}% "
            "relative relevance bound"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--prepare-jobs", type=int, default=8)
    parser.add_argument("--k", type=int, default=1000)
    parser.add_argument("--repetitions", type=int, default=4)
    parser.add_argument("--max-relative-delta", type=float, default=0.5)
    parser.add_argument("--force", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
