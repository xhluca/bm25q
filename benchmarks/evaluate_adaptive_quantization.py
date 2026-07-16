"""Validate quantized retrieval against exact retrieval on local BEIR data.

Example
-------
python benchmarks/evaluate_adaptive_quantization.py \
    --data-root ../bm25-benchmarks/datasets \
    --datasets scifact nfcorpus arguana fiqa
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import Stemmer
from numba import set_num_threads

import bm25s_fast_preview as bm25s
from bm25s_fast_preview.numba.retrieve_utils import (
    _ADAPTIVE_MAX_SHIFT,
    _adaptive_query_shifts,
)


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open() as handle:
        next(handle)
        for line in handle:
            query_id, document_id, relevance = line.rstrip("\n").split("\t")
            qrels.setdefault(query_id, {})[document_id] = int(relevance)
    return qrels


def load_dataset(path: Path, split: str):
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
    document_ids: list[str],
    qrels: dict[str, dict[str, int]],
) -> tuple[float, float]:
    ndcg = 0.0
    recall = 0.0
    for row, query_id in enumerate(query_ids):
        relevant = {
            document_id: relevance
            for document_id, relevance in qrels[query_id].items()
            if relevance > 0
        }
        ranked = [
            document_ids[index]
            for index in retrieved[row]
            if document_ids[index] != query_id
        ]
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
        recall += len(set(ranked) & relevant.keys()) / len(relevant) if relevant else 0.0
    return ndcg / len(query_ids), recall / len(query_ids)


def relative_delta(candidate: float, reference: float) -> float:
    return 100.0 * (candidate - reference) / reference if reference else 0.0


def run_dataset(path: Path, threads: int, top_k: int, max_delta: float):
    split = "dev" if path.name == "msmarco" else "test"
    document_ids, documents, query_ids, queries, qrels = load_dataset(path, split)
    print(
        f"\n{path.name}: {len(document_ids):,} documents, "
        f"{len(query_ids):,} evaluated queries",
        flush=True,
    )

    tokenizer = bm25s.tokenization.Tokenizer(
        stopwords="en", stemmer=Stemmer.Stemmer("english")
    )
    corpus_tokens = tokenizer.tokenize(
        documents, update_vocab=True, return_as="tuple", show_progress=False
    )
    query_tokens = tokenizer.tokenize(
        queries, update_vocab=False, return_as="ids", show_progress=False
    )
    del documents

    model = bm25s.BM25(backend="numba")
    model.index(corpus_tokens, show_progress=False)
    k = min(top_k, len(document_ids))
    set_num_threads(threads)

    # Warm every query/mode, not just a short prefix: adaptive retrieval can
    # compile distinct all-fast, all-fallback, and mixed dispatches. This also
    # builds both lazy quantized posting arrays before any reported timing.
    for mode in (False, True, "adaptive"):
        model.retrieve(
            query_tokens, k=k, quantize=mode, show_progress=False
        )

    outputs = {}
    for name, mode in (
        ("exact", False),
        ("quantized-u16", True),
        ("adaptive", "adaptive"),
    ):
        start = time.perf_counter()
        indices, _ = model.retrieve(
            query_tokens, k=k, quantize=mode, show_progress=False
        )
        elapsed = time.perf_counter() - start
        ndcg, recall = evaluate(indices, query_ids, document_ids, qrels)
        outputs[name] = (ndcg, recall)
        print(
            f"  {name:13s} {elapsed:8.3f}s  "
            f"NDCG@10={ndcg:.7f}  Recall@{k}={recall:.7f}",
            flush=True,
        )

    if "data_q_adaptive" in model.scores:
        pointers = np.cumsum(
            [0] + [len(query) for query in query_tokens], dtype=np.int32
        )
        flat = np.concatenate(query_tokens).astype(np.int32)
        shifts = _adaptive_query_shifts(
            flat, pointers, model.scores["q_column_max_adaptive"]
        )
        fast = shifts <= _ADAPTIVE_MAX_SHIFT
        print(
            f"  one-byte queries: {np.mean(fast):.1%} "
            f"(unscaled={np.mean(shifts == 0):.1%}, "
            f"scaled={np.mean(fast & (shifts > 0)):.1%})"
        )
    else:
        print("  one-byte queries: 0.0% (small-index uint16 fallback)")

    exact_ndcg, exact_recall = outputs["exact"]
    adaptive_ndcg, adaptive_recall = outputs["adaptive"]
    deltas = (
        relative_delta(adaptive_ndcg, exact_ndcg),
        relative_delta(adaptive_recall, exact_recall),
    )
    print(
        f"  adaptive deltas: NDCG@10={deltas[0]:+.3f}%  "
        f"Recall@{k}={deltas[1]:+.3f}%",
        flush=True,
    )
    if max(abs(delta) for delta in deltas) > max_delta:
        raise RuntimeError(
            f"{path.name} exceeded the {max_delta:.3f}% relative quality bound"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--max-relative-delta", type=float, default=0.5)
    args = parser.parse_args()

    for dataset in args.datasets:
        run_dataset(
            args.data_root / dataset,
            threads=args.threads,
            top_k=args.top_k,
            max_delta=args.max_relative_delta,
        )


if __name__ == "__main__":
    main()
