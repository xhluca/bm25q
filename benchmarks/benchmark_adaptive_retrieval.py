"""Benchmark adaptive quantized retrieval from a cached real index.

The cache is a pickle whose first two entries are a ``scores`` dictionary and
the token-ID queries. This is the format used by the handoff benchmarks.
"""

from __future__ import annotations

import argparse
import pickle
import statistics
import time
from pathlib import Path

import numpy as np
from numba import set_num_threads

from bm25s.numba.retrieve_utils import (
    _retrieve_internal_jitted_parallel as _release_retrieve,
)
from bm25s_fast_preview.numba.retrieve_utils import _retrieve_numba_functional


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--queries", type=int)
    parser.add_argument("--k", type=int, default=1000)
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()

    with args.cache.open("rb") as handle:
        scores, queries, *_ = pickle.load(handle)
    if args.queries is not None:
        queries = queries[: args.queries]
    set_num_threads(1)
    query_pointers = np.cumsum(
        [0] + [len(query) for query in queries], dtype=np.int32
    )
    query_tokens = np.concatenate(queries).astype(np.int32)

    def retrieve(mode):
        return _retrieve_numba_functional(
            queries,
            scores,
            k=args.k,
            show_progress=False,
            n_threads=1,
            quantize=mode,
        )

    def retrieve_release():
        return _release_retrieve(
            query_tokens,
            query_pointers,
            args.k,
            True,
            np.dtype("float32"),
            np.dtype("int32"),
            scores["data"],
            scores["indptr"],
            scores["indices"],
            scores["num_docs"],
            None,
            None,
        )

    # Compile and initialize both lazy quantized representations before timing.
    retrieve_release()
    reference_docs, _ = retrieve(True)
    adaptive_docs, _ = retrieve("adaptive")
    overlap = np.mean(
        [
            len(set(reference_docs[row]) & set(adaptive_docs[row])) / args.k
            for row in range(len(queries))
        ]
    )
    print(f"document overlap@{args.k}: {overlap:.6f}")

    timings = {"release-0.3.9": [], "quantized-u16": [], "adaptive-u8": []}
    variants = (
        ("release-0.3.9", retrieve_release),
        ("quantized-u16", lambda: retrieve(True)),
        ("adaptive-u8", lambda: retrieve("adaptive")),
    )
    for repetition in range(args.repetitions):
        offset = repetition % len(variants)
        for name, function in variants[offset:] + variants[:offset]:
            start = time.perf_counter()
            function()
            timings[name].append(time.perf_counter() - start)

    for name in ("release-0.3.9", "quantized-u16", "adaptive-u8"):
        samples = timings[name]
        print(
            f"{name:14s} median={statistics.median(samples):.6f}s "
            f"min={min(samples):.6f}s samples={samples}"
        )
    speedup = statistics.median(timings["quantized-u16"]) / statistics.median(
        timings["adaptive-u8"]
    )
    print(f"adaptive speedup: {speedup:.3f}x")
    release_speedup = statistics.median(
        timings["release-0.3.9"]
    ) / statistics.median(timings["adaptive-u8"])
    print(f"speedup over release 0.3.9: {release_speedup:.3f}x")


if __name__ == "__main__":
    main()
