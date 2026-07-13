import os
import numba
from numba import njit, prange
import numpy as np
from typing import List, Tuple, Any
import logging

from .. import utils
from ..scoring import _compute_relevance_from_scores_jit_ready
from .selection import _numba_sorted_top_k, heap_push, sift_up

_compute_relevance_from_scores_jit_ready = njit(cache=True)(_compute_relevance_from_scores_jit_ready)

# Documents are grouped in chunks of this size during top-k selection; the
# maximum score of each chunk is computed first, so that entire chunks that
# cannot contain a top-k document are skipped in the detailed pass.
_SELECTION_CHUNK_SIZE = 512

# Adaptive retrieval uses a 7-bit impact scale and a one-byte accumulator on
# indexes large enough for dense score-array bandwidth to dominate. Smaller
# indexes retain the original 8-bit/uint16 path, where an extra dispatch would
# not pay for itself. Queries that need any downscale retain the original
# 8-bit impacts and uint16 accumulator instead of spending relevance precision.
_ADAPTIVE_QUANTIZATION_LEVELS = 127
_ADAPTIVE_SELECTION_CHUNK_SIZE = 256
_ADAPTIVE_MAX_SHIFT = 0
_ADAPTIVE_MIN_NUM_DOCS = 1_000_000
# Mixed dispatch launches two kernels and merges two top-k matrices. Below
# this yield, the small one-byte subset cannot amortize that fixed work; using
# FQ for the whole batch is faster and preserves its higher impact precision.
_ADAPTIVE_MIN_ONE_BYTE_FRACTION = 0.20
# The dynamic uint16 histogram wins once its JIT specialization and allocation
# are amortized across a real batch; tiny batches retain the original FQ heap.
_FQ_HISTOGRAM_MIN_QUERIES = 256
try:
    _NUMBA_MAJOR_MINOR = tuple(
        int(part) for part in numba.__version__.split(".")[:2]
    )
except (TypeError, ValueError):
    _NUMBA_MAJOR_MINOR = (0, 0)
_ADAPTIVE_UINT8_SUPPORTED = _NUMBA_MAJOR_MINOR >= (0, 62)
_ADAPTIVE_VERSION_WARNING_EMITTED = False

# Type signatures for which the exhaustive selection kernel has already been
# compiled (see _retrieve_numba_functional)
_EXHAUSTIVE_KERNEL_WARMED = set()


@njit(parallel=True, cache=True)
def _retrieve_internal_jitted_parallel(
    query_tokens_ids_flat: np.ndarray,
    query_pointers: np.ndarray,
    k: int,
    sorted: bool,
    dtype: np.dtype,
    int_dtype: np.dtype,
    data: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    num_docs: int,
    exact_ties: bool = False,
    weight_mask: np.ndarray = None,
):
    N = len(query_pointers) - 1
    chunk = _SELECTION_CHUNK_SIZE
    n_chunks = (num_docs + chunk - 1) // chunk

    topk_scores = np.zeros((N, k), dtype=dtype)
    topk_indices = np.zeros((N, k), dtype=int_dtype)
    n_exhaustive = 0

    for i in prange(N):
        scores = np.zeros(num_docs, dtype=dtype)
        for q_ptr in range(query_pointers[i], query_pointers[i + 1]):
            t = query_tokens_ids_flat[q_ptr]
            for j in range(indptr[t], indptr[t + 1]):
                scores[indices[j]] += data[j]

        values = topk_scores[i]
        inds = topk_indices[i]
        length = 0
        tau = np.float32(-1.0)  # the heap root once the heap is full

        if n_chunks > k:
            # Pass 1: maximum score of every chunk of documents, with a
            # branchless unrolled reduction (four independent max chains)
            chunk_maxes = np.empty(n_chunks, dtype=dtype)
            for c in range(n_chunks):
                start = c * chunk
                end = min(start + chunk, num_docs)
                m0 = np.float32(0.0)
                m1 = np.float32(0.0)
                m2 = np.float32(0.0)
                m3 = np.float32(0.0)
                x = start
                if weight_mask is None:
                    while x + 4 <= end:
                        m0 = max(m0, scores[x])
                        m1 = max(m1, scores[x + 1])
                        m2 = max(m2, scores[x + 2])
                        m3 = max(m3, scores[x + 3])
                        x += 4
                    while x < end:
                        m0 = max(m0, scores[x])
                        x += 1
                else:
                    while x < end:
                        m0 = max(m0, scores[x] * weight_mask[x])
                        x += 1
                chunk_maxes[c] = max(max(m0, m1), max(m2, m3))

            # Pass 2: every chunk max is the (masked) score of one real
            # document, and the chunk maxes cover pairwise distinct documents,
            # so the kth largest chunk max is a valid lower bound on the kth
            # best score. Priming the selection threshold with it lets the
            # detailed pass skip most chunks outright, instead of warming the
            # threshold up from zero while scanning every document.
            bound_values = np.empty(k, dtype=dtype)
            bound_inds = np.empty(k, dtype=int_dtype)
            bound_length = 0
            for c in range(n_chunks):
                v = chunk_maxes[c]
                if bound_length < k:
                    heap_push(bound_values, bound_inds, v, c, bound_length)
                    bound_length += 1
                elif v > bound_values[0]:
                    bound_values[0] = v
                    sift_up(bound_values, bound_inds, 0, bound_length)
            fill_bound = bound_values[0]

            # Pass 3: top-k selection with a min-heap over the chunks that can
            # still contain a top-k document. At least k documents score at
            # least fill_bound (see above), so the heap is guaranteed to fill.
            # Documents whose score ties the selection threshold are tracked:
            # which of the tied documents survive (and how equal scores are
            # ordered) depends on the order in which documents enter the heap,
            # so those queries are redone below with the exhaustive scan to
            # return exactly what it would have returned.
            tie_possible = False
            for c in range(n_chunks):
                if length >= k:
                    if chunk_maxes[c] <= tau:
                        if chunk_maxes[c] == tau:
                            tie_possible = True
                        continue
                elif chunk_maxes[c] < fill_bound:
                    continue
                start = c * chunk
                end = min(start + chunk, num_docs)
                for d in range(start, end):
                    v = scores[d]
                    if weight_mask is not None:
                        v = v * weight_mask[d]
                    if length < k:
                        if v >= fill_bound:
                            heap_push(values, inds, v, d, length)
                            length += 1
                            if length == k:
                                tau = values[0]
                    elif v > tau:
                        evicted = values[0]
                        values[0] = v
                        inds[0] = d
                        sift_up(values, inds, 0, length)
                        tau = values[0]
                        if evicted == tau:
                            # a document tied with the evicted one remains:
                            # which of the two was dropped depends on the
                            # heap layout, so fall back to the exact scan
                            tie_possible = True
                    elif v == tau:
                        tie_possible = True

            # equal scores anywhere inside the top-k also make the final
            # ordering depend on the traversal, so check for duplicates
            if exact_ties and not tie_possible:
                check_order = np.argsort(values)
                for x in range(k - 1):
                    if values[check_order[x]] == values[check_order[x + 1]]:
                        tie_possible = True
                        break
            exhaustive = exact_ties and tie_possible
        else:
            # k is at least the number of chunks, so the chunk-max bound is
            # vacuous and the exhaustive scan is used directly
            exhaustive = True

        if exhaustive:
            # Plain single pass over all scores, identical (heap operation by
            # heap operation) to the original kernel, so the selected
            # documents and their tie ordering match it exactly.
            n_exhaustive += 1
            length = 0
            tau = np.float32(-1.0)
            for d in range(num_docs):
                v = scores[d]
                if weight_mask is not None:
                    v = v * weight_mask[d]
                if length < k:
                    heap_push(values, inds, v, d, length)
                    length += 1
                    if length == k:
                        tau = values[0]
                elif v > tau:
                    values[0] = v
                    inds[0] = d
                    sift_up(values, inds, 0, length)
                    tau = values[0]

        if sorted:
            sorted_inds = np.flip(np.argsort(values))
            topk_scores[i] = values[sorted_inds]
            topk_indices[i] = inds[sorted_inds]

    return topk_scores, topk_indices, n_exhaustive


@njit(parallel=True, cache=True)
def _retrieve_internal_jitted_parallel_nonoccurrence(
    query_tokens_ids_flat: np.ndarray,
    query_pointers: np.ndarray,
    k: int,
    sorted: bool,
    dtype: np.dtype,
    int_dtype: np.dtype,
    data: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    num_docs: int,
    nonoccurrence_array: np.ndarray = None,
    weight_mask: np.ndarray = None,
):
    # The nonoccurrence score (used by BM25L and BM25+) shifts the score of
    # every document in the corpus, so the dense scores are computed and
    # scanned in full rather than tracking the documents touched by the query.
    N = len(query_pointers) - 1

    topk_scores = np.zeros((N, k), dtype=dtype)
    topk_indices = np.zeros((N, k), dtype=int_dtype)

    for i in prange(N):
        query_tokens_single = query_tokens_ids_flat[query_pointers[i] : query_pointers[i + 1]]

        scores_single = _compute_relevance_from_scores_jit_ready(
            query_tokens_ids=query_tokens_single,
            data=data,
            indptr=indptr,
            indices=indices,
            num_docs=num_docs,
            dtype=dtype,
        )

        # if there's a non-occurrence array, we need to add the non-occurrence score
        # back to the scores
        if nonoccurrence_array is not None:
            nonoccurrence_scores = nonoccurrence_array[query_tokens_single].sum()
            scores_single += nonoccurrence_scores

        if weight_mask is not None:
            scores_single = scores_single * weight_mask

        topk_scores_sing, topk_indices_sing = _numba_sorted_top_k(
            scores_single, k=k, sorted=sorted
        )
        topk_scores[i] = topk_scores_sing
        topk_indices[i] = topk_indices_sing

    return topk_scores, topk_indices


@njit(parallel=True, cache=True)
def _build_quantized_data(data):
    """Quantize posting scores to uint8 with a single global linear step."""
    mx = np.float32(0.0)
    for j in range(len(data)):
        if data[j] > mx:
            mx = data[j]
    step = np.float64(mx) / 255.0 if mx > 0 else 1.0
    data_q = np.empty(len(data), dtype=np.uint8)
    for j in prange(len(data)):
        q = int(np.float64(data[j]) / step + 0.5)
        if q > 255:
            q = 255
        data_q[j] = q
    return data_q, np.float32(step)


@njit(parallel=True, cache=True)
def _retrieve_internal_jitted_parallel_quantized(
    query_tokens_ids_flat: np.ndarray,
    query_pointers: np.ndarray,
    k: int,
    sorted: bool,
    int_dtype: np.dtype,
    data_q: np.ndarray,
    step: np.float32,
    indptr: np.ndarray,
    indices: np.ndarray,
    num_docs: int,
):
    # Same structure as _retrieve_internal_jitted_parallel, but accumulating
    # uint8-quantized posting scores into a uint16 accumulator: the posting
    # stream shrinks from 8 to 5 bytes per posting and every pass over the
    # scores array moves half the bytes. Scores are approximate (each posting
    # is off by at most step/2), so this kernel is opt-in.
    N = len(query_pointers) - 1
    chunk = _SELECTION_CHUNK_SIZE
    n_chunks = (num_docs + chunk - 1) // chunk

    topk_scores = np.zeros((N, k), dtype=np.float32)
    topk_indices = np.zeros((N, k), dtype=int_dtype)

    for i in prange(N):
        scores = np.zeros(num_docs, dtype=np.uint16)
        for q_ptr in range(query_pointers[i], query_pointers[i + 1]):
            t = query_tokens_ids_flat[q_ptr]
            for j in range(indptr[t], indptr[t + 1]):
                scores[indices[j]] += data_q[j]

        values = np.zeros(k, dtype=np.int64)
        inds = topk_indices[i]
        length = 0
        tau = np.int64(-1)

        if n_chunks > k:
            chunk_maxes = np.empty(n_chunks, dtype=np.uint16)
            for c in range(n_chunks):
                start = c * chunk
                end = min(start + chunk, num_docs)
                m0 = np.uint16(0)
                m1 = np.uint16(0)
                m2 = np.uint16(0)
                m3 = np.uint16(0)
                x = start
                while x + 4 <= end:
                    if scores[x] > m0: m0 = scores[x]
                    if scores[x + 1] > m1: m1 = scores[x + 1]
                    if scores[x + 2] > m2: m2 = scores[x + 2]
                    if scores[x + 3] > m3: m3 = scores[x + 3]
                    x += 4
                while x < end:
                    if scores[x] > m0: m0 = scores[x]
                    x += 1
                if m1 > m0: m0 = m1
                if m2 > m0: m0 = m2
                if m3 > m0: m0 = m3
                chunk_maxes[c] = m0

            # the kth largest chunk max lower-bounds the kth best score (the
            # same argument as the exact kernel)
            bound_values = np.empty(k, dtype=np.int64)
            bound_inds = np.empty(k, dtype=int_dtype)
            bound_length = 0
            for c in range(n_chunks):
                v = np.int64(chunk_maxes[c])
                if bound_length < k:
                    heap_push(bound_values, bound_inds, v, c, bound_length)
                    bound_length += 1
                elif v > bound_values[0]:
                    bound_values[0] = v
                    sift_up(bound_values, bound_inds, 0, bound_length)
            fill_bound = bound_values[0]

            for c in range(n_chunks):
                if length >= k:
                    if np.int64(chunk_maxes[c]) <= tau:
                        continue
                elif np.int64(chunk_maxes[c]) < fill_bound:
                    continue
                start = c * chunk
                end = min(start + chunk, num_docs)
                for d in range(start, end):
                    v = np.int64(scores[d])
                    if length < k:
                        if v >= fill_bound:
                            heap_push(values, inds, v, d, length)
                            length += 1
                            if length == k:
                                tau = values[0]
                    elif v > tau:
                        values[0] = v
                        inds[0] = d
                        sift_up(values, inds, 0, length)
                        tau = values[0]
        else:
            for d in range(num_docs):
                v = np.int64(scores[d])
                if length < k:
                    heap_push(values, inds, v, d, length)
                    length += 1
                    if length == k:
                        tau = values[0]
                elif v > tau:
                    values[0] = v
                    inds[0] = d
                    sift_up(values, inds, 0, length)
                    tau = values[0]

        if sorted:
            sorted_inds = np.flip(np.argsort(values))
            for x in range(k):
                topk_scores[i, x] = np.float32(values[sorted_inds[x]]) * step
            reordered = inds[sorted_inds]
            for x in range(k):
                inds[x] = reordered[x]
        else:
            for x in range(k):
                topk_scores[i, x] = np.float32(values[x]) * step

    return topk_scores, topk_indices


@njit(parallel=True, cache=True)
def _retrieve_internal_jitted_parallel_quantized_histogram(
    query_tokens_ids_flat: np.ndarray,
    query_pointers: np.ndarray,
    k: int,
    sorted: bool,
    int_dtype: np.dtype,
    data_q: np.ndarray,
    step: np.float32,
    indptr: np.ndarray,
    indices: np.ndarray,
    num_docs: int,
):
    """Retrieve FQ scores using an exact, dynamically bounded histogram."""
    n_queries = len(query_pointers) - 1
    chunk = _SELECTION_CHUNK_SIZE
    n_chunks = (num_docs + chunk - 1) // chunk
    topk_scores = np.zeros((n_queries, k), dtype=np.float32)
    topk_indices = np.zeros((n_queries, k), dtype=int_dtype)

    for query_idx in prange(n_queries):
        scores = np.zeros(num_docs, dtype=np.uint16)
        for query_pointer in range(
            query_pointers[query_idx], query_pointers[query_idx + 1]
        ):
            token = query_tokens_ids_flat[query_pointer]
            for posting in range(indptr[token], indptr[token + 1]):
                scores[indices[posting]] += data_q[posting]

        values = np.zeros(k, dtype=np.int64)
        result_indices = topk_indices[query_idx]
        length = 0
        tau = np.int64(-1)

        if n_chunks > k:
            chunk_maxes = np.empty(n_chunks, dtype=np.uint16)
            largest_chunk_maximum = np.uint16(0)
            for chunk_idx in range(n_chunks):
                start = chunk_idx * chunk
                end = min(start + chunk, num_docs)
                m0 = np.uint16(0)
                m1 = np.uint16(0)
                m2 = np.uint16(0)
                m3 = np.uint16(0)
                document = start
                while document + 4 <= end:
                    if scores[document] > m0:
                        m0 = scores[document]
                    if scores[document + 1] > m1:
                        m1 = scores[document + 1]
                    if scores[document + 2] > m2:
                        m2 = scores[document + 2]
                    if scores[document + 3] > m3:
                        m3 = scores[document + 3]
                    document += 4
                while document < end:
                    if scores[document] > m0:
                        m0 = scores[document]
                    document += 1
                if m1 > m0:
                    m0 = m1
                if m2 > m0:
                    m0 = m2
                if m3 > m0:
                    m0 = m3
                chunk_maxes[chunk_idx] = m0
                if m0 > largest_chunk_maximum:
                    largest_chunk_maximum = m0

            # FQ uses a uint16 accumulator, but real query maxima occupy only
            # a small prefix of that range. Size the exact histogram to the
            # observed maximum instead of clearing all 65,536 bins per query.
            chunk_max_counts = np.zeros(
                int(largest_chunk_maximum) + 1, dtype=np.int32
            )
            for chunk_idx in range(n_chunks):
                chunk_max_counts[int(chunk_maxes[chunk_idx])] += 1

            chunks_seen = 0
            fill_bound = np.int64(0)
            for value in range(len(chunk_max_counts) - 1, -1, -1):
                chunks_seen += chunk_max_counts[value]
                if chunks_seen >= k:
                    fill_bound = np.int64(value)
                    break

            for chunk_idx in range(n_chunks):
                chunk_maximum = np.int64(chunk_maxes[chunk_idx])
                if length >= k:
                    if chunk_maximum <= tau:
                        continue
                elif chunk_maximum < fill_bound:
                    continue
                start = chunk_idx * chunk
                end = min(start + chunk, num_docs)
                for document in range(start, end):
                    value = np.int64(scores[document])
                    if length < k:
                        if value >= fill_bound:
                            heap_push(
                                values,
                                result_indices,
                                value,
                                document,
                                length,
                            )
                            length += 1
                            if length == k:
                                tau = values[0]
                    elif value > tau:
                        values[0] = value
                        result_indices[0] = document
                        sift_up(values, result_indices, 0, length)
                        tau = values[0]
        else:
            for document in range(num_docs):
                value = np.int64(scores[document])
                if length < k:
                    heap_push(values, result_indices, value, document, length)
                    length += 1
                    if length == k:
                        tau = values[0]
                elif value > tau:
                    values[0] = value
                    result_indices[0] = document
                    sift_up(values, result_indices, 0, length)
                    tau = values[0]

        if sorted:
            order = np.flip(np.argsort(values))
            for rank in range(k):
                topk_scores[query_idx, rank] = (
                    np.float32(values[order[rank]]) * step
                )
            reordered_indices = result_indices[order]
            for rank in range(k):
                result_indices[rank] = reordered_indices[rank]
        else:
            for rank in range(k):
                topk_scores[query_idx, rank] = np.float32(values[rank]) * step

    return topk_scores, topk_indices


@njit(parallel=True, cache=True)
def _build_adaptive_quantized_data(data, indptr):
    """Build direct 7-bit impacts and per-token maxima."""
    maximum = np.float32(0.0)
    for posting in range(len(data)):
        if data[posting] > maximum:
            maximum = data[posting]

    step = (
        np.float64(maximum) / _ADAPTIVE_QUANTIZATION_LEVELS
        if maximum > 0
        else 1.0
    )

    data_q = np.empty(len(data), dtype=np.uint8)
    for posting in prange(len(data)):
        value = int(np.float64(data[posting]) / step + 0.5)
        if value > _ADAPTIVE_QUANTIZATION_LEVELS:
            value = _ADAPTIVE_QUANTIZATION_LEVELS
        data_q[posting] = value

    column_max = np.zeros(len(indptr) - 1, dtype=np.uint8)
    for token in prange(len(column_max)):
        maximum_q = np.uint8(0)
        for posting in range(indptr[token], indptr[token + 1]):
            if data_q[posting] > maximum_q:
                maximum_q = data_q[posting]
        column_max[token] = maximum_q

    return data_q, np.float32(step), column_max


@njit(parallel=True, cache=True)
def _adaptive_query_shifts(
    query_tokens_ids_flat: np.ndarray,
    query_pointers: np.ndarray,
    column_max: np.ndarray,
):
    """Return the finest overflow-safe power-of-two scale per query."""
    n_queries = len(query_pointers) - 1
    query_shifts = np.zeros(n_queries, dtype=np.uint8)
    for query_idx in prange(n_queries):
        query_start = query_pointers[query_idx]
        query_end = query_pointers[query_idx + 1]
        shift = 0
        while True:
            half = 0 if shift == 0 else 1 << (shift - 1)
            upper_bound = 0
            for query_pointer in range(query_start, query_end):
                token = query_tokens_ids_flat[query_pointer]
                upper_bound += (int(column_max[token]) + half) >> shift
            if upper_bound <= 255:
                break
            shift += 1
        query_shifts[query_idx] = shift
    return query_shifts


@njit(cache=True)
def _gather_queries(query_tokens_ids_flat, query_pointers, query_indices):
    """Pack selected queries into a contiguous flat/pointer representation."""
    n_queries = len(query_indices)
    total_tokens = 0
    for output_idx in range(n_queries):
        query_idx = query_indices[output_idx]
        total_tokens += query_pointers[query_idx + 1] - query_pointers[query_idx]

    gathered_tokens = np.empty(total_tokens, dtype=query_tokens_ids_flat.dtype)
    gathered_pointers = np.empty(n_queries + 1, dtype=query_pointers.dtype)
    gathered_pointers[0] = 0
    position = 0
    for output_idx in range(n_queries):
        query_idx = query_indices[output_idx]
        for source in range(
            query_pointers[query_idx], query_pointers[query_idx + 1]
        ):
            gathered_tokens[position] = query_tokens_ids_flat[source]
            position += 1
        gathered_pointers[output_idx + 1] = position
    return gathered_tokens, gathered_pointers


@njit(parallel=True, cache=True)
def _retrieve_internal_jitted_parallel_adaptive_quantized(
    query_tokens_ids_flat: np.ndarray,
    query_pointers: np.ndarray,
    query_indices: np.ndarray,
    query_shifts: np.ndarray,
    k: int,
    sorted: bool,
    int_dtype: np.dtype,
    data_q: np.ndarray,
    step: np.float32,
    indptr: np.ndarray,
    indices: np.ndarray,
    num_docs: int,
):
    """Retrieve overflow-safe queries with a one-byte score accumulator."""
    n_queries = len(query_indices)
    chunk = _ADAPTIVE_SELECTION_CHUNK_SIZE
    n_chunks = (num_docs + chunk - 1) // chunk
    topk_scores = np.zeros((n_queries, k), dtype=np.float32)
    topk_indices = np.zeros((n_queries, k), dtype=int_dtype)

    for output_idx in prange(n_queries):
        query_idx = query_indices[output_idx]
        query_start = query_pointers[query_idx]
        query_end = query_pointers[query_idx + 1]
        shift = int(query_shifts[query_idx])
        scores = np.zeros(num_docs, dtype=np.uint8)
        if shift == 0:
            for query_pointer in range(query_start, query_end):
                token = query_tokens_ids_flat[query_pointer]
                for posting in range(indptr[token], indptr[token + 1]):
                    scores[indices[posting]] += data_q[posting]
        else:
            half = 1 << (shift - 1)
            for query_pointer in range(query_start, query_end):
                token = query_tokens_ids_flat[query_pointer]
                for posting in range(indptr[token], indptr[token + 1]):
                    contribution = (int(data_q[posting]) + half) >> shift
                    scores[indices[posting]] += np.uint8(contribution)

        values = np.zeros(k, dtype=np.uint8)
        result_indices = topk_indices[output_idx]
        length = 0
        tau = np.uint8(0)

        if n_chunks > k:
            chunk_maxes = np.empty(n_chunks, dtype=np.uint8)
            chunk_max_counts = np.zeros(256, dtype=np.int32)
            for chunk_idx in range(n_chunks):
                start = chunk_idx * chunk
                end = min(start + chunk, num_docs)
                m0 = np.uint8(0)
                m1 = np.uint8(0)
                m2 = np.uint8(0)
                m3 = np.uint8(0)
                document = start
                while document + 4 <= end:
                    if scores[document] > m0:
                        m0 = scores[document]
                    if scores[document + 1] > m1:
                        m1 = scores[document + 1]
                    if scores[document + 2] > m2:
                        m2 = scores[document + 2]
                    if scores[document + 3] > m3:
                        m3 = scores[document + 3]
                    document += 4
                while document < end:
                    if scores[document] > m0:
                        m0 = scores[document]
                    document += 1
                if m1 > m0:
                    m0 = m1
                if m2 > m0:
                    m0 = m2
                if m3 > m0:
                    m0 = m3
                chunk_maximum = m0
                chunk_maxes[chunk_idx] = chunk_maximum
                chunk_max_counts[int(chunk_maximum)] += 1

            # Adaptive scores have only 256 possible values. A tiny histogram
            # finds the kth-largest chunk maximum exactly, without maintaining
            # and sifting a size-k heap over every chunk.
            chunks_seen = 0
            fill_bound = np.uint8(0)
            for value in range(255, -1, -1):
                chunks_seen += chunk_max_counts[value]
                if chunks_seen >= k:
                    fill_bound = np.uint8(value)
                    break

            for chunk_idx in range(n_chunks):
                if length >= k:
                    if chunk_maxes[chunk_idx] <= tau:
                        continue
                elif chunk_maxes[chunk_idx] < fill_bound:
                    continue
                start = chunk_idx * chunk
                end = min(start + chunk, num_docs)
                for document in range(start, end):
                    value = scores[document]
                    if length < k:
                        if value >= fill_bound:
                            heap_push(
                                values,
                                result_indices,
                                value,
                                document,
                                length,
                            )
                            length += 1
                            if length == k:
                                tau = values[0]
                    elif value > tau:
                        values[0] = value
                        result_indices[0] = document
                        sift_up(values, result_indices, 0, length)
                        tau = values[0]
        else:
            for document in range(num_docs):
                value = scores[document]
                if length < k:
                    heap_push(values, result_indices, value, document, length)
                    length += 1
                    if length == k:
                        tau = values[0]
                elif value > tau:
                    values[0] = value
                    result_indices[0] = document
                    sift_up(values, result_indices, 0, length)
                    tau = values[0]

        result_step = step * np.float32(1 << shift)
        if sorted:
            order = np.flip(np.argsort(values))
            for rank in range(k):
                topk_scores[output_idx, rank] = (
                    np.float32(values[order[rank]]) * result_step
                )
            reordered_indices = result_indices[order]
            for rank in range(k):
                result_indices[rank] = reordered_indices[rank]
        else:
            for rank in range(k):
                topk_scores[output_idx, rank] = (
                    np.float32(values[rank]) * result_step
                )

    return topk_scores, topk_indices


def _retrieve_numba_functional(
    query_tokens_ids,
    scores,
    corpus: List[Any] = None,
    k: int = 10,
    sorted: bool = True,
    return_as: str = "tuple",
    show_progress: bool = True,
    leave_progress: bool = False,
    n_threads: int = 0,
    chunksize: int = None,
    nonoccurrence_array=None,
    backend_selection="numba",
    dtype="float32",
    int_dtype="int32",
    weight_mask=None,
    exact_ties=False,
    quantize=False,
):
    from numba import get_num_threads, set_num_threads, njit

    global _ADAPTIVE_VERSION_WARNING_EMITTED


    if backend_selection != "numba":
        error_msg = "The `numba` backend must be selected when retrieving using the numba backend. Please choose a different backend or change the backend_selection parameter to numba."
        raise ValueError(error_msg)

    if chunksize != None:
        # warn the user that the chunksize parameter is ignored
        logging.warning(
            "The `chunksize` parameter is ignored in the `retrieve` function when using the `numba` backend."
            "The function will automatically determine the best chunksize."
        )

    allowed_return_as = ["tuple", "documents"]

    if return_as not in allowed_return_as:
        raise ValueError("`return_as` must be either 'tuple' or 'documents'")
    else:
        pass

    if n_threads == -1:
        n_threads = os.cpu_count()
    elif n_threads == 0:
        n_threads = 1

    # get og thread count
    og_n_threads = get_num_threads()
    set_num_threads(n_threads)


    # convert query_tokens_ids from list of list to a flat 1-d np.ndarray with
    # pointers to the start of each query to be used to find the boundaries of each query
    query_pointers = np.cumsum([0] + [len(q) for q in query_tokens_ids], dtype=int_dtype)
    query_tokens_ids_flat = np.concatenate(query_tokens_ids).astype(int_dtype)

    if quantize not in (False, True, "adaptive"):
        raise ValueError("quantize must be False, True, or 'adaptive'.")

    if quantize == "adaptive" and not _ADAPTIVE_UINT8_SUPPORTED:
        if not _ADAPTIVE_VERSION_WARNING_EMITTED:
            logging.warning(
                "quantize='adaptive' requires Numba >= 0.62 for efficient "
                "uint8 code generation; falling back to quantize=True."
            )
            _ADAPTIVE_VERSION_WARNING_EMITTED = True
        quantize = True

    if quantize:
        if nonoccurrence_array is not None:
            raise ValueError(
                "Quantized retrieval is not supported with the 'bm25l'/'bm25+' methods."
            )
        if weight_mask is not None:
            raise ValueError("Quantized retrieval is not supported with weight_mask.")
        if exact_ties:
            raise ValueError(
                "Quantized retrieval computes approximate scores and cannot honor "
                "exact_ties=True."
            )
        # Quantized postings are derived from the float index once and cached
        # on the scores dict (save/load only persists the named arrays).
        if (
            quantize == "adaptive"
            and scores["num_docs"] >= _ADAPTIVE_MIN_NUM_DOCS
        ):
            if "data_q_adaptive" not in scores:
                (
                    scores["data_q_adaptive"],
                    scores["q_step_adaptive"],
                    scores["q_column_max_adaptive"],
                ) = _build_adaptive_quantized_data(
                    scores["data"], scores["indptr"]
                )
            query_shifts = _adaptive_query_shifts(
                query_tokens_ids_flat,
                query_pointers,
                scores["q_column_max_adaptive"],
            )
            fast_queries = np.flatnonzero(
                query_shifts <= _ADAPTIVE_MAX_SHIFT
            ).astype(int_dtype)
            n_queries = len(query_pointers) - 1
            if (
                len(fast_queries)
                < _ADAPTIVE_MIN_ONE_BYTE_FRACTION * n_queries
            ):
                fast_queries = np.empty(0, dtype=int_dtype)
            fallback_quantized = None
            if len(fast_queries) < n_queries:
                # Scaled 7-bit impacts eventually lose more precision than the
                # one-byte accumulator saves. Riskier queries use the original
                # 8-bit FQ representation rather than merely widening the
                # coarser adaptive impacts to uint16.
                if "data_q" not in scores:
                    scores["data_q"], scores["q_step"] = _build_quantized_data(
                        scores["data"]
                    )
                fallback_quantized = dict(
                    data_q=scores["data_q"],
                    step=scores["q_step"],
                )
            adaptive_kwargs = dict(
                query_tokens_ids_flat=query_tokens_ids_flat,
                query_pointers=query_pointers,
                k=k,
                sorted=sorted,
                int_dtype=np.dtype(int_dtype),
                data_q=scores["data_q_adaptive"],
                step=scores["q_step_adaptive"],
                indptr=scores["indptr"],
                indices=scores["indices"],
                num_docs=scores["num_docs"],
            )
            if len(fast_queries) == n_queries:
                (
                    retrieved_scores,
                    retrieved_indices,
                ) = _retrieve_internal_jitted_parallel_adaptive_quantized(
                    query_indices=fast_queries,
                    query_shifts=query_shifts,
                    **adaptive_kwargs,
                )
            elif len(fast_queries) == 0:
                fallback_kwargs = adaptive_kwargs.copy()
                fallback_kwargs.update(fallback_quantized)
                # The low-yield guard promises to preserve FQ for the whole
                # batch. Keep that promise at the selection layer too. The
                # dynamic histogram wins on the smaller fallback subset of a
                # genuinely mixed batch, but can regress long-query workloads
                # when every query falls back (Climate-FEVER on Kaggle was
                # 0.67x FQ). In the whole-batch case, dispatch the unchanged
                # FQ heap so scores, documents, and performance behavior all
                # match quantize=True.
                fallback_retriever = _retrieve_internal_jitted_parallel_quantized
                (
                    retrieved_scores,
                    retrieved_indices,
                ) = fallback_retriever(
                    **fallback_kwargs
                )
            else:
                fallback_queries = np.flatnonzero(
                    query_shifts > _ADAPTIVE_MAX_SHIFT
                ).astype(int_dtype)
                fast_scores, fast_indices = (
                    _retrieve_internal_jitted_parallel_adaptive_quantized(
                        query_indices=fast_queries,
                        query_shifts=query_shifts,
                        **adaptive_kwargs,
                    )
                )
                fallback_tokens, fallback_pointers = _gather_queries(
                    query_tokens_ids_flat,
                    query_pointers,
                    fallback_queries,
                )
                fallback_kwargs = adaptive_kwargs.copy()
                fallback_kwargs["query_tokens_ids_flat"] = fallback_tokens
                fallback_kwargs["query_pointers"] = fallback_pointers
                fallback_kwargs.update(fallback_quantized)
                fallback_retriever = (
                    _retrieve_internal_jitted_parallel_quantized_histogram
                    if len(fallback_queries) >= _FQ_HISTOGRAM_MIN_QUERIES
                    else _retrieve_internal_jitted_parallel_quantized
                )
                fallback_scores, fallback_indices = (
                    fallback_retriever(
                        **fallback_kwargs,
                    )
                )
                retrieved_scores = np.empty((n_queries, k), dtype=np.float32)
                retrieved_indices = np.empty(
                    (n_queries, k), dtype=np.dtype(int_dtype)
                )
                retrieved_scores[fast_queries] = fast_scores
                retrieved_indices[fast_queries] = fast_indices
                retrieved_scores[fallback_queries] = fallback_scores
                retrieved_indices[fallback_queries] = fallback_indices
        else:
            if "data_q" not in scores:
                scores["data_q"], scores["q_step"] = _build_quantized_data(
                    scores["data"]
                )
            n_queries = len(query_pointers) - 1
            n_chunks = (
                scores["num_docs"] + _SELECTION_CHUNK_SIZE - 1
            ) // _SELECTION_CHUNK_SIZE
            quantized_retriever = (
                _retrieve_internal_jitted_parallel_quantized_histogram
                if (
                    quantize == "adaptive"
                    and n_queries >= _FQ_HISTOGRAM_MIN_QUERIES
                    and n_chunks > k
                )
                else _retrieve_internal_jitted_parallel_quantized
            )
            (
                retrieved_scores,
                retrieved_indices,
            ) = quantized_retriever(
                query_tokens_ids_flat=query_tokens_ids_flat,
                query_pointers=query_pointers,
                k=k,
                sorted=sorted,
                int_dtype=np.dtype(int_dtype),
                data_q=scores["data_q"],
                step=scores["q_step"],
                indptr=scores["indptr"],
                indices=scores["indices"],
                num_docs=scores["num_docs"],
            )
    elif nonoccurrence_array is None:
        kernel_kwargs = dict(
            k=k,
            sorted=sorted,
            dtype=np.dtype(dtype),
            int_dtype=np.dtype(int_dtype),
            data=scores["data"],
            indptr=scores["indptr"],
            indices=scores["indices"],
            num_docs=scores["num_docs"],
            weight_mask=weight_mask,
        )
        # Both kernels below may be used depending on the tie rate, so make
        # sure both are compiled on the first call (e.g. a warmup): otherwise
        # the exhaustive kernel would be JIT-compiled in the middle of the
        # first large retrieval. The warmup runs a single query and is keyed
        # on the argument types that determine the compiled specialization.
        warm_key = (
            str(np.dtype(dtype)),
            str(np.dtype(int_dtype)),
            str(scores["indptr"].dtype),
            str(scores["indices"].dtype),
            bool(sorted),
            weight_mask is None,
        )
        if warm_key not in _EXHAUSTIVE_KERNEL_WARMED and len(query_pointers) > 1:
            _EXHAUSTIVE_KERNEL_WARMED.add(warm_key)
            _retrieve_internal_jitted_parallel_nonoccurrence(
                query_pointers=query_pointers[:2],
                query_tokens_ids_flat=query_tokens_ids_flat,
                nonoccurrence_array=None,
                **kernel_kwargs,
            )
        # The pruned selection is exact but reverts to the exhaustive scan for
        # queries whose top-k contains tied scores; if a probe of the first
        # queries shows that ties dominate (as is common with large k), skip
        # the pruning attempt for the remaining queries.
        n_queries = len(query_pointers) - 1
        n_chunks = (scores["num_docs"] + _SELECTION_CHUNK_SIZE - 1) // _SELECTION_CHUNK_SIZE
        n_probe = min(32, n_queries) if n_chunks > k else 0
        if n_probe > 0:
            retrieved_scores, retrieved_indices, n_exhaustive = _retrieve_internal_jitted_parallel(
                query_pointers=query_pointers[: n_probe + 1],
                query_tokens_ids_flat=query_tokens_ids_flat,
                exact_ties=exact_ties,
                **kernel_kwargs,
            )
        else:
            retrieved_scores = retrieved_indices = None
            n_exhaustive = 1  # pruning cannot engage: use the exhaustive kernel
        if n_queries > n_probe:
            rest_pointers = query_pointers[n_probe:] - query_pointers[n_probe]
            rest_tokens = query_tokens_ids_flat[query_pointers[n_probe]:]
            if 2 * n_exhaustive < max(n_probe, 1):
                rest_scores, rest_indices, _ = _retrieve_internal_jitted_parallel(
                    query_pointers=rest_pointers,
                    query_tokens_ids_flat=rest_tokens,
                    exact_ties=exact_ties,
                    **kernel_kwargs,
                )
            else:
                # ties dominate, so the pruning attempts would be wasted work:
                # run the exhaustive kernel directly (identical results)
                rest_scores, rest_indices = _retrieve_internal_jitted_parallel_nonoccurrence(
                    query_pointers=rest_pointers,
                    query_tokens_ids_flat=rest_tokens,
                    nonoccurrence_array=None,
                    **kernel_kwargs,
                )
            if retrieved_scores is None:
                retrieved_scores, retrieved_indices = rest_scores, rest_indices
            else:
                retrieved_scores = np.concatenate((retrieved_scores, rest_scores))
                retrieved_indices = np.concatenate((retrieved_indices, rest_indices))
    else:
        retrieved_scores, retrieved_indices = _retrieve_internal_jitted_parallel_nonoccurrence(
            query_pointers=query_pointers,
            query_tokens_ids_flat=query_tokens_ids_flat,
            k=k,
            sorted=sorted,
            dtype=np.dtype(dtype),
            int_dtype=np.dtype(int_dtype),
            data=scores["data"],
            indptr=scores["indptr"],
            indices=scores["indices"],
            num_docs=scores["num_docs"],
            nonoccurrence_array=nonoccurrence_array,
            weight_mask=weight_mask,
        )

    # reset the number of threads
    set_num_threads(og_n_threads)

    if corpus is None:
        retrieved_docs = retrieved_indices
    else:
        # if it is a JsonlCorpus object, we do not need to convert it to a list
        if isinstance(corpus, utils.corpus.JsonlCorpus):
            retrieved_docs = corpus[retrieved_indices]
        elif isinstance(corpus, np.ndarray) and corpus.ndim == 1:
            retrieved_docs = corpus[retrieved_indices]
        else:
            index_flat = retrieved_indices.flatten().tolist()
            results = [corpus[i] for i in index_flat]
            retrieved_docs = np.array(results).reshape(retrieved_indices.shape)

    if return_as == "tuple":
        return retrieved_docs, retrieved_scores
    elif return_as == "documents":
        return retrieved_docs
    else:
        raise ValueError("`return_as` must be either 'tuple' or 'documents'")
