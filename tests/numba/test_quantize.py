import unittest
from unittest import mock

import numpy as np

import bm25s_fast_preview as bm25s
from bm25s_fast_preview.numba.retrieve_utils import (
    _adaptive_query_shifts,
    _build_adaptive_quantized_data,
    _build_quantized_data,
    _retrieve_internal_jitted_parallel_adaptive_quantized,
    _retrieve_internal_jitted_parallel_quantized,
    _retrieve_internal_jitted_parallel_quantized_histogram,
    _retrieve_numba_functional,
)


class TestNumbaQuantize(unittest.TestCase):
    """quantize=True retrieves with 8-bit impacts: scores are approximate
    (within the quantization tolerance) and the returned documents must
    closely match the exact retrieval."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(11)
        n_vocab = 500
        corpus = [(rng.zipf(1.4, size=20) % n_vocab).tolist() for _ in range(20000)]
        cls.model = bm25s.BM25(backend="numba")
        cls.model.index((corpus, {i: i for i in range(n_vocab)}), show_progress=False)
        cls.queries = [(rng.zipf(1.3, size=6) % n_vocab).tolist() for _ in range(40)]

    def test_quantized_close_to_exact(self):
        k = 50
        exact_docs, exact_scores = self.model.retrieve(
            self.queries, k=k, show_progress=False
        )
        q_docs, q_scores = self.model.retrieve(
            self.queries, k=k, show_progress=False, quantize=True
        )

        step = float(self.model.scores["q_step"])
        n_terms = max(len(q) for q in self.queries)
        # every document score is off by at most step/2 per query term
        tol = step * n_terms

        for i in range(len(self.queries)):
            # the document sets may legitimately differ among (near-)ties, but
            # both runs must retrieve documents of equivalent score quality:
            # the quantized cutoff cannot fall below the exact cutoff by more
            # than the quantization tolerance
            self.assertGreaterEqual(q_scores[i, -1], exact_scores[i, -1] - 2 * tol)

            # rank-by-rank, de-quantized scores stay within tolerance
            self.assertTrue(np.all(np.abs(q_scores[i] - exact_scores[i]) <= 2 * tol))

            exact_set = set(exact_docs[i].tolist())
            quant_set = set(q_docs[i].tolist())
            self.assertGreaterEqual(len(exact_set & quant_set) / k, 0.5)

        # scores are sorted
        self.assertTrue(np.all(np.diff(q_scores, axis=1) <= 0))

    def test_quantized_data_cached(self):
        self.model.retrieve(self.queries[:2], k=5, show_progress=False, quantize=True)
        self.assertIn("data_q", self.model.scores)
        self.assertEqual(self.model.scores["data_q"].dtype, np.uint8)

    def test_adaptive_small_index_uses_uint16_fallback(self):
        k = 50
        quantized_docs, quantized_scores = self.model.retrieve(
            self.queries, k=k, show_progress=False, quantize=True
        )
        adaptive_docs, adaptive_scores = self.model.retrieve(
            self.queries,
            k=k,
            show_progress=False,
            quantize="adaptive",
        )

        np.testing.assert_array_equal(adaptive_docs, quantized_docs)
        np.testing.assert_array_equal(adaptive_scores, quantized_scores)
        self.assertIn("data_q", self.model.scores)
        self.assertNotIn("data_q_adaptive", self.model.scores)

    def test_adaptive_kernel_matches_scaled_integer_reference(self):
        data_q, step, column_max = _build_adaptive_quantized_data(
            self.model.scores["data"], self.model.scores["indptr"]
        )
        self.assertEqual(data_q.dtype, np.uint8)
        self.assertEqual(column_max.dtype, np.uint8)
        self.assertLessEqual(int(data_q.max()), 127)

        queries = self.queries[:8]
        pointers = np.cumsum([0] + [len(query) for query in queries], dtype=np.int32)
        flat = np.concatenate(queries).astype(np.int32)
        shifts = _adaptive_query_shifts(flat, pointers, column_max)
        query_indices = np.arange(len(queries), dtype=np.int32)
        k = 50
        scores, documents = _retrieve_internal_jitted_parallel_adaptive_quantized(
            flat,
            pointers,
            query_indices,
            shifts,
            k,
            True,
            np.dtype("int32"),
            data_q,
            step,
            self.model.scores["indptr"],
            self.model.scores["indices"],
            self.model.scores["num_docs"],
        )

        for row, query in enumerate(queries):
            shift = int(shifts[row])
            half = 0 if shift == 0 else 1 << (shift - 1)
            dense = np.zeros(self.model.scores["num_docs"], dtype=np.int64)
            for token in query:
                start = self.model.scores["indptr"][token]
                end = self.model.scores["indptr"][token + 1]
                contribution = (
                    data_q[start:end].astype(np.int64) + half
                ) >> shift
                dense[self.model.scores["indices"][start:end]] += contribution

            # The per-column upper bound proves that uint8 accumulation cannot
            # wrap, including when a query repeats a token.
            upper_bound = sum(
                (int(column_max[token]) + half) >> shift for token in query
            )
            self.assertLessEqual(upper_bound, 255)
            self.assertLessEqual(int(dense.max()), 255)

            result_step = float(step) * (1 << shift)
            expected_values = np.sort(dense)[-k:][::-1] * result_step
            np.testing.assert_allclose(scores[row], expected_values, rtol=1e-6)
            np.testing.assert_allclose(
                scores[row], dense[documents[row]] * result_step, rtol=1e-6
            )

    def test_fq_histogram_matches_original_heap(self):
        data_q, step = _build_quantized_data(self.model.scores["data"])
        queries = self.queries[:8]
        pointers = np.cumsum(
            [0] + [len(query) for query in queries], dtype=np.int32
        )
        flat = np.concatenate(queries).astype(np.int32)
        kwargs = dict(
            query_tokens_ids_flat=flat,
            query_pointers=pointers,
            k=50,
            sorted=True,
            int_dtype=np.dtype("int32"),
            data_q=data_q,
            step=step,
            indptr=self.model.scores["indptr"],
            indices=self.model.scores["indices"],
            num_docs=self.model.scores["num_docs"],
        )
        heap_scores, heap_documents = (
            _retrieve_internal_jitted_parallel_quantized(**kwargs)
        )
        histogram_scores, histogram_documents = (
            _retrieve_internal_jitted_parallel_quantized_histogram(**kwargs)
        )

        np.testing.assert_array_equal(histogram_scores, heap_scores)
        np.testing.assert_array_equal(histogram_documents, heap_documents)

    def test_adaptive_large_index_dispatch_and_long_query_fallback(self):
        # A sparse synthetic index with a million logical documents exercises
        # the cache-aware public dispatch without allocating a million-token
        # corpus. All three token columns post to document zero.
        scores = {
            "data": np.ones(3, dtype=np.float32),
            "indices": np.zeros(3, dtype=np.int64),
            "indptr": np.arange(4, dtype=np.int64),
            "num_docs": 1_000_000,
        }
        queries = [[0], [0, 1, 2], [0] * 24]
        documents, result_scores = _retrieve_numba_functional(
            queries,
            scores,
            k=3,
            show_progress=False,
            n_threads=1,
            int_dtype="int64",
            quantize="adaptive",
        )

        self.assertIn("data_q_adaptive", scores)
        self.assertIn("q_column_max_adaptive", scores)
        shifts = _adaptive_query_shifts(
            np.concatenate(queries).astype(np.int64),
            np.cumsum([0] + [len(query) for query in queries], dtype=np.int64),
            scores["q_column_max_adaptive"],
        )
        np.testing.assert_array_equal(shifts, np.array([0, 1, 4], dtype=np.uint8))
        self.assertEqual(documents.dtype, np.int64)
        self.assertTrue(np.all(documents[:, 0] == 0))
        self.assertTrue(np.all(np.diff(result_scores, axis=1) <= 0))

        # Both scaled queries are routed through the original 8-bit/uint16
        # path, so they retain FQ precision instead of widening coarse 7-bit
        # adaptive impacts.
        self.assertIn("data_q", scores)
        expected_scaled = (
            3 * int(scores["data_q"][0]) * float(scores["q_step"])
        )
        self.assertAlmostEqual(
            float(result_scores[1, 0]), expected_scaled, places=5
        )
        expected = (
            24
            * int(scores["data_q"][0])
            * float(scores["q_step"])
        )
        self.assertAlmostEqual(float(result_scores[2, 0]), expected, places=5)

    def test_adaptive_low_yield_batch_uses_fq_fallback(self):
        scores = {
            "data": np.array([0.37, 0.83, 1.0], dtype=np.float32),
            "indices": np.zeros(3, dtype=np.int64),
            "indptr": np.arange(4, dtype=np.int64),
            "num_docs": 1_000_000,
        }
        queries = [[0]] + [[0] * 24 for _ in range(5)]
        fallback_scores = np.zeros((len(queries), 3), dtype=np.float32)
        fallback_documents = np.zeros((len(queries), 3), dtype=np.int64)

        # Only one of six queries is one-byte safe. Invoking a second kernel
        # for that small subset costs more than it saves, so adaptive retrieval
        # deliberately preserves the FQ result for the complete batch.
        with mock.patch(
            "bm25s_fast_preview.numba.retrieve_utils."
            "_retrieve_internal_jitted_parallel_adaptive_quantized",
            side_effect=AssertionError("one-byte kernel should not run"),
        ), mock.patch(
            "bm25s_fast_preview.numba.retrieve_utils."
            "_retrieve_internal_jitted_parallel_quantized",
            return_value=(fallback_scores, fallback_documents),
        ) as fallback:
            adaptive_documents, adaptive_scores = _retrieve_numba_functional(
                queries,
                scores,
                k=3,
                show_progress=False,
                n_threads=1,
                int_dtype="int64",
                quantize="adaptive",
            )

        fallback.assert_called_once()
        np.testing.assert_array_equal(adaptive_documents, fallback_documents)
        np.testing.assert_array_equal(adaptive_scores, fallback_scores)

    def test_adaptive_large_low_yield_batch_uses_original_fq(self):
        scores = {
            "data": np.ones(1, dtype=np.float32),
            "indices": np.zeros(1, dtype=np.int64),
            "indptr": np.arange(2, dtype=np.int64),
            "num_docs": 1_000_000,
        }
        queries = [[0] * 24 for _ in range(256)]
        expected_scores = np.zeros((len(queries), 3), dtype=np.float32)
        expected_documents = np.zeros((len(queries), 3), dtype=np.int64)
        with mock.patch(
            "bm25s_fast_preview.numba.retrieve_utils."
            "_retrieve_internal_jitted_parallel_quantized_histogram",
            side_effect=AssertionError("histogram fallback should not run"),
        ), mock.patch(
            "bm25s_fast_preview.numba.retrieve_utils."
            "_retrieve_internal_jitted_parallel_quantized",
            return_value=(expected_scores, expected_documents),
        ) as fallback:
            documents, result_scores = _retrieve_numba_functional(
                queries,
                scores,
                k=3,
                show_progress=False,
                n_threads=1,
                int_dtype="int64",
                quantize="adaptive",
            )

        fallback.assert_called_once()
        np.testing.assert_array_equal(documents, expected_documents)
        np.testing.assert_array_equal(result_scores, expected_scores)

    def test_adaptive_large_mixed_fallback_subset_uses_histogram(self):
        scores = {
            "data": np.ones(1, dtype=np.float32),
            "indices": np.zeros(1, dtype=np.int64),
            "indptr": np.arange(2, dtype=np.int64),
            "num_docs": 1_000_000,
        }
        # Exactly 20% of the batch is one-byte safe, so adaptive dispatch is
        # retained and the 256-query fallback subset can amortize the exact
        # uint16 histogram.
        queries = [[0] for _ in range(64)] + [
            [0] * 24 for _ in range(256)
        ]
        fast_scores = np.zeros((64, 3), dtype=np.float32)
        fast_documents = np.zeros((64, 3), dtype=np.int64)
        fallback_scores = np.zeros((256, 3), dtype=np.float32)
        fallback_documents = np.zeros((256, 3), dtype=np.int64)
        with mock.patch(
            "bm25s_fast_preview.numba.retrieve_utils."
            "_retrieve_internal_jitted_parallel_adaptive_quantized",
            return_value=(fast_scores, fast_documents),
        ) as fast, mock.patch(
            "bm25s_fast_preview.numba.retrieve_utils."
            "_retrieve_internal_jitted_parallel_quantized_histogram",
            return_value=(fallback_scores, fallback_documents),
        ) as histogram:
            documents, result_scores = _retrieve_numba_functional(
                queries,
                scores,
                k=3,
                show_progress=False,
                n_threads=1,
                int_dtype="int64",
                quantize="adaptive",
            )

        fast.assert_called_once()
        histogram.assert_called_once()
        self.assertEqual(documents.shape, (320, 3))
        self.assertEqual(result_scores.shape, (320, 3))

    def test_adaptive_model_level_flag(self):
        model = bm25s.BM25(backend="numba", quantize="adaptive")
        model.index(
            ([[1, 2, 3], [2, 3, 4], [3, 4, 5]] * 100, {i: i for i in range(6)}),
            show_progress=False,
        )
        docs, scores = model.retrieve([[2, 3]], k=3, show_progress=False)
        self.assertIn("data_q", model.scores)
        self.assertNotIn("data_q_adaptive", model.scores)
        self.assertEqual(docs.shape, (1, 3))
        self.assertTrue(np.all(np.diff(scores, axis=1) <= 0))

    def test_adaptive_falls_back_on_older_numba(self):
        scores = {
            "data": np.ones(1, dtype=np.float32),
            "indices": np.zeros(1, dtype=np.int32),
            "indptr": np.arange(2, dtype=np.int32),
            "num_docs": 1_000_000,
        }
        with mock.patch(
            "bm25s_fast_preview.numba.retrieve_utils."
            "_ADAPTIVE_UINT8_SUPPORTED",
            False,
        ), mock.patch(
            "bm25s_fast_preview.numba.retrieve_utils."
            "_ADAPTIVE_VERSION_WARNING_EMITTED",
            False,
        ):
            with self.assertLogs(level="WARNING"):
                _retrieve_numba_functional(
                    [[0]],
                    scores,
                    k=1,
                    show_progress=False,
                    n_threads=1,
                    quantize="adaptive",
                )
        self.assertIn("data_q", scores)
        self.assertNotIn("data_q_adaptive", scores)

    def test_model_level_flag(self):
        model = bm25s.BM25(backend="numba", quantize=True)
        model.index(
            ([[1, 2, 3], [2, 3, 4], [3, 4, 5]] * 100, {i: i for i in range(6)}),
            show_progress=False,
        )
        docs, scores = model.retrieve([[2, 3]], k=3, show_progress=False)
        self.assertIn("data_q", model.scores)
        self.assertEqual(docs.shape, (1, 3))

    def test_unsupported_combinations(self):
        with self.assertRaises(ValueError):
            self.model.retrieve(
                self.queries[:2], k=5, show_progress=False,
                quantize=True, exact_ties=True,
            )
        with self.assertRaises(ValueError):
            mask = np.ones(self.model.scores["num_docs"], dtype=np.float32)
            self.model.retrieve(
                self.queries[:2], k=5, show_progress=False,
                quantize=True, weight_mask=mask,
            )
        numpy_model = bm25s.BM25(backend="numpy")
        numpy_model.index(
            ([[1, 2], [2, 3]], {i: i for i in range(4)}), show_progress=False
        )
        with self.assertRaises(ValueError):
            numpy_model.retrieve([[1]], k=1, show_progress=False, quantize=True)
        with self.assertRaises(ValueError):
            self.model.retrieve(
                self.queries[:2],
                k=5,
                show_progress=False,
                quantize="adaptive",
                exact_ties=True,
            )
        with self.assertRaises(ValueError):
            bm25s.BM25(backend="numba", quantize="unknown")


if __name__ == "__main__":
    unittest.main()
