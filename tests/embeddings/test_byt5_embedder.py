"""Tests for ByT5SanskritEmbedder."""

import numpy as np
import pytest
import torch

from sanskrit_analyzer.embeddings.byt5_embedder import (
    _DEFAULT_D_MODEL,
    ByT5SanskritEmbedder,
    _masked_mean_pool,
)


class TestMaskedMeanPool:
    def test_all_tokens_attended_gives_plain_mean(self):
        hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
        mask = torch.tensor([[1, 1, 1]])
        pooled = _masked_mean_pool(hidden, mask)
        assert pooled.shape == (1, 2)
        torch.testing.assert_close(
            pooled, torch.tensor([[3.0, 4.0]]), rtol=1e-6, atol=1e-6
        )

    def test_masked_positions_excluded(self):
        hidden = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])
        mask = torch.tensor([[1, 1, 0]])
        pooled = _masked_mean_pool(hidden, mask)
        torch.testing.assert_close(
            pooled, torch.tensor([[2.0, 3.0]]), rtol=1e-6, atol=1e-6
        )

    def test_short_and_long_in_same_batch(self):
        hidden = torch.tensor([
            [[10.0, 10.0], [0.0, 0.0], [0.0, 0.0]],
            [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
        ])
        mask = torch.tensor([[1, 0, 0], [1, 1, 1]])
        pooled = _masked_mean_pool(hidden, mask)
        torch.testing.assert_close(
            pooled,
            torch.tensor([[10.0, 10.0], [2.0, 2.0]]),
            rtol=1e-6,
            atol=1e-6,
        )

    def test_empty_mask_does_not_divide_by_zero(self):
        hidden = torch.tensor([[[1.0, 2.0]]])
        mask = torch.tensor([[0]])
        pooled = _masked_mean_pool(hidden, mask)
        assert torch.isfinite(pooled).all()


class TestByT5SanskritEmbedderConstruction:
    def test_explicit_device_is_honored(self):
        embedder = ByT5SanskritEmbedder(
            model_name="google/byt5-small", device="cpu", lazy=True
        )
        assert embedder.device == "cpu"

    def test_auto_device_selects_available_backend(self):
        embedder = ByT5SanskritEmbedder(
            model_name="google/byt5-small", lazy=True
        )
        assert embedder.device in {"mps", "cuda", "cpu"}

    @pytest.mark.slow
    def test_embedding_dim_available_after_load(self):
        embedder = ByT5SanskritEmbedder(
            model_name="google/byt5-small", device="cpu"
        )
        # byt5-small has d_model=1472
        assert embedder.embedding_dim == 1472

    @pytest.mark.parametrize(
        "kwargs, expected_revision",
        [
            ({}, "c0d2ada54f3d19903149425aa888a203601423f8"),
            ({"model_name": "google/byt5-small"}, "main"),
            ({"model_name": "google/byt5-small", "revision": "abc"}, "abc"),
        ],
    )
    def test_default_revision_is_pinned(self, kwargs, expected_revision):
        embedder = ByT5SanskritEmbedder(lazy=True, **kwargs)
        assert embedder.revision == expected_revision

    @pytest.mark.parametrize(
        "model_name, expected_dim",
        [
            ("chronbmm/sanskrit5-multitask", 1472),
            ("google/byt5-small", 1472),
            ("google/byt5-base", 1536),
        ],
    )
    def test_embedding_dim_does_not_load_known_model(self, model_name, expected_dim):
        embedder = ByT5SanskritEmbedder(model_name=model_name, lazy=True)
        assert embedder.embedding_dim == expected_dim
        assert embedder.encode([]).shape == (0, expected_dim)
        assert embedder._model is None

    def test_encode_empty_does_not_load_model(self):
        """Empty input returns a (0, d) array without forcing a model load."""
        embedder = ByT5SanskritEmbedder(lazy=True)
        vectors = embedder.encode([])
        assert vectors.shape == (0, _DEFAULT_D_MODEL)
        assert vectors.dtype == np.float32
        # Model must still be unloaded — the fast path never touched it.
        assert embedder._model is None


class TestByT5SanskritEmbedderEncode:
    @pytest.fixture(scope="class")
    def embedder(self) -> ByT5SanskritEmbedder:
        return ByT5SanskritEmbedder(
            model_name="google/byt5-small", device="cpu"
        )

    @pytest.mark.slow
    def test_encode_returns_expected_shape(self, embedder):
        texts = ["रामो गच्छति", "सीता वनम् गता", "हनुमान् उड्डयते"]
        vectors = embedder.encode(texts)
        assert isinstance(vectors, np.ndarray)
        assert vectors.shape == (3, embedder.embedding_dim)

    @pytest.mark.slow
    def test_encode_different_inputs_produce_different_vectors(self, embedder):
        a, b = embedder.encode(["रामो गच्छति", "कोकिला कूजति"])
        cosine = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        assert cosine < 0.9999

    @pytest.mark.slow
    def test_encode_normalization(self, embedder):
        vectors = embedder.encode(["रामो गच्छति", "सीता वनम् गता"])
        norms = np.linalg.norm(vectors, axis=1)
        np.testing.assert_allclose(norms, np.ones(2), rtol=1e-4, atol=1e-4)

    def test_encode_empty_list_returns_empty_array(self):
        embedder = ByT5SanskritEmbedder(
            model_name="google/byt5-small", device="cpu", lazy=True
        )
        vectors = embedder.encode([])
        assert isinstance(vectors, np.ndarray)
        assert vectors.shape == (0, embedder.embedding_dim)

    @pytest.mark.slow
    def test_encode_no_nan_or_inf(self, embedder):
        vectors = embedder.encode(["रामो गच्छति"])
        assert np.isfinite(vectors).all()
