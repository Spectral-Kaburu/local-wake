"""Tests for lwake.features module, especially DTW score parity."""
import unittest
import numpy as np
import librosa
from unittest.mock import patch

from lwake.features import dtw_cosine_normalized_distance, extract_embedding_features


class RecordingEmbeddingSession:
    def __init__(self):
        self.embedding = np.arange(192, dtype=np.float32).reshape(1, 2, 1, 96)
        self.model_input = None

    def run(self, output_names, inputs):
        self.model_input = inputs["samples:0"]
        return [self.embedding]


class TestEmbeddingInputConversion(unittest.TestCase):
    def test_float32_input_reaches_model_without_a_copy(self):
        audio = np.linspace(-1.0, 1.0, 8, dtype=np.float32)
        session = RecordingEmbeddingSession()

        with patch('lwake.features._load_embedding_model', return_value=session):
            result = extract_embedding_features(y=audio)

        self.assertIs(session.model_input.base, audio)
        self.assertEqual(session.model_input.dtype, np.float32)
        np.testing.assert_array_equal(result, session.embedding[0, :, 0, :].T)

    def test_float64_input_is_converted_to_float32(self):
        audio = np.linspace(-1.0, 1.0, 8, dtype=np.float64)
        session = RecordingEmbeddingSession()

        with patch('lwake.features._load_embedding_model', return_value=session):
            result = extract_embedding_features(y=audio)

        self.assertIsNot(session.model_input.base, audio)
        self.assertFalse(np.shares_memory(session.model_input, audio))
        self.assertEqual(session.model_input.dtype, np.float32)
        np.testing.assert_array_equal(session.model_input[0], audio.astype(np.float32))
        np.testing.assert_array_equal(result, session.embedding[0, :, 0, :].T)


class TestDtwCosineNormalizedDistance(unittest.TestCase):
    """Test DTW cosine normalized distance matches librosa backtrack=True path."""

    def test_embedding_shaped_matrices(self):
        """Test with embedding-shaped matrices (96, T)."""
        np.random.seed(42)
        # Embedding dim 96, time frames ~50-100
        features1 = np.random.randn(96, 80).astype(np.float64)
        features2 = np.random.randn(96, 75).astype(np.float64)
        
        # Normalize columns to unit vectors for cosine metric
        features1 = features1 / (np.linalg.norm(features1, axis=0, keepdims=True) + 1e-12)
        features2 = features2 / (np.linalg.norm(features2, axis=0, keepdims=True) + 1e-12)
        
        # Our implementation (backtrack=False)
        dist_our = dtw_cosine_normalized_distance(features1, features2)
        
        # Librosa with backtrack=True (original behavior)
        result_backtrack = librosa.sequence.dtw(
            X=features1, Y=features2, metric='cosine', backtrack=True
        )
        cost_matrix_backtrack = result_backtrack[0]
        dist_backtrack = cost_matrix_backtrack[-1, -1] / (features1.shape[1] + features2.shape[1])
        
        # Should match within 1e-12 for finite valid alignments
        self.assertTrue(np.isfinite(dist_our))
        self.assertTrue(np.isfinite(dist_backtrack))
        self.assertLessEqual(abs(dist_our - dist_backtrack), 1e-12,
            f"Distance mismatch: our={dist_our:.17g}, backtrack={dist_backtrack:.17g}, diff={abs(dist_our - dist_backtrack):.3g}")

    def test_mfcc_shaped_matrices(self):
        """Test with MFCC-shaped matrices (13, T)."""
        np.random.seed(123)
        features1 = np.random.randn(13, 120).astype(np.float64)
        features2 = np.random.randn(13, 110).astype(np.float64)
        
        # Normalize columns
        features1 = features1 / (np.linalg.norm(features1, axis=0, keepdims=True) + 1e-12)
        features2 = features2 / (np.linalg.norm(features2, axis=0, keepdims=True) + 1e-12)
        
        dist_our = dtw_cosine_normalized_distance(features1, features2)
        
        result_backtrack = librosa.sequence.dtw(
            X=features1, Y=features2, metric='cosine', backtrack=True
        )
        cost_matrix_backtrack = result_backtrack[0]
        dist_backtrack = cost_matrix_backtrack[-1, -1] / (features1.shape[1] + features2.shape[1])
        
        self.assertTrue(np.isfinite(dist_our))
        self.assertTrue(np.isfinite(dist_backtrack))
        self.assertLessEqual(abs(dist_our - dist_backtrack), 1e-12,
            f"Distance mismatch: our={dist_our:.17g}, backtrack={dist_backtrack:.17g}, diff={abs(dist_our - dist_backtrack):.3g}")

    def test_identical_sequences(self):
        """Test with identical sequences (distance should be 0)."""
        np.random.seed(999)
        features = np.random.randn(96, 50).astype(np.float64)
        features = features / (np.linalg.norm(features, axis=0, keepdims=True) + 1e-12)
        
        dist = dtw_cosine_normalized_distance(features, features)
        self.assertTrue(np.isfinite(dist))
        self.assertLessEqual(dist, 1e-12, f"Identical sequences should have distance ~0, got {dist}")

    def test_hand_calculated_case(self):
        """Test against a hand-calculated small case with non-zero vectors."""
        # Two 2-frame sequences with known cosine distances
        # Frame 0: [1, 0.1] and [0.1, 1] -> cosine distance ~ 0.98
        # Frame 1: [1, 0] and [1, 0] -> cosine distance = 0
        # Avoid zero vectors which cause NaN in cosine distance
        features1 = np.array([[1.0, 1.0], [0.1, 0.0]], dtype=np.float64).T  # (2, 2)
        features2 = np.array([[0.1, 1.0], [1.0, 0.0]], dtype=np.float64).T  # (2, 2)
        
        # Normalize columns
        features1 = features1 / (np.linalg.norm(features1, axis=0, keepdims=True) + 1e-12)
        features2 = features2 / (np.linalg.norm(features2, axis=0, keepdims=True) + 1e-12)
        
        dist = dtw_cosine_normalized_distance(features1, features2)
        
        # Result should be finite and match backtrack=True
        result_backtrack = librosa.sequence.dtw(
            X=features1, Y=features2, metric='cosine', backtrack=True
        )
        cost_matrix_backtrack = result_backtrack[0]
        dist_backtrack = cost_matrix_backtrack[-1, -1] / (features1.shape[1] + features2.shape[1])
        
        self.assertTrue(np.isfinite(dist))
        self.assertLessEqual(abs(dist - dist_backtrack), 1e-12,
            f"Hand-calculated case mismatch: our={dist:.17g}, backtrack={dist_backtrack:.17g}")


if __name__ == "__main__":
    unittest.main()