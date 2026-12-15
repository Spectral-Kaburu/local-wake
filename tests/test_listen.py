"""Tests for lwake.listen module using deterministic fake stream and stubs."""
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from unittest.mock import patch, MagicMock

# Import the listen function
from lwake.listen import listen


class EndOfAudio(Exception):
    """Raised by fake stream when exhausted."""
    pass


class FakeStream:
    """Fake audio stream yielding mono chunks shaped (samples, 1).
    
    Compatible with sounddevice.InputStream API: has read(chunk_samples) method
    returning (data, overflowed) where data is shaped (samples, channels).
    """

    def __init__(self, audio: np.ndarray, chunk_samples: int, sample_rate: int = 16000):
        self.audio = audio.astype(np.float32)
        self.chunk_samples = chunk_samples
        self.sample_rate = sample_rate
        self.pos = 0
        self.samplerate = sample_rate

    def read(self, num_samples):
        """Read num_samples from stream, return (data, overflowed)."""
        if self.pos >= len(self.audio):
            raise EndOfAudio()
        end = min(self.pos + num_samples, len(self.audio))
        chunk = self.audio[self.pos:end]
        self.pos = end
        # Return shaped (samples, 1) for mono
        return chunk.reshape(-1, 1), False

    def __iter__(self):
        while self.pos < len(self.audio):
            end = min(self.pos + self.chunk_samples, len(self.audio))
            chunk = self.audio[self.pos:end]
            self.pos = end
            yield chunk.reshape(-1, 1)
        raise EndOfAudio()


class RejectingStream:
    """Bounded stream that fails immediately if configuration reaches read()."""

    def __init__(self, sample_rate=16000):
        self.samplerate = sample_rate

    def read(self, num_samples):
        raise AssertionError("stream.read() reached before configuration validation")


class TestListenConfiguration(unittest.TestCase):
    def assert_rejected_before_streaming(self, *, buffer_size=2.0, slide_size=0.25,
                                         method="embedding", expected_message):
        stream = RejectingStream()
        with patch('lwake.listen.load_support_set') as mock_load:
            mock_load.return_value = [("ref.wav", np.ones((96, 50)))]
            with self.assertRaises(ValueError) as cm:
                listen(
                    support_folder="dummy",
                    threshold=0.175,
                    method=method,
                    buffer_size=buffer_size,
                    slide_size=slide_size,
                    stream=stream,
                )

        self.assertEqual(str(cm.exception), expected_message)
        mock_load.assert_not_called()

    def test_zero_slide_raises_before_support_loading_or_read(self):
        self.assert_rejected_before_streaming(
            slide_size=0.0,
            expected_message="slide_size must produce at least 1 sample at 16000 Hz",
        )

    def test_tiny_positive_slide_raises_before_support_loading_or_read(self):
        self.assert_rejected_before_streaming(
            slide_size=0.5 / 16000,
            expected_message="slide_size must produce at least 1 sample at 16000 Hz",
        )

    def test_zero_or_negative_buffer_raises_before_support_loading_or_read(self):
        for buffer_size in (0.0, -1.0):
            with self.subTest(buffer_size=buffer_size):
                self.assert_rejected_before_streaming(
                    buffer_size=buffer_size,
                    expected_message="buffer_size must produce at least 1 sample at 16000 Hz",
                )

    def test_embedding_buffer_below_model_minimum_raises_clear_error(self):
        for method in ("embedding", "other-embedding-method"):
            with self.subTest(method=method):
                self.assert_rejected_before_streaming(
                    method=method,
                    buffer_size=12399 / 16000,
                    expected_message=(
                        "buffer_size must produce at least 12400 samples for embedding "
                        "features at 16000 Hz (got 12399)"
                    ),
                )

    def test_internal_stream_uses_16000_hz_for_early_validation(self):
        with patch('lwake.listen.sd.InputStream') as mock_stream, \
                patch('lwake.listen.load_support_set') as mock_load:
            with self.assertRaises(ValueError) as cm:
                listen(
                    support_folder="dummy",
                    threshold=0.175,
                    slide_size=0.5 / 16000,
                    stream=None,
                )

        self.assertEqual(
            str(cm.exception),
            "slide_size must produce at least 1 sample at 16000 Hz",
        )
        mock_stream.assert_not_called()
        mock_load.assert_not_called()


class TestEmptySupportSet(unittest.TestCase):
    def test_empty_folder_raises_before_stream_or_vad_work(self):
        with tempfile.TemporaryDirectory() as support_folder:
            with patch('lwake.listen.nullcontext') as mock_stream_context, \
                    patch('lwake.vad.load_vad_model') as mock_load_vad, \
                    patch('lwake.features.extract_embedding_features') as mock_extract:
                with self.assertRaises(ValueError) as cm:
                    listen(
                        support_folder=support_folder,
                        threshold=0.175,
                        stream=RejectingStream(),
                    )

        self.assertEqual(
            str(cm.exception),
            f"No valid wake word files found in support folder: {support_folder}",
        )
        mock_stream_context.assert_not_called()
        mock_load_vad.assert_not_called()
        mock_extract.assert_not_called()

    def test_real_cli_path_exits_nonzero_without_microphone_or_model_work(self):
        script = """
import sys
from unittest.mock import patch
from lwake.cli import main

sys.argv = ["lwake", "listen", sys.argv[1], "0.175"]
with patch("sounddevice.InputStream", side_effect=AssertionError("microphone opened")), \
        patch("lwake.vad.load_vad_model", side_effect=AssertionError("VAD model loaded")), \
        patch("lwake.features.extract_embedding_features", side_effect=AssertionError("embedding model used")):
    main()
"""
        with tempfile.TemporaryDirectory() as support_folder:
            result = subprocess.run(
                [sys.executable, "-c", script, support_folder],
                capture_output=True,
                text=True,
                timeout=10,
            )

        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("No valid wake word files found in support folder", result.stderr)
        self.assertIn(support_folder, result.stderr)
        self.assertNotIn("microphone opened", result.stderr)
        self.assertNotIn("VAD model loaded", result.stderr)
        self.assertNotIn("embedding model used", result.stderr)


class TestUseVadDefault(unittest.TestCase):
    def test_omitted_use_vad_loads_vad_and_skips_feature_extraction_without_speech(self):
        stream = FakeStream(np.ones(16000, dtype=np.float32), 4000)
        events = []
        with patch('lwake.listen.load_support_set') as mock_load, \
                patch('lwake.vad.load_vad_model') as mock_load_vad, \
                patch('lwake.vad.has_speech') as mock_has_speech, \
                patch('lwake.features.extract_embedding_features') as mock_extract, \
                patch('lwake.features.dtw_cosine_normalized_distance') as mock_dtw:
            mock_load.return_value = [("ref.wav", np.ones((96, 50)))]
            mock_load_vad.return_value = MagicMock()
            mock_has_speech.return_value = False
            mock_extract.return_value = np.ones((96, 50))
            mock_dtw.return_value = 1.0

            try:
                listen(
                    support_folder="dummy",
                    threshold=0.175,
                    buffer_size=1.0,
                    slide_size=0.25,
                    callback=lambda detection, stream: events.append(detection),
                    stream=stream,
                )
            except EndOfAudio:
                pass

        mock_load_vad.assert_called_once_with()
        mock_has_speech.assert_called_once()
        mock_extract.assert_not_called()
        self.assertEqual(events, [])

    def test_explicit_use_vad_false_still_bypasses_vad(self):
        stream = FakeStream(np.ones(16000, dtype=np.float32), 4000)
        with patch('lwake.listen.load_support_set') as mock_load, \
                patch('lwake.vad.load_vad_model') as mock_load_vad, \
                patch('lwake.vad.has_speech') as mock_has_speech, \
                patch('lwake.features.extract_embedding_features') as mock_extract, \
                patch('lwake.features.dtw_cosine_normalized_distance') as mock_dtw:
            mock_load.return_value = [("ref.wav", np.ones((96, 50)))]
            mock_extract.return_value = np.ones((96, 50))
            mock_dtw.return_value = 1.0

            try:
                listen(
                    support_folder="dummy",
                    threshold=0.175,
                    buffer_size=1.0,
                    slide_size=0.25,
                    use_vad=False,
                    callback=lambda detection, stream: None,
                    stream=stream,
                )
            except EndOfAudio:
                pass

        mock_load_vad.assert_not_called()
        mock_has_speech.assert_not_called()
        mock_extract.assert_called_once()


class TestListenGuards(unittest.TestCase):
    """Test the false-alarm guards in listen function."""

    def setUp(self):
        """Set up common test fixtures."""
        self.sample_rate = 16000
        self.buffer_size = 1.0  # 1 second
        self.slide_size = 0.25  # 250ms
        self.threshold = 0.175
        self.buffer_size_samples = int(self.buffer_size * self.sample_rate)
        self.slide_size_samples = int(self.slide_size * self.sample_rate)
        
        # Create reference features (3 references, embedding-shaped: 96 x ~50)
        np.random.seed(42)
        self.ref_features = []
        for i in range(3):
            feat = np.random.randn(96, 50).astype(np.float64)
            feat = feat / (np.linalg.norm(feat, axis=0, keepdims=True) + 1e-12)
            self.ref_features.append((f"ref_{i}.wav", feat))
        
        # Pre-fill one reference below threshold
        self.ref_features[0] = ("match.wav", self.ref_features[0][1])
        
        self.events = []
        self.score_call_count = 0
        self.event_score_positions = []

    def callback(self, detection, stream):
        self.events.append(detection)
        self.event_score_positions.append(self.score_call_count)

    def make_stream(self, audio):
        return FakeStream(audio, self.slide_size_samples, self.sample_rate)

    def run_listen(self, stream_audio, confirm_windows=1, use_vad=False, 
                   mock_distance=None, mock_has_speech=None, support_set=None):
        """Run listen with mocked DTW and VAD."""
        self.events = []
        self.score_call_count = 0
        self.event_score_positions = []
        
        with patch('lwake.listen.load_support_set') as mock_load, \
             patch('lwake.features.extract_embedding_features') as mock_extract, \
             patch('lwake.features.dtw_cosine_normalized_distance') as mock_dtw:
            
            mock_load.return_value = self.ref_features if support_set is None else support_set
            mock_extract.return_value = np.random.randn(96, 50).astype(np.float64)

            def score(features, ref_features):
                self.score_call_count += 1
                if mock_distance is not None:
                    return mock_distance(features, ref_features)
                return 1.0  # Above threshold by default

            mock_dtw.side_effect = score
            
            if use_vad:
                with patch('lwake.vad.load_vad_model') as mock_load_vad, \
                     patch('lwake.vad.has_speech') as mock_vad:
                    
                    mock_load_vad.return_value = MagicMock()  # Dummy VAD model
                    
                    if mock_has_speech is not None:
                        mock_vad.side_effect = mock_has_speech
                    else:
                        mock_vad.return_value = True
                    
                    stream = self.make_stream(stream_audio)
                    try:
                        listen(
                            support_folder="dummy",
                            threshold=self.threshold,
                            buffer_size=self.buffer_size,
                            slide_size=self.slide_size,
                            confirm_windows=confirm_windows,
                            use_vad=use_vad,
                            callback=self.callback,
                            stream=stream,
                        )
                    except EndOfAudio:
                        pass
            else:
                stream = self.make_stream(stream_audio)
                try:
                    listen(
                        support_folder="dummy",
                        threshold=self.threshold,
                        buffer_size=self.buffer_size,
                        slide_size=self.slide_size,
                        confirm_windows=confirm_windows,
                        use_vad=use_vad,
                        callback=self.callback,
                        stream=stream,
                    )
                except EndOfAudio:
                    pass
        
        return self.events

    def test_no_score_on_partial_buffer(self):
        """Test that partially zero-filled first buffer emits nothing."""
        # Audio shorter than one buffer (1 second = 16000 samples)
        short_audio = np.zeros(int(0.5 * self.sample_rate), dtype=np.float32)  # 0.5s
        
        events = self.run_listen(short_audio, confirm_windows=1, use_vad=False)
        self.assertEqual(len(events), 0, "Should not emit on partial buffer")

    def test_emits_on_full_buffer(self):
        """Test that a full real buffer with match emits an event."""
        full_audio = np.ones(int(1.5 * self.sample_rate), dtype=np.float32)  # 1.5s
        
        def mock_distance(features, ref_features):
            # Return low distance for first call (match)
            return 0.10
        
        events = self.run_listen(full_audio, confirm_windows=1, use_vad=False, 
                                 mock_distance=mock_distance)
        self.assertEqual(len(events), 1, "Should emit one event on full buffer match")

    def test_no_duplicate_after_detection(self):
        """Test that zero-filled refill after detection emits nothing."""
        # Audio: 1.5s (first buffer fills, second is zeros)
        audio = np.concatenate([
            np.ones(int(1.0 * self.sample_rate), dtype=np.float32),  # 1s real
            np.zeros(int(1.0 * self.sample_rate), dtype=np.float32),  # 1s zeros
        ])
        
        call_count = [0]
        def mock_distance(features, ref_features):
            call_count[0] += 1
            if call_count[0] == 1:
                return 0.10  # First buffer: match
            return 1.0  # Subsequent: no match
        
        events = self.run_listen(audio, confirm_windows=1, use_vad=False,
                                 mock_distance=mock_distance)
        self.assertEqual(len(events), 1, "Should not emit duplicate from zero refill")

    def test_oversized_chunk(self):
        """Test that chunk larger than buffer is handled correctly."""
        # Oversized chunk (larger than buffer)
        oversized = np.ones(int(2.0 * self.sample_rate), dtype=np.float32)  # 2s
        
        call_count = [0]
        def mock_distance(features, ref_features):
            call_count[0] += 1
            # Only return match when buffer has exactly the newest samples
            if call_count[0] == 1:
                return 0.10
            return 1.0
        
        events = self.run_listen(oversized, confirm_windows=1, use_vad=False,
                                 mock_distance=mock_distance)
        self.assertEqual(len(events), 1, "Should emit one event for oversized chunk")

    def test_empty_terminal_chunk(self):
        """Test that one real match followed by empty terminal chunk emits exactly one."""
        # 1s real + 0.25s zeros + 0s (empty terminal)
        audio = np.concatenate([
            np.ones(int(1.0 * self.sample_rate), dtype=np.float32),
            np.zeros(int(0.25 * self.sample_rate), dtype=np.float32),
        ])
        
        call_count = [0]
        def mock_distance(features, ref_features):
            call_count[0] += 1
            if call_count[0] == 1:
                return 0.10
            return 1.0
        
        events = self.run_listen(audio, confirm_windows=1, use_vad=False,
                                 mock_distance=mock_distance)
        self.assertEqual(len(events), 1, "Should emit exactly one event")

    def test_confirm_windows_one_emits(self):
        """Test confirm_windows=1 emits on single match."""
        audio = np.ones(int(1.5 * self.sample_rate), dtype=np.float32)
        
        def mock_distance(features, ref_features):
            return 0.10
        
        events = self.run_listen(audio, confirm_windows=1, use_vad=False,
                                 mock_distance=mock_distance)
        self.assertEqual(len(events), 1, "confirm_windows=1 should emit on single match")

    def test_confirm_windows_two_does_not_emit_on_first_match(self):
        """Test one full matching window is insufficient when confirmation requires two."""
        audio = np.ones(self.buffer_size_samples, dtype=np.float32)

        events = self.run_listen(
            audio,
            confirm_windows=2,
            mock_distance=lambda features, ref_features: 0.10,
            support_set=self.ref_features[:1],
        )

        self.assertEqual(events, [])
        self.assertEqual(self.score_call_count, 1)

    def test_confirm_windows_two_requires_consecutive(self):
        """Test confirm_windows=2 emits only on the second consecutive match."""
        # Full windows occur at 1.0s and 1.25s.
        audio = np.ones(int(1.25 * self.sample_rate), dtype=np.float32)

        events = self.run_listen(
            audio,
            confirm_windows=2,
            mock_distance=lambda features, ref_features: 0.10,
            support_set=self.ref_features[:1],
        )

        self.assertEqual(len(events), 1, "Should emit after 2 consecutive matches")
        self.assertEqual(self.score_call_count, 2)
        self.assertEqual(self.event_score_positions, [2])

    def test_confirm_windows_two_reset_on_mismatch(self):
        """Test confirm_windows=2 resets consecutive counter on mismatch."""
        # Four full windows: match, mismatch, match, match.
        audio = np.ones(int(1.75 * self.sample_rate), dtype=np.float32)
        distances = iter([0.10, 1.0, 0.10, 0.10])

        events = self.run_listen(
            audio,
            confirm_windows=2,
            mock_distance=lambda features, ref_features: next(distances),
            support_set=self.ref_features[:1],
        )

        self.assertEqual(len(events), 1, "Should emit only after the final two matches")
        self.assertEqual(self.score_call_count, 4)
        self.assertEqual(self.event_score_positions, [4])

    def test_confirm_windows_zero_raises(self):
        """Test confirm_windows=0 raises ValueError."""
        audio = np.ones(int(1.0 * self.sample_rate), dtype=np.float32)
        
        with self.assertRaises(ValueError) as cm:
            stream = self.make_stream(audio)
            try:
                listen(
                    support_folder="dummy",
                    threshold=self.threshold,
                    buffer_size=self.buffer_size,
                    slide_size=self.slide_size,
                    confirm_windows=0,
                    use_vad=False,
                    callback=self.callback,
                    stream=stream,
                )
            except EndOfAudio:
                pass
        
        self.assertIn("confirm_windows must be at least 1", str(cm.exception))

    def test_vad_gate_blocks_no_speech(self):
        """Test VAD gate blocks detection when no speech."""
        audio = np.ones(int(1.5 * self.sample_rate), dtype=np.float32)
        
        def mock_distance(features, ref_features):
            return 0.10  # Would match
        
        # VAD returns False (no speech)
        events = self.run_listen(audio, confirm_windows=1, use_vad=True,
                                 mock_distance=mock_distance,
                                 mock_has_speech=lambda *args, **kwargs: False)
        self.assertEqual(len(events), 0, "VAD gate should block when no speech")

    def test_vad_gate_allows_speech(self):
        """Test VAD gate allows detection when speech present."""
        audio = np.ones(int(1.5 * self.sample_rate), dtype=np.float32)
        
        def mock_distance(features, ref_features):
            return 0.10
        
        # VAD returns True (speech)
        events = self.run_listen(audio, confirm_windows=1, use_vad=True,
                                 mock_distance=mock_distance,
                                 mock_has_speech=lambda *args, **kwargs: True)
        self.assertEqual(len(events), 1, "VAD gate should allow when speech present")

    def test_vad_gate_resets_consecutive(self):
        """Test VAD gate resets consecutive counter on no-speech window."""
        # Four full windows: speech+match, no-speech, speech+match, speech+match.
        audio = np.ones(int(1.75 * self.sample_rate), dtype=np.float32)
        speech = iter([True, False, True, True])

        events = self.run_listen(
            audio,
            confirm_windows=2,
            use_vad=True,
            mock_distance=lambda features, ref_features: 0.10,
            mock_has_speech=lambda *args, **kwargs: next(speech),
            support_set=self.ref_features[:1],
        )

        self.assertEqual(len(events), 1, "Should emit after 2 consecutive speech+match")
        self.assertEqual(self.score_call_count, 3)
        self.assertEqual(self.event_score_positions, [3])


if __name__ == "__main__":
    unittest.main()