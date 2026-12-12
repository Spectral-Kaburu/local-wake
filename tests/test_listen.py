"""Tests for lwake.listen module using deterministic fake stream and stubs."""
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

    def callback(self, detection, stream):
        self.events.append(detection)

    def make_stream(self, audio):
        return FakeStream(audio, self.slide_size_samples, self.sample_rate)

    def run_listen(self, stream_audio, confirm_windows=1, use_vad=False, 
                   mock_distance=None, mock_has_speech=None):
        """Run listen with mocked DTW and VAD."""
        self.events = []
        
        with patch('lwake.listen.load_support_set') as mock_load, \
             patch('lwake.features.extract_embedding_features') as mock_extract, \
             patch('lwake.features.dtw_cosine_normalized_distance') as mock_dtw:
            
            mock_load.return_value = self.ref_features
            mock_extract.return_value = np.random.randn(96, 50).astype(np.float64)
            
            if mock_distance is not None:
                mock_dtw.side_effect = mock_distance
            else:
                mock_dtw.return_value = 1.0  # Above threshold by default
            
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

    def test_confirm_windows_two_requires_consecutive(self):
        """Test confirm_windows=2 requires two consecutive matches."""
        # Need enough audio for 2 full buffers: 1.0s + 0.25s = 1.25s minimum
        # But each buffer needs to be full, so: 1s + 0.25s slide = 1.25s for second buffer
        audio = np.ones(int(1.5 * self.sample_rate), dtype=np.float32)
        
        # Sequence: match, match, no-match
        call_count = [0]
        def mock_distance(features, ref_features):
            call_count[0] += 1
            if call_count[0] <= 2:
                return 0.10  # First two: match
            return 1.0  # Third: no match
        
        events = self.run_listen(audio, confirm_windows=2, use_vad=False,
                                 mock_distance=mock_distance)
        self.assertEqual(len(events), 1, "Should emit after 2 consecutive matches")

    def test_confirm_windows_two_reset_on_mismatch(self):
        """Test confirm_windows=2 resets on mismatch."""
        # Need 3 full buffers: 1s + 2*0.25s = 1.5s
        audio = np.ones(int(1.75 * self.sample_rate), dtype=np.float32)
        
        # Sequence: match, no-match, match, match
        call_count = [0]
        def mock_distance(features, ref_features):
            call_count[0] += 1
            seq = [0.10, 1.0, 0.10, 0.10]  # match, no-match, match, match
            return seq[min(call_count[0] - 1, len(seq) - 1)]
        
        events = self.run_listen(audio, confirm_windows=2, use_vad=False,
                                 mock_distance=mock_distance)
        self.assertEqual(len(events), 1, "Should emit only after 2 consecutive matches at end")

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
        # Need 3 full buffers: 1s + 2*0.25s = 1.5s
        audio = np.ones(int(1.75 * self.sample_rate), dtype=np.float32)
        
        call_count = [0]
        def mock_distance(features, ref_features):
            call_count[0] += 1
            return 0.10  # All match
        
        # VAD: speech, no-speech, speech, speech
        vad_calls = [0]
        def mock_has_speech(*args, **kwargs):
            vad_calls[0] += 1
            seq = [True, False, True, True]
            return seq[min(vad_calls[0] - 1, len(seq) - 1)]
        
        events = self.run_listen(audio, confirm_windows=2, use_vad=True,
                                 mock_distance=mock_distance,
                                 mock_has_speech=mock_has_speech)
        self.assertEqual(len(events), 1, "Should emit after 2 consecutive speech+match")


if __name__ == "__main__":
    unittest.main()