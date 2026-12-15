import unittest
from unittest.mock import patch

import numpy as np

from lwake import vad_onnx


class RecordingSession:
    def __init__(self):
        self.windows = []

    def run(self, _outputs, inputs):
        self.windows.append(inputs["input"].copy())
        batch = inputs["input"].shape[0]
        return (
            np.array([[0.75]], dtype=np.float32),
            np.zeros((batch, 1, 128), dtype=np.float32),
            np.zeros((batch, 1, 128), dtype=np.float32),
        )


class FakeTimestampModel:
    def __init__(self, probs):
        self.probs = probs
        self.reset_count = 0

    def reset_states(self):
        self.reset_count += 1

    def speech_probs(self, _audio):
        return np.asarray(self.probs, dtype=np.float32)


class TestVADOnnx(unittest.TestCase):
    def test_speech_probs_rolls_context_and_advances_by_512_samples(self):
        model = vad_onnx.VADModel.__new__(vad_onnx.VADModel)
        model.session = RecordingSession()
        model.reset_states()
        audio = np.arange(1, 1026, dtype=np.float32)

        probs = model.speech_probs(audio)

        np.testing.assert_array_equal(probs, [0.75, 0.75, 0.75])
        expected = [
            np.concatenate((np.zeros(64, dtype=np.float32), audio[:512])),
            audio[448:1024],
            np.concatenate((audio[960:], np.zeros(511, dtype=np.float32))),
        ]
        self.assertEqual(len(model.session.windows), 3)
        for actual, wanted in zip(model.session.windows, expected):
            np.testing.assert_array_equal(actual[0], wanted)

        model.reset_states()
        model.speech_probs(audio[:512])
        np.testing.assert_array_equal(
            model.session.windows[-1][0], expected[0]
        )

    def test_timestamps_use_512_sample_window_positions(self):
        model = FakeTimestampModel([0.0, 0.9, 0.9, 0.0, 0.0])
        with patch.object(vad_onnx, "load_vad_model", return_value=model):
            speeches = vad_onnx.get_speech_timestamps(
                np.zeros(2048, dtype=np.float32),
                min_speech_duration_ms=0,
                min_silence_duration_ms=0,
                speech_pad_ms=0,
            )

        self.assertEqual(speeches, [{"start": 512, "end": 1536}])
        self.assertEqual(model.reset_count, 1)

    def test_max_speech_duration_uses_512_sample_stride(self):
        model = FakeTimestampModel([0.9] * 5)
        with patch.object(vad_onnx, "load_vad_model", return_value=model):
            speeches = vad_onnx.get_speech_timestamps(
                np.zeros(2560, dtype=np.float32),
                max_speech_duration_s=0.1,
                min_speech_duration_ms=0,
                min_silence_duration_ms=0,
                speech_pad_ms=0,
            )

        self.assertEqual(speeches[0], {"start": 0, "end": 1536})


if __name__ == "__main__":
    unittest.main()
