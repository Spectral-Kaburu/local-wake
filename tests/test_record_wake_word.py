import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from record_wake_word import SampleRecorder, _minority_outliers

class StereoRecordingTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.audio = np.column_stack(
            (np.ones(12400, dtype=np.float32), -np.ones(12400, dtype=np.float32))
        )

    def write_stereo_wav(self, path):
        sf.write(path, self.audio, samplerate=16000, subtype="FLOAT")

    def test_add_sample_downmixes_stereo_without_interleaving_channels(self):
        path = Path(self.temp_dir.name) / "stereo.wav"
        self.write_stereo_wav(path)
        captured = {}

        def capture_features(y):
            captured["audio"] = y.copy()
            return np.zeros(1, dtype=np.float32)

        recorder = SampleRecorder(self.temp_dir.name, 0.25, 1.0, False)
        with patch("lwake.features.extract_embedding_features", side_effect=capture_features):
            recorder.add_sample(str(path))

        self.assertEqual(captured["audio"].shape, (12400,))
        np.testing.assert_array_equal(captured["audio"], 0)

    def test_capture_downmixes_stereo_before_vad_and_padding(self):
        def record_stereo(path, **kwargs):
            self.write_stereo_wav(path)

        recorder = SampleRecorder(self.temp_dir.name, 0.25, 1.0, True)
        with (
            patch("record_wake_word.record_audio", side_effect=record_stereo),
            patch("lwake.vad_onnx.trim_silence_with_vad", side_effect=lambda audio: audio),
        ):
            path = recorder._capture()

        audio, samplerate = sf.read(path, always_2d=True)
        self.assertEqual(samplerate, 16000)
        self.assertEqual(audio.shape, (12400, 1))
        np.testing.assert_array_equal(audio, 0)


class MinorityOutliersTest(unittest.TestCase):
    def test_zero_mad_flags_sample_above_two_identical_cohort_members(self):
        rows = [
            [0, 0, 1],
            [0, 0, 1],
            [1, 1, 0],
        ]

        self.assertEqual(_minority_outliers(rows), [2])

    def test_zero_mad_flags_one_sample_above_four_identical_cohort_members(self):
        rows = [
            [0, 3, 3, 3, 3],
            [3, 0, 1, 1, 1],
            [3, 1, 0, 1, 1],
            [3, 1, 1, 0, 1],
            [3, 1, 1, 1, 0],
        ]

        self.assertEqual(_minority_outliers(rows), [0])

    def test_homogeneous_cohort_has_no_outliers(self):
        rows = [
            [0, 1, 1],
            [1, 0, 1],
            [1, 1, 0],
        ]

        self.assertEqual(_minority_outliers(rows), [])

    def test_nonzero_mad_keeps_existing_robust_z_behavior(self):
        rows = [
            [0, 10, 10, 10],
            [10, 0, 1, 2],
            [10, 1, 0, 1],
            [10, 2, 1, 0],
        ]

        self.assertEqual(_minority_outliers(rows), [0])


if __name__ == "__main__":
    unittest.main()
