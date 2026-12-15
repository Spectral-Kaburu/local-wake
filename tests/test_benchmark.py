import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings
from unittest.mock import patch

import numpy as np
from sklearn.metrics import auc, roc_curve

import benchmark.benchmark as benchmark
from benchmark.benchmark import (
    add_background_noise,
    evaluate_accuracy_from_distances,
    find_optimal_threshold,
)


class BenchmarkThresholdTest(unittest.TestCase):
    def test_optimal_threshold_matches_roc_at_positive_and_negative_equality(self):
        distances = np.array([0.10, 0.10, 0.30, 0.40])
        labels = np.array([1, 0, 0, 0])

        threshold, roc_auc = find_optimal_threshold(distances, labels)

        fpr, tpr, thresholds = roc_curve(labels, -distances)
        optimal_idx = np.argmax(tpr - fpr)
        self.assertEqual(tpr[optimal_idx], 1.0)
        self.assertEqual(fpr[optimal_idx], 1.0 / 3.0)
        self.assertEqual(threshold, np.nextafter(-thresholds[optimal_idx], np.inf))

        results = evaluate_accuracy_from_distances(
            {
                "keyword": {
                    "speaker": {
                        "same_pos": [0.10],
                        "cross_pos": [],
                        "neg": [0.10, 0.30, 0.40],
                    }
                }
            },
            threshold,
        )["keyword"]["speaker"]

        self.assertEqual(results["positive_correct"], 1)
        self.assertEqual(results["positive_samples"], 1)
        self.assertEqual(results["negative_correct"], 2)
        self.assertEqual(results["negative_samples"], 3)
        self.assertEqual(roc_auc, auc(fpr, tpr))
        self.assertEqual(roc_auc, 5.0 / 6.0)

    def test_silent_audio_remains_exactly_silent(self):
        audio = np.zeros(16_000, dtype=np.float32)

        with patch("benchmark.benchmark.generate_noise", return_value=np.ones(len(audio))):
            noisy = add_background_noise(audio, noise_level=0.25)

        np.testing.assert_array_equal(noisy, audio)
        self.assertEqual(noisy.shape, audio.shape)

    def test_added_noise_rms_matches_float_audio_rms(self):
        audio = np.linspace(-1.0, 1.0, 16_000, dtype=np.float64)
        generated_noise = np.linspace(-1.0, 1.0, len(audio), dtype=np.float64)

        with patch("benchmark.benchmark.generate_noise", return_value=generated_noise):
            noisy = add_background_noise(audio, noise_level=0.25)

        audio_rms = np.sqrt(np.mean(audio.astype(np.float64) ** 2))
        added_noise_rms = np.sqrt(np.mean((noisy - audio) ** 2))
        np.testing.assert_allclose(added_noise_rms, audio_rms * 0.25, rtol=1e-12)
        self.assertEqual(noisy.shape, audio.shape)

    def test_int16_audio_rms_does_not_overflow_when_squared(self):
        audio = np.full(16_000, 30_000, dtype=np.int16)
        generated_noise = np.ones(len(audio))

        with patch("benchmark.benchmark.generate_noise", return_value=generated_noise):
            noisy = add_background_noise(audio, noise_level=0.25)

        added_noise_rms = np.sqrt(np.mean((noisy - audio) ** 2))
        np.testing.assert_allclose(added_noise_rms, 7_500.0, rtol=1e-12)
        self.assertEqual(noisy.shape, audio.shape)

    def test_accuracy_retains_strict_detector_operators_away_from_boundary(self):
        results = evaluate_accuracy_from_distances(
            {
                "keyword": {
                    "speaker": {
                        "same_pos": [0.10, 0.20],
                        "cross_pos": [],
                        "neg": [0.30, 0.40],
                    }
                }
            },
            0.25,
        )["keyword"]["speaker"]

        self.assertEqual(results["positive_correct"], 2)
        self.assertEqual(results["negative_correct"], 2)


class MissingDatasetPathTest(unittest.TestCase):
    def test_documented_module_command_reports_missing_path_without_traceback(self):
        repo_root = Path(benchmark.__file__).resolve().parent.parent
        env = os.environ.copy()
        env["PYTHONPATH"] = str(repo_root)
        with tempfile.TemporaryDirectory() as temp_dir:
            result = subprocess.run(
                [sys.executable, "-m", "benchmark.benchmark"],
                cwd=temp_dir,
                env=env,
                text=True,
                capture_output=True,
                timeout=30,
                check=False,
            )

        self.assertEqual(result.returncode, 1)
        self.assertEqual(
            result.stderr.strip(),
            f"Dataset path not found: {benchmark.DATASET_PATH}",
        )
        self.assertNotIn("Traceback", result.stderr)

    def test_missing_path_exits_before_augmentation_export_or_loading(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_path = str(Path(temp_dir) / "missing_dataset")
            with patch.multiple(
                benchmark,
                DATASET_PATH=missing_path,
                ENABLE_AUGMENTATION=True,
            ), patch.object(
                benchmark,
                "export_augmented_audio",
                side_effect=AssertionError("augmentation export was reached"),
            ) as export, patch.object(
                benchmark,
                "load_and_preprocess_dataset",
                side_effect=AssertionError("dataset loading was reached"),
            ) as load:
                with patch("builtins.print"):
                    with self.assertRaises(SystemExit) as raised:
                        benchmark.main()

        self.assertEqual(
            str(raised.exception), f"Dataset path not found: {missing_path}"
        )
        export.assert_not_called()
        load.assert_not_called()

    def test_readme_documents_module_command_from_repo_root(self):
        readme = (Path(benchmark.__file__).parent / "README.md").read_text()
        self.assertIn("python -m benchmark.benchmark", readme)
        self.assertIn("repo root", readme)


class DatasetGuardTest(unittest.TestCase):
    @staticmethod
    def populated_keyword():
        return {
            "speaker": {
                "reference": {"reference.wav": object()},
                "positive": {},
            }
        }

    def assert_insufficient_keywords_exit_before_pipeline(self, features):
        with patch.multiple(benchmark, ENABLE_AUGMENTATION=False), patch.object(
            benchmark.Path, "is_dir", return_value=True
        ):
            with patch.object(
                benchmark, "load_and_preprocess_dataset", return_value=features
            ), patch.object(
                benchmark,
                "collect_all_distances",
                side_effect=AssertionError("distance collection was reached"),
            ) as collect, patch.object(
                benchmark, "find_optimal_threshold"
            ) as roc, patch.object(
                benchmark, "export_results_to_csv"
            ) as csv_export:
                with patch("builtins.print"):
                    with self.assertRaises(SystemExit) as raised:
                        benchmark.main()

        self.assertIn(benchmark.DATASET_PATH, str(raised.exception))
        self.assertIn("at least two keywords", str(raised.exception))
        self.assertIn("held-out positive", str(raised.exception))
        collect.assert_not_called()
        roc.assert_not_called()
        csv_export.assert_not_called()

    def test_empty_feature_map_exits_before_distance_collection(self):
        self.assert_insufficient_keywords_exit_before_pipeline({})

    def test_one_populated_keyword_exits_before_distance_collection(self):
        features = {
            "populated": self.populated_keyword(),
            "empty": {"speaker": {"reference": {}, "positive": {}}},
        }
        self.assert_insufficient_keywords_exit_before_pipeline(features)

    def test_two_reference_only_keywords_exit_without_any_positive(self):
        features = {
            "keyword_a": self.populated_keyword(),
            "keyword_b": self.populated_keyword(),
        }
        self.assert_insufficient_keywords_exit_before_pipeline(features)

    def test_two_populated_keywords_pass_guard_to_distance_collection(self):
        features = {
            "keyword_a": self.populated_keyword(),
            "keyword_b": self.populated_keyword(),
        }
        for keyword in features.values():
            keyword["speaker"]["positive"]["held_out.wav"] = object()
        with patch.multiple(benchmark, ENABLE_AUGMENTATION=False), patch.object(
            benchmark.Path, "is_dir", return_value=True
        ):
            with patch.object(
                benchmark, "load_and_preprocess_dataset", return_value=features
            ), patch.object(
                benchmark,
                "collect_all_distances",
                side_effect=RuntimeError("stopped after passing dataset guard"),
            ) as collect, patch.object(
                benchmark, "find_optimal_threshold"
            ) as roc, patch.object(
                benchmark, "export_results_to_csv"
            ) as csv_export:
                with patch("builtins.print"):
                    with self.assertRaisesRegex(
                        RuntimeError, "stopped after passing dataset guard"
                    ):
                        benchmark.main()

        collect.assert_called_once_with(features)
        roc.assert_not_called()
        csv_export.assert_not_called()

    def test_one_positive_keyword_and_one_negative_only_keyword_pass_guard(self):
        features = {
            "keyword_a": self.populated_keyword(),
            "keyword_b": self.populated_keyword(),
        }
        features["keyword_a"]["speaker"]["positive"]["held_out.wav"] = object()
        with patch.multiple(benchmark, ENABLE_AUGMENTATION=False), patch.object(
            benchmark.Path, "is_dir", return_value=True
        ):
            with patch.object(
                benchmark, "load_and_preprocess_dataset", return_value=features
            ), patch.object(
                benchmark,
                "collect_all_distances",
                side_effect=RuntimeError("stopped after passing dataset guard"),
            ) as collect, patch.object(
                benchmark, "find_optimal_threshold"
            ) as roc, patch.object(
                benchmark, "export_results_to_csv"
            ) as csv_export:
                with patch("builtins.print"):
                    with self.assertRaisesRegex(
                        RuntimeError, "stopped after passing dataset guard"
                    ):
                        benchmark.main()

        collect.assert_called_once_with(features)
        roc.assert_not_called()
        csv_export.assert_not_called()


class CrossSpeakerRocTest(unittest.TestCase):
    @staticmethod
    def speaker_data():
        return {
            "reference": {"reference.wav": np.array([1.0])},
            "positive": {"held_out.wav": np.array([0.5])},
        }

    def run_main(self, speakers_per_keyword):
        features = {
            keyword: {
                f"speaker_{index}": self.speaker_data()
                for index in range(speakers_per_keyword)
            }
            for keyword in ["keyword_a", "keyword_b"]
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            result_csv = Path(temp_dir) / "result.csv"
            with patch.multiple(
                benchmark,
                ENABLE_AUGMENTATION=False,
                RESULT_CSV=str(result_csv),
            ), patch.object(
                benchmark.Path, "is_dir", return_value=True
            ), patch.object(
                benchmark, "load_and_preprocess_dataset", return_value=features
            ), patch.object(
                benchmark, "dtw_cosine_normalized_distance", return_value=0.25
            ), patch.object(
                benchmark,
                "find_optimal_threshold",
                wraps=benchmark.find_optimal_threshold,
            ) as threshold_selector, patch("builtins.print") as print_mock:
                with warnings.catch_warnings(record=True) as caught_warnings:
                    warnings.simplefilter("always")
                    benchmark.main()
            csv_text = result_csv.read_text()

        output = "\n".join(str(call.args[0]) for call in print_mock.call_args_list)
        return threshold_selector, output, caught_warnings, csv_text

    def test_one_speaker_per_keyword_skips_only_cross_speaker_analysis(self):
        selector, output, caught_warnings, csv_text = self.run_main(1)

        self.assertEqual(selector.call_count, 1)
        self.assertIn(
            "Cross-speaker ROC analysis: N/A "
            "(cross positives require another speaker in the same keyword)",
            output,
        )
        self.assertNotIn("nan", output.lower())
        self.assertNotIn("-inf", output.lower())
        self.assertEqual(caught_warnings, [])
        self.assertEqual(csv_text.count("same-speaker"), 2)
        self.assertNotIn("cross-speaker", csv_text)

    def test_two_speakers_per_keyword_still_run_cross_speaker_analysis(self):
        selector, output, caught_warnings, csv_text = self.run_main(2)

        self.assertEqual(selector.call_count, 2)
        self.assertNotIn("Cross-speaker ROC analysis: N/A", output)
        self.assertIn("Cross-speaker - Optimal threshold:", output)
        self.assertEqual(caught_warnings, [])
        self.assertEqual(csv_text.count("same-speaker"), 4)
        self.assertEqual(csv_text.count("cross-speaker"), 4)


class AugmentationExportTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.dataset = self.root / "dataset"
        for keyword in ["keyword_b", "keyword_a"]:
            for speaker in ["speaker_b", "speaker_a"]:
                speaker_dir = self.dataset / keyword / speaker
                speaker_dir.mkdir(parents=True)
                for index in [4, 3, 2, 1]:
                    audio = np.linspace(
                        -0.5 + index * 0.01,
                        0.5 + index * 0.01,
                        8,
                        dtype=np.float32,
                    )
                    benchmark.sf.write(
                        speaker_dir / f"{index:02d}.wav", audio, 8_000, subtype="FLOAT"
                    )

    def tearDown(self):
        self.temp_dir.cleanup()

    @staticmethod
    def export_hash(output_dir):
        digest = hashlib.sha256()
        for path in sorted(output_dir.rglob("*.wav")):
            digest.update(str(path.relative_to(output_dir)).encode())
            digest.update(path.read_bytes())
        return digest.hexdigest()

    def export_with_captured_arrays(self, output_dir, **caps):
        captured = {}
        real_write = benchmark.sf.write

        def capture_write(path, data, samplerate, *args, **kwargs):
            key = str(Path(path).relative_to(output_dir))
            captured[key] = np.array(data, copy=True)
            return real_write(path, data, samplerate, *args, **kwargs)

        with patch.object(benchmark.sf, "write", side_effect=capture_write):
            with patch("builtins.print"):
                benchmark.export_augmented_audio(self.dataset, output_dir, **caps)
        return captured

    def test_repeated_exports_are_deterministic_and_match_evaluated_arrays(self):
        first_output = self.root / "export_first"
        second_output = self.root / "export_second"
        with patch.multiple(
            benchmark,
            ENABLE_AUGMENTATION=True,
            MIN_SAMPLES=32,
            MAX_RANDOM_PAD=4,
            REFERENCE_SET_SIZE=3,
        ):
            first = self.export_with_captured_arrays(
                first_output, max_speakers_per_keyword=2, max_audio_per_speaker=3
            )
            second = self.export_with_captured_arrays(
                second_output, max_speakers_per_keyword=2, max_audio_per_speaker=3
            )
            first_hash = self.export_hash(first_output)
            second_hash = self.export_hash(second_output)

            with patch.object(
                benchmark, "extract_embedding_features", side_effect=lambda y: y
            ):
                features = benchmark.load_and_preprocess_dataset(self.dataset)

        feature_arrays = {
            f"{keyword}/{speaker}/{filename}": feature
            for keyword, speakers in features.items()
            for speaker, groups in speakers.items()
            for group in groups.values()
            for filename, feature in group.items()
        }
        self.assertEqual(len(first), 12)
        self.assertEqual(first.keys(), second.keys())
        for output_name, exported in first.items():
            with self.subTest(recording=output_name):
                filename = output_name.replace("aug_", "", 1)
                np.testing.assert_array_equal(exported, feature_arrays[filename])
                self.assertEqual(exported.dtype, np.float32)
        self.assertEqual(first_hash, second_hash)

    def test_export_subset_caps_are_preserved(self):
        output = self.root / "export_subset"
        with patch.multiple(
            benchmark,
            ENABLE_AUGMENTATION=True,
            MIN_SAMPLES=32,
            MAX_RANDOM_PAD=4,
        ):
            with patch("builtins.print"):
                benchmark.export_augmented_audio(
                    self.dataset,
                    output,
                    max_speakers_per_keyword=1,
                    max_audio_per_speaker=2,
                )

        exported = sorted(str(path.relative_to(output)) for path in output.rglob("*.wav"))
        self.assertEqual(
            exported,
            [
                "keyword_a/speaker_a/aug_01.wav",
                "keyword_a/speaker_a/aug_02.wav",
                "keyword_b/speaker_a/aug_01.wav",
                "keyword_b/speaker_a/aug_02.wav",
            ],
        )


if __name__ == "__main__":
    unittest.main()
