"""Tests for leave-one-out positive streaming references."""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmark import streaming


class TestPositiveStreamReferences(unittest.TestCase):
    def test_each_variant_uses_only_its_folds_non_held_out_references(self):
        variants = ["original", "speed_0.85", "speed_1.15", "noise_0.10", "padding_1000"]
        with tempfile.TemporaryDirectory() as temp_dir:
            wav_dir = Path(temp_dir)
            wavs = [wav_dir / f"reference_{i}.wav" for i in range(3)]
            for i, wav in enumerate(wavs):
                wav.write_bytes(f"reference {i}".encode())

            def fake_load(path, sr, mono):
                return np.full(4, wavs.index(Path(path)), dtype=np.float32), sr

            observed = []

            def fake_listen(**kwargs):
                support_folder = Path(kwargs["support_folder"])
                observed.append(
                    (support_folder, sorted(path.name for path in support_folder.iterdir()))
                )

            with (
                patch.object(streaming.librosa, "load", side_effect=fake_load),
                patch.object(streaming, "apply_speed_change", side_effect=lambda audio, _: audio),
                patch.object(streaming, "add_background_noise", side_effect=lambda audio, _: audio),
                patch.object(streaming, "add_random_padding", side_effect=lambda audio, _: audio),
                patch.object(streaming, "pad_audio", side_effect=lambda audio, _: audio),
            ):
                positive_streams = streaming.make_positive_streams(
                    wav_dir, silence_seconds=0, target_length=4
                )

            streaming.run_positive_test(
                fake_listen,
                positive_streams,
                threshold=0.175,
                buffer_size=1.0,
                slide_size=0.25,
                confirm_windows=2,
                use_vad=False,
            )

            expected_names = [
                sorted(wav.name for j, wav in enumerate(wavs) if j != i)
                for i in range(3)
                for _ in variants
            ]
            self.assertEqual([names for _, names in observed], expected_names)
            self.assertTrue(all(not folder.exists() for folder, _ in observed))


class TestNegativeStreamDiscovery(unittest.TestCase):
    def load_relative_paths(self, root):
        with patch.object(
            streaming.librosa,
            "load",
            side_effect=lambda path, sr, mono: (np.ones(2, dtype=np.float32), sr),
        ):
            _, selected = streaming.load_negative_stream(root, limit=10, gap_seconds=0)
        return [Path(path).relative_to(root).as_posix() for path in selected]

    def test_flat_wavs_load_when_non_audio_subdirectory_exists(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "0_george_0.wav").touch()
            (root / "1_george_0.wav").touch()
            (root / "metadata").mkdir()
            (root / "metadata" / "notes.txt").touch()

            self.assertEqual(
                self.load_relative_paths(root),
                ["0_george_0.wav", "1_george_0.wav"],
            )

    def test_flat_and_labelled_wavs_are_interleaved_together(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "1_george_0.wav").touch()
            (root / "zero").mkdir()
            (root / "zero" / "0_jackson_0.wav").touch()

            self.assertEqual(
                self.load_relative_paths(root),
                ["1_george_0.wav", "zero/0_jackson_0.wav"],
            )

    def test_empty_root_with_empty_subdirectories_still_raises(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "empty").mkdir()

            with self.assertRaisesRegex(ValueError, "No WAV files found under"):
                self.load_relative_paths(root)


class TestStreamingArgumentsAndTiming(unittest.TestCase):
    def test_non_positive_limits_and_repeats_exit_before_any_work(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for option in ("--negative-limit", "--repeats"):
                for value in ("0", "-1"):
                    with self.subTest(option=option, value=value):
                        args = [
                            "streaming.py",
                            "--negative-root", str(root),
                            "--negative-limit", "1",
                            "--repeats", "1",
                            "--output", str(root / "output.json"),
                        ]
                        args[args.index(option) + 1] = value
                        stderr = io.StringIO()
                        with (
                            patch.object(sys, "argv", args),
                            patch.object(Path, "glob", return_value=[]) as reference_glob,
                            patch.object(streaming, "make_positive_streams") as make_positive,
                            patch.object(streaming, "run_positive_test") as positive_test,
                            patch.object(streaming, "load_negative_stream") as load_negative,
                            patch.object(streaming, "run_negative_test") as negative_test,
                            patch.object(streaming, "time_listen") as warmup,
                            patch("builtins.open") as output_open,
                            redirect_stderr(stderr),
                        ):
                            with self.assertRaises(SystemExit) as raised:
                                streaming.main()

                        self.assertEqual(raised.exception.code, 2)
                        self.assertIn("must be at least 1", stderr.getvalue())
                        for work in (
                            reference_glob,
                            make_positive,
                            positive_test,
                            load_negative,
                            negative_test,
                            warmup,
                            output_open,
                        ):
                            work.assert_not_called()

    def run_timing_probe(self, wall_times):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output = root / "output.json"
            args = [
                "streaming.py",
                "--negative-root", str(root),
                "--negative-limit", "1",
                "--repeats", str(len(wall_times)),
                "--output", str(output),
            ]
            with (
                patch.object(sys, "argv", args),
                patch.object(Path, "glob", return_value=[Path(f"ref_{i}.wav") for i in range(3)]),
                patch.object(streaming, "make_positive_streams", return_value=[]),
                patch.object(
                    streaming,
                    "run_positive_test",
                    return_value={"positive_detected": 0, "positive_total": 0, "duplicate_positive_events": 0, "positive_events": []},
                ),
                patch.object(
                    streaming,
                    "load_negative_stream",
                    return_value=(np.ones(16000, dtype=np.float32), []),
                ),
                patch.object(
                    streaming,
                    "run_negative_test",
                    return_value={"negative_detections": 0, "negative_audio_seconds": 1.0, "false_alarms_per_hour": 0, "negative_events": []},
                ),
                patch.object(streaming, "time_listen", return_value=wall_times),
            ):
                streaming.main()
            return json.loads(output.read_text())

    def test_main_uses_standard_median_for_even_and_odd_wall_times(self):
        for wall_times, expected in (([1.0, 9.0], 5.0), ([1.0, 5.0, 9.0], 5.0)):
            with self.subTest(wall_times=wall_times):
                result = self.run_timing_probe(wall_times)
                self.assertEqual(result["median_wall_seconds"], expected)
                self.assertEqual(result["real_time_factor"], expected)

    def test_main_writes_first_run_positive_and_negative_events(self):
        positive_events = [["fold_1_original_okay.wav", 1.25, "okay", 0.125]]
        negative_events = [[2.5, "okay", 0.25]]
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output = root / "output.json"
            args = [
                "streaming.py",
                "--negative-root", str(root),
                "--negative-limit", "1",
                "--repeats", "2",
                "--output", str(output),
            ]
            with (
                patch.object(sys, "argv", args),
                patch.object(Path, "glob", return_value=[Path(f"ref_{i}.wav") for i in range(3)]),
                patch.object(streaming, "make_positive_streams", return_value=[]),
                patch.object(
                    streaming,
                    "run_positive_test",
                    return_value={
                        "positive_detected": 1,
                        "positive_total": 15,
                        "duplicate_positive_events": 0,
                        "positive_events": positive_events,
                    },
                ) as positive_test,
                patch.object(
                    streaming,
                    "load_negative_stream",
                    return_value=(np.ones(16000, dtype=np.float32), []),
                ),
                patch.object(
                    streaming,
                    "run_negative_test",
                    return_value={
                        "negative_detections": 1,
                        "negative_audio_seconds": 1.0,
                        "false_alarms_per_hour": 3600,
                        "negative_events": negative_events,
                    },
                ) as negative_test,
                patch.object(streaming, "time_listen", return_value=[1.0, 3.0]) as timing,
            ):
                streaming.main()

            positive_test.assert_called_once()
            negative_test.assert_called_once()
            timing.assert_called_once()
            result = json.loads(output.read_text())

        self.assertEqual(result["positive_events"], positive_events)
        self.assertEqual(result["negative_events"], negative_events)
        self.assertEqual(len(result["negative_events"]), 1)
        self.assertEqual(
            {key: result[key] for key in (
                "positive_detected",
                "positive_total",
                "duplicate_positive_events",
                "negative_detections",
                "negative_audio_seconds",
                "false_alarms_per_hour",
                "repeat_wall_seconds",
                "median_wall_seconds",
                "real_time_factor",
            )},
            {
                "positive_detected": 1,
                "positive_total": 15,
                "duplicate_positive_events": 0,
                "negative_detections": 1,
                "negative_audio_seconds": 1.0,
                "false_alarms_per_hour": 3600,
                "repeat_wall_seconds": [1.0, 3.0],
                "median_wall_seconds": 2.0,
                "real_time_factor": 2.0,
            },
        )


class TestStreamingEntrypoint(unittest.TestCase):
    def make_checkouts(self, root):
        main = root / "main"
        baseline = root / "baseline"
        augmentations = """\
def apply_speed_change(audio, speed_factor):
    return audio

def add_background_noise(audio, noise_level):
    return audio

def add_random_padding(audio, max_padding):
    return audio

def pad_audio(audio, target_length):
    return audio
"""
        for checkout in (main, baseline):
            (checkout / "benchmark").mkdir(parents=True)
            (checkout / "lwake").mkdir()
            (checkout / "benchmark" / "benchmark.py").write_text(augmentations)
            (checkout / "lwake" / "__init__.py").touch()
            (checkout / "lwake" / "listen.py").write_text("def listen(**kwargs):\n    pass\n")
        production_init = Path(streaming.__file__).with_name("__init__.py")
        if production_init.exists():
            shutil.copy(production_init, main / "benchmark" / "__init__.py")
        shutil.copy(Path(streaming.__file__), main / "benchmark" / "streaming.py")
        return main, baseline

    def run_probe(self, root, main, baseline, code):
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join((str(baseline), str(main)))
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return json.loads(result.stdout.strip().splitlines()[-1])

    def test_baseline_invocation_imports_only_streaming_from_main(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            main, baseline = self.make_checkouts(root)
            script = main / "benchmark" / "streaming.py"
            origins = self.run_probe(
                root,
                main,
                baseline,
                f"""\
import json
import runpy
namespace = runpy.run_path({str(script)!r})
import benchmark.benchmark as benchmark_impl
import lwake.listen as listen_impl
print(json.dumps({{
    "streaming": namespace["__file__"],
    "benchmark": benchmark_impl.__file__,
    "lwake": listen_impl.__file__,
}}))
""",
            )

            self.assertEqual(Path(origins["streaming"]), script)
            self.assertEqual(
                Path(origins["benchmark"]), baseline / "benchmark" / "benchmark.py"
            )
            self.assertEqual(Path(origins["lwake"]), baseline / "lwake" / "listen.py")

    def test_direct_script_invocation_works_from_arbitrary_cwd(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            main, _ = self.make_checkouts(root)
            script = main / "benchmark" / "streaming.py"
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            result = subprocess.run(
                [sys.executable, str(script), "--help"],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_main_uses_references_from_relocated_script_checkout(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            main, baseline = self.make_checkouts(root)
            script = main / "benchmark" / "streaming.py"
            reference_dir = main / "examples" / "okay-rhasspy"
            reference_dir.mkdir(parents=True)
            for i in range(3):
                (reference_dir / f"reference_{i}.wav").touch()
            negative_root = root / "negatives"
            negative_root.mkdir()
            output = root / "output.json"

            result = self.run_probe(
                root,
                main,
                baseline,
                f"""\
import json
import numpy as np
import runpy
import sys
namespace = runpy.run_path({str(script)!r})
globals_dict = namespace["main"].__globals__
captured = {{}}
def fake_make_positive_streams(wav_dir):
    captured["wav_dir"] = str(wav_dir)
    return []
globals_dict.update(
    make_positive_streams=fake_make_positive_streams,
    run_positive_test=lambda *args: {{"positive_detected": 0, "positive_total": 0, "duplicate_positive_events": 0, "positive_events": []}},
    load_negative_stream=lambda *args: (np.ones(16000, dtype=np.float32), []),
    run_negative_test=lambda *args: {{"negative_detections": 0, "negative_audio_seconds": 1.0, "false_alarms_per_hour": 0, "negative_events": []}},
    time_listen=lambda *args, **kwargs: [1.0],
)
sys.argv = [
    {str(script)!r},
    "--negative-root", {str(negative_root)!r},
    "--negative-limit", "1",
    "--repeats", "1",
    "--output", {str(output)!r},
]
globals_dict["main"]()
print(json.dumps(captured))
""",
            )

            self.assertEqual(Path(result["wav_dir"]), reference_dir)


if __name__ == "__main__":
    unittest.main()
