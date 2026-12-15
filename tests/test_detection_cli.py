"""Focused tests for synthetic-silence duration handling in the eval CLI."""
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_detection as detection


CHUNK_FRAMES = 64


class ControlledStop:
    def __init__(self):
        self.stop = False
        self.abort = False

    def next_step(self):
        if not self.abort:
            self.stop = False

    def restore(self):
        pass


class NullReporter:
    def __init__(self):
        self.lines = []

    def line(self, text=""):
        self.lines.append(text)

    def tick(self, text):
        pass

    def clear(self):
        pass

    def phase(self, idx, total, name, desc):
        pass


class BoundedListen:
    """Read in bounded chunks, rejecting any audio beyond a requested limit."""

    def __init__(self, frame_limit=None, *, stop=None, cancel_after=None):
        self.frame_limit = frame_limit
        self.stop = stop
        self.cancel_after = cancel_after
        self.calls = []

    def __call__(self, ref_path, *, threshold, stream, **kwargs):
        emitted = 0
        try:
            while True:
                if self.cancel_after is not None and emitted >= self.cancel_after:
                    self.stop.stop = True
                audio, _ = stream.read(CHUNK_FRAMES)
                emitted += audio.shape[0]
                if self.frame_limit is not None and emitted > self.frame_limit:
                    raise AssertionError("duration not enforced")
        finally:
            self.calls.append((threshold, emitted))


def settings():
    return detection.Settings(
        threshold=0.175,
        confirm_windows=2,
        use_vad=False,
        buffer_size=1.0,
        slide_size=CHUNK_FRAMES / detection.SAMPLE_RATE,
    )


def cache():
    return SimpleNamespace(all_dir=Path("unused"), refs=[object(), object()], skipped=[])


class FakeCache:
    def __init__(self):
        self.all_dir = Path("unused")
        self.refs = [object(), object()]
        self.skipped = []

    def load(self, ref_dir):
        pass

    def close(self):
        pass


class ImmediateStopStream:
    samplerate = detection.SAMPLE_RATE

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def read(self, frames):
        raise detection.StopRun


class SilenceDurationTests(unittest.TestCase):
    def run_silence(self, duration, listener, stop=None):
        stop = stop or ControlledStop()
        return detection.run_mode(
            "silence", cache(), settings(), duration, None, False,
            stop, detection.NO_SOUND, NullReporter(), detection.Style(False),
        )

    def test_finite_silence_emits_exact_requested_audio_frames(self):
        frame_limit = 100
        listener = BoundedListen(frame_limit)
        with patch.object(detection, "listen", listener):
            result = self.run_silence(frame_limit / detection.SAMPLE_RATE, listener)

        self.assertEqual(listener.calls, [(0.175, frame_limit)])
        self.assertAlmostEqual(result.audio_seconds, frame_limit / detection.SAMPLE_RATE)

    def test_none_duration_is_endless_until_stop_flag_cancels(self):
        stop = ControlledStop()
        listener = BoundedListen(stop=stop, cancel_after=3 * CHUNK_FRAMES)
        with patch.object(detection, "listen", listener):
            result = self.run_silence(None, listener, stop)

        self.assertTrue(stop.stop)
        self.assertEqual(listener.calls, [(0.175, 3 * CHUNK_FRAMES)])
        self.assertAlmostEqual(result.audio_seconds, 3 * CHUNK_FRAMES / detection.SAMPLE_RATE)

    def test_cli_zero_duration_is_endless_until_stop_flag_cancels(self):
        stop = ControlledStop()
        listener = BoundedListen(stop=stop, cancel_after=3 * CHUNK_FRAMES)
        with tempfile.TemporaryDirectory() as ref_dir, \
                patch.object(detection, "RefCache", FakeCache), \
                patch.object(detection, "StopFlag", return_value=stop), \
                patch.object(detection, "listen", listener), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            status = detection.main([
                "--references", ref_dir, "--mode", "silence", "--duration", "0",
                "--color", "never",
            ])

        self.assertEqual(status, 0)
        self.assertTrue(stop.stop)
        self.assertEqual(listener.calls, [(0.175, 3 * CHUNK_FRAMES)])

    def test_sweep_advances_through_each_finite_silence_threshold(self):
        thresholds = [0.1, 0.2]
        frame_limit = 100
        listener = BoundedListen(frame_limit)
        positive_thresholds = []

        def positive(_cache, cfg, *args, **kwargs):
            positive_thresholds.append(cfg.threshold)
            return detection.ModeResult("wakeword")

        with patch.object(detection, "listen", listener), \
                patch.object(detection, "leave_one_out_wakeword", positive), \
                redirect_stdout(io.StringIO()):
            detection.sweep_thresholds(
                cache(), thresholds, settings(), frame_limit / detection.SAMPLE_RATE,
                ControlledStop(), NullReporter(), detection.Style(False), detection.Style(False),
            )

        self.assertEqual(positive_thresholds, thresholds)
        self.assertEqual(listener.calls, [(threshold, frame_limit) for threshold in thresholds])

    def test_all_advances_from_finite_silence_through_live_and_positive_modes(self):
        frame_limit = 100
        listener = BoundedListen(frame_limit)
        modes = []
        real_run_mode = detection.run_mode

        def record_run_mode(mode, *args, **kwargs):
            modes.append(mode)
            return real_run_mode(mode, *args, **kwargs)

        def positive(*args, **kwargs):
            modes.append("wakeword")
            return detection.ModeResult("wakeword")

        stdout = io.StringIO()
        stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as ref_dir, \
                patch.object(detection, "RefCache", FakeCache), \
                patch.object(detection, "FakeStream", object), \
                patch.object(detection, "listen", listener), \
                patch.object(detection, "run_mode", record_run_mode), \
                patch.object(detection, "leave_one_out_wakeword", positive), \
                patch.object(detection, "open_live_stream", return_value=ImmediateStopStream()), \
                patch.object(detection, "mic_name", return_value="fake mic"), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            status = detection.main([
                "--references", ref_dir, "--mode", "all",
                "--duration", str(frame_limit / detection.SAMPLE_RATE), "--color", "never",
            ])

        self.assertEqual(status, 0)
        self.assertEqual(modes, ["silence", "voice", "wakeword"])
        self.assertEqual(listener.calls[0], (0.175, frame_limit))
        self.assertNotIn("failed:", stderr.getvalue())


class CliExitStatusTests(unittest.TestCase):
    def run_all(self, run_mode, positive):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as ref_dir, \
                patch.object(detection, "RefCache", FakeCache), \
                patch.object(detection, "StopFlag", return_value=ControlledStop()), \
                patch.object(detection, "FakeStream", object), \
                patch.object(detection, "run_mode", run_mode), \
                patch.object(detection, "leave_one_out_wakeword", positive), \
                patch.object(detection, "mic_name", return_value="fake mic"), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            status = detection.main([
                "--references", ref_dir, "--mode", "all", "--color", "never",
            ])
        return status, stdout.getvalue(), stderr.getvalue()

    def test_mixed_failure_and_success_returns_nonzero_with_partial_report(self):
        def run_mode(mode, *args, **kwargs):
            if mode == "silence":
                raise RuntimeError("mic died")
            return detection.ModeResult(mode, audio_seconds=1.0)

        def positive(*args, **kwargs):
            return detection.ModeResult("wakeword", audio_seconds=1.0)

        status, stdout, stderr = self.run_all(run_mode, positive)

        self.assertEqual(status, 1)
        self.assertIn("silence failed: RuntimeError: mic died", stderr)
        self.assertIn("voice", stdout)
        self.assertIn("wakeword", stdout)

    def test_all_failed_returns_one_without_a_report(self):
        def run_mode(mode, *args, **kwargs):
            raise RuntimeError(f"{mode} died")

        def positive(*args, **kwargs):
            raise RuntimeError("wakeword died")

        status, stdout, stderr = self.run_all(run_mode, positive)

        self.assertEqual(status, 1)
        self.assertEqual(stdout, "")
        self.assertIn("silence failed: RuntimeError: silence died", stderr)
        self.assertIn("voice failed: RuntimeError: voice died", stderr)
        self.assertIn("wakeword failed: RuntimeError: wakeword died", stderr)

    def test_all_success_returns_zero(self):
        def run_mode(mode, *args, **kwargs):
            return detection.ModeResult(mode, audio_seconds=1.0)

        def positive(*args, **kwargs):
            return detection.ModeResult("wakeword", audio_seconds=1.0)

        status, stdout, stderr = self.run_all(run_mode, positive)

        self.assertEqual(status, 0)
        self.assertNotIn("failed:", stderr)
        self.assertIn("silence", stdout)
        self.assertIn("voice", stdout)
        self.assertIn("wakeword", stdout)


if __name__ == "__main__":
    unittest.main()
