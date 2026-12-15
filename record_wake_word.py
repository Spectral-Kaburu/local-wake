#!/usr/bin/env python3
"""Record wake word samples and check pairwise consistency.

Records N utterances of one wake word, trims silence, then reports the pairwise
embedding-DTW distance matrix so outliers can be spotted before the samples are
used as wake word references.

    python record_wake_word.py --phrase "okay rhasspy" --output ./my_refs --samples 5
    python record_wake_word.py --output ./my_refs --dry-run          # analyze only
    python record_wake_word.py --output ./my_refs --verify           # + live check
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lwake.record import MIN_SAMPLES, pad_audio, record as record_audio

OUTLIER_THRESHOLD_DEFAULT = 0.25
SAMPLES_DEFAULT = 5


def _read_mono(path: str) -> np.ndarray:
    import soundfile as sf

    audio, sr = sf.read(path, always_2d=True)
    if sr != 16000:
        raise ValueError(f"{path}: expected 16 kHz, got {sr}")
    return np.mean(audio, axis=1, keepdims=True, dtype=np.float32)


class TimeLimitReached(Exception):
    """Raised by a wrapped stream once its deadline passes."""


class TimedStream:
    """Delegating stream that stops a live listen() loop after a deadline."""

    def __init__(self, inner, seconds: float):
        self._inner = inner
        self._deadline = time.monotonic() + seconds
        self._raised = False

    def __enter__(self):
        self._inner.__enter__()
        return self

    def __exit__(self, *exc):
        return self._inner.__exit__(*exc)

    def read(self, num_samples):
        if self._raised:
            raise TimeLimitReached
        if time.monotonic() >= self._deadline:
            self._raised = True
            raise TimeLimitReached
        return self._inner.read(num_samples)

    @property
    def samplerate(self):
        return self._inner.samplerate


class SampleRecorder:
    """Records samples and maintains a symmetric pairwise distance matrix."""

    def __init__(self, output: str, threshold: float, duration: float, trim: bool):
        self.output = output
        self.threshold = threshold
        self.duration = duration
        self.trim = trim
        self.paths: list[str] = []
        self.rows: list[list[float]] = []  # symmetric matrix, one row per sample
        self.rows_features: list = []  # extracted features, parallel to rows

    # -- recording -----------------------------------------------------------------
    def _capture(self) -> str:
        """Record one utterance to a timestamped WAV, silence-trimmed and padded."""
        from lwake.record import MIN_SAMPLES  # re-read: tests may patch it

        stamp = datetime.now().strftime("%Y%m%dT%H%M%S_%f")
        path = os.path.join(self.output, f"sample_{len(self.paths):02d}_{stamp}.wav")
        record_audio(path, duration=self.duration, trim_silence=False)

        if not self.trim:
            return path

        import soundfile as sf

        audio = _read_mono(path)
        try:
            from lwake.vad_onnx import trim_silence_with_vad

            audio = trim_silence_with_vad(np.asarray(audio, dtype=np.float32))
        except Exception as exc:  # degrade to untrimmed; never fail the run
            print(f"[warn] VAD trim unavailable ({exc}); sample kept untrimmed", file=sys.stderr)
            self.trim = False
        audio = pad_audio(np.asarray(audio, dtype=np.float32), MIN_SAMPLES)
        sf.write(path, audio, samplerate=16000)
        return path

    def add_sample(self, path: str):
        from lwake.features import extract_embedding_features

        audio = pad_audio(_read_mono(path), MIN_SAMPLES)
        feats = extract_embedding_features(y=audio[:, 0])

        index = len(self.rows)
        new_row = [0.0] * (index + 1)
        for j, prev in enumerate(self.rows_features):
            new_row[j] = _dtw(prev, feats)
        # Mirror: every existing row gains this sample's distance as its last column.
        for j, row in enumerate(self.rows):
            row.append(new_row[j])
        self.rows.append(new_row)
        self.rows_features.append(feats)
        self.paths.append(path)

    # -- reporting -----------------------------------------------------------------
    def report(self) -> list[int]:
        """Print the matrix and stats; return indices exceeding the threshold."""
        n = len(self.paths)
        if n < 2:
            print(f"\n{n} sample(s) recorded so far — need 2 to compare.")
            return []

        print("\n=== Pairwise embedding-DTW distance matrix ===")
        print("        " + "".join(f"{j:>9d}" for j in range(n)))
        for i, row in enumerate(self.rows):
            cells = "".join(f"{d:9.4f}" if j != i else "      --" for j, d in enumerate(row))
            print(f"[{i:4d}] {cells}")

        off = [self.rows[i][j] for i in range(n) for j in range(i + 1, n)]
        print(
            f"\nmin={min(off):.4f}  max={max(off):.4f}  "
            f"mean={float(np.mean(off)):.4f}  std={float(np.std(off)):.4f}"
        )

        worst = {i: _worst(self.rows, i) for i in range(n)}
        print("Ranked by worst-case distance: "
              + ", ".join(f"{i}:{worst[i]:.4f}" for i in sorted(worst, key=lambda i: -worst[i])))

        # A sample is an outlier when it sits far from the cohort as a whole, not
        # merely when one pair crosses the bar: in a split cohort every member of
        # the majority would otherwise be flagged. Use the robust z-score of each
        # sample's mean distance to the rest.
        outliers = _minority_outliers(self.rows)
        if outliers:
            names = ", ".join(f"{i} ({os.path.basename(self.paths[i])}, mean {_mean_dist(self.rows, i):.4f})" for i in outliers)
            print(f"\nRESULT: sample(s) {outliers} are outliers — consider re-recording")
            print(f"  {names}")
        elif max(off) > self.threshold:
            print(
                f"\nRESULT: no single outlier, but max pairwise distance {max(off):.4f} "
                f"> {self.threshold} — the samples vary; consider re-recording all of them"
            )
        else:
            print(f"\nRESULT: all {n} samples consistent (worst {max(worst.values()):.4f} <= {self.threshold})")
        return outliers

    # -- optional live check -------------------------------------------------------
    def live_verify(self, seconds: float = 10.0):
        import sounddevice as sd

        from lwake.listen import listen

        print(f"\n--- Live verification ({seconds:.0f}s): say the wake word now ---")
        events: list[dict] = []

        def callback(detection, _):
            events.append(detection)
            print(f"DETECTED {os.path.basename(detection['wakeword'])} "
                  f"distance={detection['distance']:.4f}")

        stream = TimedStream(sd.InputStream(samplerate=16000, channels=1, dtype=np.float32), seconds)
        try:
            listen(self.output, self.threshold, callback=callback, stream=stream)
        except TimeLimitReached:
            pass
        if events:
            print(f"Detected {len(events)} time(s) — samples work as references.")
        else:
            print("No detection recorded. Re-record the samples or lower the threshold.")


def _dtw(a, b) -> float:
    from lwake.features import dtw_cosine_normalized_distance

    return float(dtw_cosine_normalized_distance(a, b))


def _worst(rows: list[list[float]], i: int) -> float:
    return max(d for j, d in enumerate(rows[i]) if j != i)


def _mean_dist(rows: list[list[float]], i: int) -> float:
    return float(np.mean([d for j, d in enumerate(rows[i]) if j != i]))


def _minority_outliers(rows: list[list[float]], z: float = 2.5) -> list[int]:
    """Indices whose mean distance to the rest is a robust z-score outlier.

    Median/MAD based so a minority cluster of a few samples is flagged instead of
    the majority. Returns [] when the cohort is homogeneous.
    """
    n = len(rows)
    if n < 3:
        return []
    means = np.array([_mean_dist(rows, i) for i in range(n)])
    med = float(np.median(means))
    mad = float(np.median(np.abs(means - med)))
    if mad <= 0:
        return [int(i) for i in range(n) if means[i] > med]
    scores = 0.6745 * (means - med) / mad
    return [int(i) for i in range(n) if scores[i] > z]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record wake word samples and check their pairwise consistency"
    )
    parser.add_argument("--phrase", type=str, default=None, help="Wake word phrase (prompted if omitted)")
    parser.add_argument("--output", type=str, default=None, help="Output folder for samples")
    parser.add_argument("--samples", type=int, default=SAMPLES_DEFAULT, help="Number of samples to record")
    parser.add_argument("--threshold", type=float, default=OUTLIER_THRESHOLD_DEFAULT,
                        help="Pairwise distance above which a sample is flagged as an outlier")
    parser.add_argument("--duration", type=float, default=3.0, help="Recording seconds per sample")
    parser.add_argument("--trim", action=argparse.BooleanOptionalAction, default=True,
                        help="Trim silence with VAD (default: on)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Do not record; analyze the .wav files already in --output")
    parser.add_argument("--verify", action="store_true",
                        help="After recording, run a live detection check")
    parser.add_argument("--log-level", default="INFO", help="Logging level")
    return parser


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO))

    args.phrase = args.phrase or input("Wake word phrase: ").strip() or "wakeword"
    output = args.output or input("Output folder: ").strip() or "./wake_refs"

    if not os.path.isdir(output):
        os.makedirs(output, exist_ok=True)

    recorder = SampleRecorder(output, args.threshold, args.duration, args.trim)

    if args.dry_run:
        existing = sorted(f for f in os.listdir(output) if f.endswith(".wav"))
        if not existing:
            print(f"No .wav samples in {output}")
            return 1
        print(f"Analyzing {len(existing)} existing samples in {output}")
        for name in existing:
            recorder.add_sample(os.path.join(output, name))
        recorder.report()
        return 0

    for _ in range(args.samples):
        print(f"\n=== Sample {len(recorder.paths) + 1}/{args.samples} ===")
        print(f"Recording {args.duration:.1f}s — say '{args.phrase}' now...")
        time.sleep(0.3)
        path = recorder._capture()
        print(f"Saved {os.path.basename(path)}")
        recorder.add_sample(path)
        recorder.report()

    print(f"\nAll {len(recorder.paths)} samples written to {output}")
    if args.verify:
        recorder.live_verify()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())