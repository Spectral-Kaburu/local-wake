#!/usr/bin/env python3
"""
Continuous listening benchmark: measures false alarms on negative audio streams
and positive detection on leave-one-out wake word recordings.
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Generator

import numpy as np

# Import augmentation functions from benchmark.py
script_dir = Path(__file__).resolve().parent
if sys.path and Path(sys.path[0]).resolve() == script_dir:
    sys.path.pop(0)
checkout_root = str(script_dir.parent)
if checkout_root not in sys.path:
    sys.path.append(checkout_root)
from benchmark.benchmark import (
    apply_speed_change,
    add_background_noise,
    add_random_padding,
    pad_audio,
)

try:
    import librosa
except ImportError:
    print("librosa required for audio loading", file=sys.stderr)
    sys.exit(1)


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
        self.samplerate = sample_rate  # for lwake.listen compatibility

    def read(self, num_samples):
        """Read num_samples from stream, return (data, overflowed)."""
        if self.pos >= len(self.audio):
            raise EndOfAudio()
        end = min(self.pos + num_samples, len(self.audio))
        chunk = self.audio[self.pos:end]
        self.pos = end
        # Return shaped (samples, 1) for mono
        return chunk.reshape(-1, 1), False

    def __iter__(self) -> Generator[np.ndarray, None, None]:
        while self.pos < len(self.audio):
            end = min(self.pos + self.chunk_samples, len(self.audio))
            chunk = self.audio[self.pos:end]
            self.pos = end
            # Shape: (samples, 1) for mono
            yield chunk.reshape(-1, 1)
        # Exhausted
        raise EndOfAudio()


def load_negative_stream(
    negative_root: Path,
    limit: int,
    gap_seconds: float = 0.25,
    sample_rate: int = 16000,
) -> tuple[np.ndarray, list[str]]:
    """Load negative audio files. Supports both flat and label-subdirectory structures."""
    files_by_label = {}

    # Flat structure (spoken-digit style): group by first part of filename
    all_files = sorted(negative_root.glob("*.wav"))
    for f in all_files:
        # Extract label from filename (e.g., "0_george_0.wav" -> "0")
        label = f.stem.split('_')[0] if '_' in f.stem else "unknown"
        files_by_label.setdefault(label, []).append(f)

    # Merge label subdirectory structure (Speech Commands style)
    label_dirs = sorted([d for d in negative_root.iterdir() if d.is_dir()])
    for label_dir in label_dirs:
        files = sorted(label_dir.glob("*.wav"))
        if files:
            files_by_label.setdefault(label_dir.name, []).extend(files)

    if not files_by_label:
        raise ValueError(f"No WAV files found under {negative_root}")

    # Round-robin interleave
    selected = []
    label_names = sorted(files_by_label.keys())
    idx = {name: 0 for name in label_names}
    remaining = limit
    while remaining > 0 and any(idx[name] < len(files_by_label[name]) for name in label_names):
        for name in label_names:
            if remaining <= 0:
                break
            if idx[name] < len(files_by_label[name]):
                selected.append(files_by_label[name][idx[name]])
                idx[name] += 1
                remaining -= 1

    # Load and concatenate with gaps
    gap_samples = int(gap_seconds * sample_rate)
    chunks = []
    for f in selected:
        audio, _ = librosa.load(f, sr=sample_rate, mono=True)
        chunks.append(audio.astype(np.float32))
        chunks.append(np.zeros(gap_samples, dtype=np.float32))

    if chunks:
        stream_audio = np.concatenate(chunks)
    else:
        stream_audio = np.zeros(0, dtype=np.float32)

    return stream_audio, [str(f) for f in selected]


def make_positive_streams(
    wav_dir: Path,
    sample_rate: int = 16000,
    target_length: int = 12400,
    silence_seconds: float = 0.5,
    seed: int = 1337,
) -> list[tuple[np.ndarray, str, list[Path]]]:
    """Create positive test streams: hold-out each recording as positive with augmentations."""
    wavs = sorted(wav_dir.glob("*.wav"))
    if len(wavs) < 2:
        raise ValueError(f"Need at least 2 reference WAVs in {wav_dir}")

    np.random.seed(seed)
    silence_samples = int(silence_seconds * sample_rate)
    silence = np.zeros(silence_samples, dtype=np.float32)

    results = []
    for i, held_out in enumerate(wavs):
        # References are the other two
        refs = [w for j, w in enumerate(wavs) if j != i]

        # Load held-out
        audio, _ = librosa.load(held_out, sr=sample_rate, mono=True)
        audio = audio.astype(np.float32)

        # Five versions per fold
        versions = [
            ("original", audio),
            ("speed_0.85", apply_speed_change(audio, 0.85)),
            ("speed_1.15", apply_speed_change(audio, 1.15)),
            ("noise_0.10", add_background_noise(audio, 0.10)),
            ("padding_1000", add_random_padding(audio, 1000)),
        ]

        for name, aud in versions:
            # Pad to target length
            aud = pad_audio(aud, target_length)
            # Surround with silence
            stream_audio = np.concatenate([silence, aud, silence])
            results.append((stream_audio, f"fold_{i}_{name}_{held_out.name}", refs))

    return results


def run_positive_test(
    listen_func: Callable,
    positive_streams: list[tuple[np.ndarray, str, list[Path]]],
    threshold: float,
    buffer_size: float,
    slide_size: float,
    confirm_windows: int,
    use_vad: bool,
) -> dict:
    """Run positive detection test, return counts."""
    detected = 0
    total = len(positive_streams)
    duplicate_events = 0
    all_events = []

    for stream_audio, name, fold_references in positive_streams:
        events = []
        chunk_samples = int(slide_size * 16000)

        def callback(detection, stream):
            events.append((detection['timestamp'], detection['wakeword'], detection['distance']))

        stream = FakeStream(stream_audio, chunk_samples)

        with tempfile.TemporaryDirectory() as support_folder:
            for reference in fold_references:
                shutil.copy(reference, Path(support_folder) / reference.name)

            try:
                listen_func(
                    support_folder=support_folder,
                    threshold=threshold,
                    buffer_size=buffer_size,
                    slide_size=slide_size,
                    confirm_windows=confirm_windows,
                    use_vad=use_vad,
                    callback=callback,
                    stream=stream,
                )
            except EndOfAudio:
                pass

        if events:
            detected += 1
            if len(events) > 1:
                duplicate_events += len(events) - 1
            all_events.extend([(name, *e) for e in events])

    return {
        "positive_detected": detected,
        "positive_total": total,
        "duplicate_positive_events": duplicate_events,
        "positive_events": all_events,
    }


def run_negative_test(
    listen_func: Callable,
    stream_audio: np.ndarray,
    references: list[Path],
    threshold: float,
    buffer_size: float,
    slide_size: float,
    confirm_windows: int,
    use_vad: bool,
    sample_rate: int = 16000,
) -> dict:
    """Run negative test on stream, return false alarm counts."""
    events = []
    chunk_samples = int(slide_size * sample_rate)

    def callback(detection, stream):
        events.append((detection['timestamp'], detection['wakeword'], detection['distance']))

    stream = FakeStream(stream_audio, chunk_samples, sample_rate)

    try:
        listen_func(
            support_folder=str(references[0]).rsplit('/', 1)[0],
            threshold=threshold,
            buffer_size=buffer_size,
            slide_size=slide_size,
            confirm_windows=confirm_windows,
            use_vad=use_vad,
            callback=callback,
            stream=stream,
        )
    except EndOfAudio:
        pass

    audio_seconds = len(stream_audio) / sample_rate
    return {
        "negative_detections": len(events),
        "negative_audio_seconds": audio_seconds,
        "false_alarms_per_hour": len(events) * 3600 / audio_seconds if audio_seconds > 0 else 0,
        "negative_events": events,
    }


def time_listen(
    listen_func: Callable,
    stream_audio: np.ndarray,
    references: list[Path],
    threshold: float,
    buffer_size: float,
    slide_size: float,
    confirm_windows: int,
    use_vad: bool,
    sample_rate: int = 16000,
    repeats: int = 5,
) -> list[float]:
    """Time the listen function over multiple repetitions."""
    chunk_samples = int(slide_size * sample_rate)
    wall_times = []

    # Warmup
    stream = FakeStream(stream_audio, chunk_samples, sample_rate)
    try:
        listen_func(
            support_folder=str(references[0]).rsplit('/', 1)[0],
            threshold=threshold,
            buffer_size=buffer_size,
            slide_size=slide_size,
            confirm_windows=confirm_windows,
            use_vad=use_vad,
            callback=lambda *args: None,
            stream=stream,
        )
    except EndOfAudio:
        pass

    for _ in range(repeats):
        stream = FakeStream(stream_audio, chunk_samples, sample_rate)
        start = time.perf_counter()
        try:
            listen_func(
                support_folder=str(references[0]).rsplit('/', 1)[0],
                threshold=threshold,
                buffer_size=buffer_size,
                slide_size=slide_size,
                confirm_windows=confirm_windows,
                use_vad=use_vad,
                callback=lambda *args: None,
                stream=stream,
            )
        except EndOfAudio:
            pass
        wall_times.append(time.perf_counter() - start)

    return wall_times


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def main():
    parser = argparse.ArgumentParser(description="Continuous listening benchmark")
    parser.add_argument("--negative-root", type=Path, required=True, help="Root directory of negative WAV files (label subdirs)")
    parser.add_argument("--negative-limit", type=positive_int, default=128, help="Number of negative clips to use")
    parser.add_argument("--repeats", type=positive_int, default=5, help="Timing repetitions")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON file")
    parser.add_argument("--threshold", type=float, default=0.175, help="Detection threshold")
    parser.add_argument("--buffer-size", type=float, default=1.0, help="Buffer size in seconds")
    parser.add_argument("--slide-size", type=float, default=0.25, help="Slide size in seconds")
    parser.add_argument("--confirm-windows", type=int, default=2, help="Consecutive windows required")
    parser.add_argument("--no-vad", action="store_true", help="Disable VAD gate")
    args = parser.parse_args()

    if not args.negative_root.exists():
        print(f"Negative root does not exist: {args.negative_root}", file=sys.stderr)
        sys.exit(1)

    # Import listen function
    from lwake.listen import listen

    # Load references
    wav_dir = Path(__file__).resolve().parent.parent / "examples" / "okay-rhasspy"
    references = sorted(wav_dir.glob("*.wav"))
    if len(references) != 3:
        print(f"Expected 3 reference WAVs in {wav_dir}, found {len(references)}", file=sys.stderr)
        sys.exit(1)

    # Positive test
    print("Running positive test...")
    positive_streams = make_positive_streams(wav_dir)
    pos_results = run_positive_test(
        listen,
        positive_streams,
        args.threshold,
        args.buffer_size,
        args.slide_size,
        args.confirm_windows,
        not args.no_vad,
    )
    print(f"  Detected: {pos_results['positive_detected']}/{pos_results['positive_total']}")
    print(f"  Duplicate events: {pos_results['duplicate_positive_events']}")

    # Negative test
    print("Running negative test...")
    stream_audio, loaded_files = load_negative_stream(
        args.negative_root, args.negative_limit
    )
    print(f"  Loaded {len(loaded_files)} negative clips, {len(stream_audio)/16000:.2f} seconds audio")

    neg_results = run_negative_test(
        listen,
        stream_audio,
        references,
        args.threshold,
        args.buffer_size,
        args.slide_size,
        args.confirm_windows,
        not args.no_vad,
    )
    print(f"  False alarms: {neg_results['negative_detections']}")
    print(f"  Audio seconds: {neg_results['negative_audio_seconds']:.2f}")
    print(f"  False alarms/hour: {neg_results['false_alarms_per_hour']:.2f}")

    # Timing
    print("Running timing benchmark...")
    wall_times = time_listen(
        listen,
        stream_audio,
        references,
        args.threshold,
        args.buffer_size,
        args.slide_size,
        args.confirm_windows,
        not args.no_vad,
        repeats=args.repeats,
    )
    median_wall = statistics.median(wall_times)
    real_time_factor = median_wall / neg_results['negative_audio_seconds']
    print(f"  Wall times: {[f'{t:.3f}' for t in wall_times]}")
    print(f"  Median wall: {median_wall:.3f}s")
    print(f"  Real-time factor: {real_time_factor:.3f}")

    # Output JSON
    output = {
        "positive_detected": pos_results["positive_detected"],
        "positive_total": pos_results["positive_total"],
        "duplicate_positive_events": pos_results["duplicate_positive_events"],
        "positive_events": pos_results["positive_events"],
        "negative_detections": neg_results["negative_detections"],
        "negative_events": neg_results["negative_events"],
        "negative_audio_seconds": neg_results["negative_audio_seconds"],
        "false_alarms_per_hour": neg_results["false_alarms_per_hour"],
        "repeat_wall_seconds": wall_times,
        "median_wall_seconds": median_wall,
        "real_time_factor": real_time_factor,
    }

    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()