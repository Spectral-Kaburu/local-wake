"""Torch-free Silero VAD via ONNX Runtime.

The upstream `silero_vad` package imports torch at module scope, so its helpers
are unusable when torch is absent. This module re-implements the exact same
algorithm (16 kHz sequence ONNX model + upstream timestamp state machine) on
numpy, keeping the small context/state semantics of `silero_vad.OnnxWrapper`.

Only the silence-trimming contract of `lwake.vad` is reproduced here: given
mono float32 audio, return (start, end) sample indices of speech regions.
"""
from __future__ import annotations

import logging
import math
import threading
from pathlib import Path
from typing import List

import numpy as np

_logger = logging.getLogger(__name__)

WINDOW_SIZE = 576  # silero 16k_sequence model consumes 576-sample windows
CONTEXT_SIZE = 64  # prepended context, torch OnnxWrapper semantics
STRIDE_SIZE = WINDOW_SIZE - CONTEXT_SIZE
VAD_MODEL_ENV = "LWAKE_VAD_ONNX"
_MODEL_NAME = "silero_vad_16k_sequence.onnx"

_model = None
_model_lock = threading.Lock()


def find_vad_model() -> Path:
    """Locate the silero VAD ONNX model without importing silero_vad."""
    import os

    env = os.environ.get(VAD_MODEL_ENV)
    if env:
        path = Path(env)
        if path.is_file():
            return path
        raise FileNotFoundError(f"{VAD_MODEL_ENV}={env} is not a file")

    # Locate without importing silero_vad (it pulls in torch): read the package
    # directory from the interpreter's site layout instead.
    import importlib.util

    spec = importlib.util.find_spec("silero_vad")
    if spec is not None and spec.submodule_search_locations:
        for base in spec.submodule_search_locations:
            candidate = Path(base) / "data" / _MODEL_NAME
            if candidate.is_file():
                return candidate

    for root in (Path.cwd(), *Path(__file__).resolve().parents):
        candidate = root / _MODEL_NAME
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"{_MODEL_NAME} not found; set {VAD_MODEL_ENV} to the .onnx path"
    )


class VADModel:
    """Numpy stand-in for silero_vad.OnnxWrapper (16 kHz, 576-sample windows)."""

    def __init__(self, path: Path | str):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.reset_states()

    def reset_states(self):
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT_SIZE, dtype=np.float32)

    def __call__(self, chunk: np.ndarray) -> np.ndarray:
        """Score one window; returns array of per-sample speech probabilities."""
        x = np.ascontiguousarray(chunk, dtype=np.float32)
        out, self._h, self._c = self.session.run(
            None, {"input": x.reshape(1, -1), "h": self._h, "c": self._c}
        )
        return np.asarray(out, dtype=np.float32).reshape(-1)

    def speech_probs(self, audio: np.ndarray) -> np.ndarray:
        """Score 512 new samples at a time with rolling 64-sample context."""
        if audio.ndim != 1:
            raise ValueError("audio must be 1-D")
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        total = len(audio)
        pad = (-total) % STRIDE_SIZE
        if pad:
            audio = np.pad(audio, (0, pad))
        probs = []
        for start in range(0, len(audio), STRIDE_SIZE):
            window = np.concatenate((self._context, audio[start : start + STRIDE_SIZE]))
            probs.append(float(self(window)[0]))
            self._context = window[-CONTEXT_SIZE:]
        return np.asarray(probs, dtype=np.float32)


def load_vad_model() -> VADModel:
    """Load and cache the VAD model (thread-safe)."""
    global _model
    with _model_lock:
        if _model is None:
            path = find_vad_model()
            _logger.debug("Loading VAD model from %s", path)
            _model = VADModel(path)
            _logger.info("VAD model loaded")
        return _model


def speech_probs(audio: np.ndarray) -> np.ndarray:
    """Per-window speech probabilities for 1-D audio at 16 kHz."""
    return load_vad_model().speech_probs(audio)


def get_speech_timestamps(
    audio: np.ndarray,
    sampling_rate: int = 16000,
    threshold: float = 0.5,
    min_speech_duration_ms: int = 250,
    max_speech_duration_s: float = float("inf"),
    min_silence_duration_ms: int = 100,
    speech_pad_ms: int = 30,
    neg_threshold: float | None = None,
) -> List[dict]:
    """Port of silero_vad.get_speech_timestamps on numpy arrays.

    Returns list of {"start": int, "end": int} sample indices, matching the
    upstream contract minus the seconds/visualization options.
    """
    if sampling_rate != 16000:
        raise ValueError("VAD ONNX path supports 16000 Hz only")
    audio = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)

    model = load_vad_model()
    model.reset_states()
    probs = model.speech_probs(audio)
    audio_length = len(audio)

    min_speech_samples = sampling_rate * min_speech_duration_ms / 1000
    speech_pad_samples = sampling_rate * speech_pad_ms / 1000
    max_speech_samples = (
        sampling_rate * max_speech_duration_s - STRIDE_SIZE - 2 * speech_pad_samples
    )
    min_silence_samples = sampling_rate * min_silence_duration_ms / 1000

    if neg_threshold is None:
        neg_threshold = max(threshold - 0.15, 0.01)

    triggered = False
    speeches: List[dict] = []
    current: dict = {}
    temp_end = 0
    prev_end = next_start = 0

    for i, prob in enumerate(probs):
        cur_sample = STRIDE_SIZE * i

        if prob >= threshold and temp_end:
            if (cur_sample - temp_end) > min_silence_samples:
                if next_start < prev_end:
                    next_start = cur_sample
            temp_end = 0

        if prob >= threshold and not triggered:
            triggered = True
            current = {"start": cur_sample}
            continue

        if triggered and (cur_sample - current["start"] > max_speech_samples):
            # Aggressive cut: no long-silence tracking in this path.
            current["end"] = cur_sample
            speeches.append(current)
            current = {}
            prev_end = next_start = temp_end = 0
            triggered = False
            continue

        if prob < neg_threshold and triggered:
            if not temp_end:
                temp_end = cur_sample
            if (cur_sample - temp_end) < min_silence_samples:
                continue
            current["end"] = temp_end
            if (current["end"] - current["start"]) > min_speech_samples:
                speeches.append(current)
            current = {}
            prev_end = next_start = temp_end = 0
            triggered = False

    if current and (audio_length - current["start"]) > min_speech_samples:
        current["end"] = audio_length
        speeches.append(current)

    # Pad speech regions symmetrically, merging adjacent pads, clipped to audio.
    for i, speech in enumerate(speeches):
        if i == 0:
            speech["start"] = int(max(0, speech["start"] - speech_pad_samples))
        if i != len(speeches) - 1:
            gap = speeches[i + 1]["start"] - speech["end"]
            if gap < 2 * speech_pad_samples:
                speech["end"] += int(gap // 2)
                speeches[i + 1]["start"] = int(
                    max(0, speeches[i + 1]["start"] - gap // 2)
                )
            else:
                speech["end"] = int(
                    min(audio_length, speech["end"] + speech_pad_samples)
                )
                speeches[i + 1]["start"] = int(
                    max(0, speeches[i + 1]["start"] - speech_pad_samples)
                )
        else:
            speech["end"] = int(min(audio_length, speech["end"] + speech_pad_samples))

    return speeches


def trim_silence_with_vad(audio: np.ndarray, sample_rate: int = 16000, **kwargs) -> np.ndarray:
    """Trim leading/trailing silence; returns audio unchanged if no speech."""
    timestamps = get_speech_timestamps(audio, sampling_rate=sample_rate, **kwargs)
    if not timestamps:
        return audio
    return audio[timestamps[0]["start"] : timestamps[-1]["end"]]


def has_speech(
    audio: np.ndarray,
    sample_rate: int = 16000,
    vad_model=None,
    threshold: float = 0.5,
    min_speech_duration_ms: int = 100,
) -> bool:
    """True if audio contains at least one speech region."""
    if get_speech_timestamps(
        audio,
        sampling_rate=sample_rate,
        threshold=threshold,
        min_speech_duration_ms=min_speech_duration_ms,
    ):
        return True
    return False