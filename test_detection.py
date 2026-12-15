#!/usr/bin/env python3
"""Evaluate wake word detection quality against a recorded reference set.

Modes:
  silence   - synthetic silence (real-time paced), runs --duration seconds of audio
  music     - replay a music file (--music-file), loops if shorter than --duration
  voice     - live microphone capture
  wakeword  - leave-one-out: each reference vs the others, rounds if --forever
  all       - silence -> music -> voice -> wakeword in sequence
  sweep     - leave-one-out + silence across thresholds (--mode sweep or --sweep)

--duration is seconds of *audio* per mode (default 10; 0 = endless until Ctrl-C).

Output: progress (phase banners, live status line, per-detection events) goes to
stderr; the final report / sweep table goes to stdout.

Ctrl-C ends the current step and the report still prints. Ctrl-C twice within
1.5s aborts the whole run (report prints with whatever was gathered).
On detection: plays the sound cue via pw-play (non-blocking).

Metrics are computed from audio time (frames actually fed to the detector), not
wall-clock. Wakeword latency = detection time minus the start of the padded
clip (0.5s into the stream); it is quantised to --slide-size.
"""

from __future__ import annotations

import argparse
import itertools
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np

# Local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import soundfile as sf
except ImportError:
    print("soundfile not found; pip install soundfile", file=sys.stderr)
    raise

try:
    from lwake.listen import listen
except ImportError:
    print("lwake.listen not found; run from repo root with PYTHONPATH=. or `pip install -e .`")
    raise

try:
    # Used for wakeword replay and music replay (same stream the benchmark uses).
    from benchmark.streaming import FakeStream, EndOfAudio
except ImportError:
    FakeStream = None  # music / wakeword modes get skipped with a notice

    class EndOfAudio(Exception):  # placeholder so `except EndOfAudio` still works
        pass

try:
    import librosa
except ImportError:
    librosa = None

MODES = ("silence", "music", "voice", "wakeword")
DEFAULT_THRESHOLD = 0.175
DEFAULT_SOUND = "sound_on_short.wav"
SAMPLE_RATE = 16000

# Wakeword stream construction (mirrors benchmark/streaming.py)
WAKE_TARGET_SAMPLES = 12400          # 0.775 s
WAKE_SILENCE_S = 0.5                 # silence before and after the clip
ONSET_S = WAKE_SILENCE_S             # clip starts here in the stream
PASS_RATE = 0.8                      # wakeword verdict: hits / attempts

DOUBLE_CTRL_C_S = 1.5
PLAIN_TICK_S = 5.0                   # non-TTY progress cadence
SHORT_RUN_S = 60.0                   # below this, PASS on silence/music is weak evidence
BARS = "▁▂▃▄▅▆▇█"


# --------------------------------------------------------------------------- #
# Exceptions / signals
# --------------------------------------------------------------------------- #
class StopRun(Exception):
    """Raised by a stream when the current step is closed (Ctrl-C, deadline, end)."""


class StopFlag:
    """SIGINT/SIGTERM latch consulted by streams from inside listen()'s loop.

    First Ctrl-C ends the current step. A second Ctrl-C within DOUBLE_CTRL_C_S
    of the previous one aborts the whole run. SIGTERM aborts immediately.
    """

    def __init__(self):
        self._step_stop = False
        self._abort = False
        self._last = -1e9
        self._old_int = signal.signal(signal.SIGINT, self._on_int)
        self._old_term = signal.signal(signal.SIGTERM, self._on_term)

    def _on_int(self, signum, frame):
        now = time.monotonic()
        if now - self._last < DOUBLE_CTRL_C_S:
            self._abort = True
        self._step_stop = True
        self._last = now

    def _on_term(self, signum, frame):
        self._abort = True
        self._step_stop = True

    @property
    def stop(self) -> bool:
        return self._step_stop or self._abort

    @property
    def abort(self) -> bool:
        return self._abort

    def next_step(self):
        """Clear the per-step latch (an abort stays latched)."""
        if not self._abort:
            self._step_stop = False

    def restore(self):
        signal.signal(signal.SIGINT, self._old_int)
        signal.signal(signal.SIGTERM, self._old_term)


# --------------------------------------------------------------------------- #
# Colour / style / progress output
# --------------------------------------------------------------------------- #
_CODES = {
    "reset": "\033[0m",
    "bold": "\033[1m",
    "dim": "\033[2m",
    "red": "\033[31m",
    "green": "\033[32m",
    "yellow": "\033[33m",
    "blue": "\033[34m",
    "magenta": "\033[35m",
    "cyan": "\033[36m",
}


class Style:
    """ANSI helpers that degrade to plain text when colour is unavailable."""

    def __init__(self, enabled: bool):
        self._enabled = enabled

    def __call__(self, text: str, *attrs: str) -> str:
        if not self._enabled:
            return text
        codes = "".join(_CODES.get(a, "") for a in attrs)
        return f"{codes}{text}{_CODES['reset']}"

    def ok(self, t): return self(t, "green")
    def warn(self, t): return self(t, "yellow")
    def bad(self, t): return self(t, "red")
    def hit(self, t): return self(t, "magenta", "bold")
    def accent(self, t): return self(t, "cyan")
    def muted(self, t): return self(t, "dim")
    def bold(self, t): return self(t, "bold")


def make_style(choice: str, stream) -> Style:
    if choice == "always":
        return Style(True)
    if choice == "never":
        return Style(False)
    return Style(stream.isatty() and os.environ.get("NO_COLOR") is None)


def fmt_t(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    return f"{m:02d}:{s:02d}"


def fmt_ts(sec: float) -> str:
    return f"{fmt_t(sec)}.{int((sec % 1) * 10)}"


class Reporter:
    """Progress output on stderr: permanent lines plus one in-place live line.

    On a TTY the live line refreshes in place; otherwise a plain line is
    printed at most every PLAIN_TICK_S seconds.
    """

    def __init__(self, style: Style, out=None):
        self.style = style
        self.out = out or sys.stderr
        self.tty = self.out.isatty()
        self._live = False
        self._last_plain = 0.0

    def clear(self):
        if self._live:
            self.out.write("\r\033[2K")
            self.out.flush()
            self._live = False

    def line(self, text: str = ""):
        self.clear()
        print(text, file=self.out, flush=True)

    def tick(self, text: str):
        if self.tty:
            width = shutil.get_terminal_size((100, 24)).columns
            self.out.write("\r\033[2K" + text[: max(10, width - 1)])
            self.out.flush()
            self._live = True
        else:
            now = time.monotonic()
            if now - self._last_plain >= PLAIN_TICK_S:
                self._last_plain = now
                print(text.strip(), file=self.out, flush=True)

    def phase(self, idx: int, total: int, name: str, desc: str):
        self.line("")
        self.line(self.style.bold(f"[{idx}/{total}] {name}") + self.style.muted(f"  - {desc}"))


# --------------------------------------------------------------------------- #
# Config / results
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Settings:
    threshold: float
    confirm_windows: int
    use_vad: bool
    buffer_size: float
    slide_size: float


@dataclass
class ModeResult:
    mode: str
    audio_seconds: float = 0.0      # audio actually fed to the detector
    wall_seconds: float = 0.0
    detections: int = 0             # silence/music/voice: triggers; wakeword: hits
    attempts: int = 0               # wakeword: streams fully played
    early: int = 0                  # wakeword: fired before the clip began
    offsets: list[float] = field(default_factory=list)    # audio time of each trigger
    latencies: list[float] = field(default_factory=list)  # wakeword hits only
    events: list[str] = field(default_factory=list)
    misses: list[str] = field(default_factory=list)
    by_aug: dict[str, list[int]] = field(default_factory=dict)  # aug -> [hits, tries]
    rounds: int = 0
    folds: int = 0
    stopped_early: bool = False

    @property
    def per_hour(self) -> float:
        return (self.detections / self.audio_seconds * 3600) if self.audio_seconds > 0 else 0.0

    @property
    def hit_rate(self) -> Optional[float]:
        return (self.detections / self.attempts) if self.attempts else None

    @property
    def median_lat(self) -> Optional[float]:
        return float(np.median(self.latencies)) if self.latencies else None


class SoundCue:
    """Fires pw-play on each detection without blocking the detection loop."""

    def __init__(self, path: str, enabled: bool):
        self.path = path
        self.enabled = enabled and os.path.exists(path)

    def trigger(self):
        if self.enabled:
            subprocess.Popen(["pw-play", "-q", self.path],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


NO_SOUND = SoundCue("", False)


# --------------------------------------------------------------------------- #
# Streams
# --------------------------------------------------------------------------- #
class InfiniteSilenceStream:
    """Zero audio (sounddevice-style read), optionally bounded in audio frames."""

    def __init__(self, duration: Optional[float] = None):
        self._samplerate = SAMPLE_RATE
        self._frames_left = None if duration is None else int(duration * SAMPLE_RATE)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    @property
    def samplerate(self) -> int:
        return self._samplerate

    def read(self, frames: int):
        if self._frames_left is not None:
            if self._frames_left == 0:
                raise StopRun
            frames = min(frames, self._frames_left)
            self._frames_left -= frames
        return np.zeros((frames, 1), dtype=np.float32), False


def open_live_stream(buffer_size: float):
    """Open a live 16 kHz mono capture stream."""
    import sounddevice as sd  # lazy: silence/wakeword modes work without PortAudio
    return sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype=np.float32,
                          blocksize=int(buffer_size * SAMPLE_RATE))


def mic_name() -> str:
    try:
        import sounddevice as sd
        return str(sd.query_devices(kind="input")["name"])
    except Exception:
        return "default input device"


def _level(rms: float) -> float:
    """Map RMS to 0..1 over a -60..0 dBFS range."""
    if rms <= 1e-6:
        return 0.0
    return float(np.clip((20.0 * np.log10(rms) + 60.0) / 60.0, 0.0, 1.0))


class MeteredStream:
    """Wraps any sounddevice-style stream for listen().

    Provides, in one place: audio-time accounting, a deadline (in audio seconds),
    optional real-time pacing, looping via `reopen`, a halt predicate, Ctrl-C
    handling, a level meter, and a throttled on_tick hook for live status.
    End-of-input (EndOfAudio) and every stop condition become StopRun.
    Other exceptions from the inner stream propagate (a dead audio device is an
    error, not a clean finish).
    """

    def __init__(
        self,
        inner,
        stop: StopFlag,
        *,
        deadline: Optional[float] = None,
        realtime: bool = False,
        reopen: Optional[Callable[[], object]] = None,
        halt: Optional[Callable[[], bool]] = None,
        on_tick: Optional[Callable[["MeteredStream"], None]] = None,
        tick_every: float = 0.25,
    ):
        self.inner = inner
        self.stop = stop
        self.deadline = deadline
        self.realtime = realtime
        self.reopen = reopen
        self.halt = halt
        self.on_tick = on_tick
        self.tick_every = tick_every
        self._sr = float(inner.samplerate)
        self.frames = 0
        self.overflows = 0
        self.levels: deque[float] = deque(maxlen=8)
        self.last_signal = 0.0
        self._t0: Optional[float] = None
        self._last_tick = 0.0

    # -- stream protocol ----------------------------------------------------
    @property
    def samplerate(self):
        return self.inner.samplerate

    @property
    def audio_time(self) -> float:
        return self.frames / self._sr

    def __enter__(self):
        self.inner.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return self.inner.__exit__(exc_type, exc_val, exc_tb)

    def meter(self) -> str:
        lv = list(self.levels) or [0.0]
        return "".join(BARS[int(round(x * (len(BARS) - 1)))] for x in lv)

    def _swap_inner(self):
        try:
            self.inner.__exit__(None, None, None)
        except Exception:
            pass
        self.inner = self.reopen()
        self.inner.__enter__()

    def read(self, frames: int):
        if self.stop.stop or (self.halt is not None and self.halt()):
            raise StopRun
        if self.deadline is not None and self.audio_time >= self.deadline:
            raise StopRun

        now = time.monotonic()
        if self._t0 is None:
            self._t0 = now

        out = None
        for attempt in (0, 1):
            try:
                out = self.inner.read(frames)
                break
            except EndOfAudio:
                if self.reopen is None or attempt == 1:
                    raise StopRun
                self._swap_inner()

        data = out[0] if isinstance(out, tuple) else out
        overflow = bool(out[1]) if isinstance(out, tuple) and len(out) > 1 else False
        arr = np.asarray(data, dtype=np.float32)
        n = arr.shape[0] if arr.ndim else 0
        self.frames += n
        if overflow:
            self.overflows += 1
        if n:
            rms = float(np.sqrt(np.mean(arr * arr)))
            self.levels.append(_level(rms))
            if float(np.max(np.abs(arr))) > 1e-4:
                self.last_signal = self.audio_time

        if self.realtime:
            target = self._t0 + self.audio_time
            while not self.stop.stop:
                delay = target - time.monotonic()
                if delay <= 0:
                    break
                time.sleep(min(delay, 0.05))

        if self.on_tick is not None:
            t = time.monotonic()
            if t - self._last_tick >= self.tick_every:
                self._last_tick = t
                self.on_tick(self)
        return out


# --------------------------------------------------------------------------- #
# References
# --------------------------------------------------------------------------- #
class RefCache:
    """Normalised (16 kHz mono) references plus temp folders, built once per run.

    `all_dir` holds every reference; `loo_dir(i)` holds every reference except
    i. Folders live until close(), so --forever can reuse them every round.
    """

    def __init__(self):
        self.root = Path(tempfile.mkdtemp(prefix="lwake_eval_"))
        self.refs: list[np.ndarray] = []
        self.names: list[str] = []
        self.skipped: list[str] = []
        self.all_dir = self.root / "all"
        self._loo: dict[int, Path] = {}
        self._wake = None

    def load(self, ref_dir: Path):
        for wav in sorted(ref_dir.glob("*.wav")):
            try:
                data, sr = sf.read(wav, dtype="float32")
            except Exception as exc:
                self.skipped.append(f"{wav.name} (unreadable: {exc})")
                continue
            if data.ndim > 1:
                data = data.mean(axis=1)
            if sr != SAMPLE_RATE:
                if librosa is None:
                    self.skipped.append(f"{wav.name} ({sr} Hz, needs librosa to resample)")
                    continue
                data = librosa.resample(data, orig_sr=sr, target_sr=SAMPLE_RATE)
            data = np.asarray(data, dtype=np.float32)
            if data.size == 0:
                self.skipped.append(f"{wav.name} (empty)")
                continue
            self.refs.append(data)
            self.names.append(wav.stem)
        self.all_dir.mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(self.refs):
            sf.write(self.all_dir / f"ref_{i:03d}.wav", r, SAMPLE_RATE)

    def loo_dir(self, held_out: int) -> Path:
        if held_out not in self._loo:
            d = self.root / f"loo_{held_out:03d}"
            d.mkdir(parents=True, exist_ok=True)
            for j, r in enumerate(self.refs):
                if j != held_out:
                    sf.write(d / f"ref_{j:03d}.wav", r, SAMPLE_RATE)
            self._loo[held_out] = d
        return self._loo[held_out]

    def wake_streams(self, rep: Reporter):
        if self._wake is None:
            rep.tick("      preparing augmented wakeword streams…")
            self._wake = build_wake_streams(self.refs, self.names)
        return self._wake

    def close(self):
        shutil.rmtree(self.root, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Wakeword stream construction
# --------------------------------------------------------------------------- #
@dataclass
class WakeStream:
    fold: int
    ref_name: str
    aug: str
    audio: np.ndarray


def pad_audio(audio: np.ndarray, target_length: int) -> np.ndarray:
    if len(audio) >= target_length:
        return audio
    pad_total = target_length - len(audio)
    pad_left = pad_total // 2
    pad_right = pad_total - pad_left
    return np.pad(audio, (pad_left, pad_right), mode="constant")


def add_background_noise(audio: np.ndarray, noise_level: float) -> np.ndarray:
    noise = np.random.randn(len(audio)).astype(np.float32) * noise_level
    return audio + noise


def add_random_padding(audio: np.ndarray, max_pad: int) -> np.ndarray:
    pad = np.random.randint(0, max_pad + 1)
    if pad > 0:
        audio = np.pad(audio, (pad, 0), mode="constant")
    return audio


def build_wake_streams(refs: list[np.ndarray], names: list[str]) -> tuple[list[WakeStream], list[str]]:
    """Original + speed 0.85/1.15 + noise 0.10 + padding 1000 per fold.

    Speed changes need librosa; without it they are skipped (3 augmentations).
    """
    augs: list[tuple[str, Callable[[np.ndarray], np.ndarray]]] = [("original", lambda a: a)]
    if librosa is not None:
        augs.append(("speed_0.85", lambda a: librosa.effects.time_stretch(a, rate=0.85)))
        augs.append(("speed_1.15", lambda a: librosa.effects.time_stretch(a, rate=1.15)))
    augs.append(("noise_0.10", lambda a: add_background_noise(a, 0.10)))
    augs.append(("padding_1000", lambda a: add_random_padding(a, 1000)))

    sil = np.zeros(int(WAKE_SILENCE_S * SAMPLE_RATE), dtype=np.float32)
    streams: list[WakeStream] = []
    for i, held_out in enumerate(refs):
        for aug_name, fn in augs:
            clip = pad_audio(np.asarray(fn(held_out), dtype=np.float32), WAKE_TARGET_SAMPLES)
            audio = np.concatenate([sil, clip, sil]).astype(np.float32)
            streams.append(WakeStream(i, names[i], aug_name, audio))
    return streams, [a for a, _ in augs]


# --------------------------------------------------------------------------- #
# Running listen()
# --------------------------------------------------------------------------- #
def _dist(detection) -> float:
    try:
        return float(detection["distance"])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def run_listen(ref_path: Path, cfg: Settings, stream, callback) -> None:
    """Run listen() until the stream closes. StopRun is the normal way out.

    Assumes listen() lets an exception raised inside `callback` or `stream.read`
    propagate (the original script relied on this too).
    """
    try:
        listen(
            str(ref_path),
            threshold=cfg.threshold,
            method="embedding",
            buffer_size=cfg.buffer_size,
            slide_size=cfg.slide_size,
            confirm_windows=cfg.confirm_windows,
            use_vad=cfg.use_vad,
            callback=callback,
            stream=stream,
        )
    except StopRun:
        pass


def load_music(path: str) -> np.ndarray:
    if librosa is None:
        raise RuntimeError("librosa required for music mode; pip install librosa")
    audio = librosa.load(path, sr=SAMPLE_RATE, mono=True)[0].astype(np.float32)
    if audio.size == 0:
        raise RuntimeError(f"music file is empty: {path}")
    return audio


# --------------------------------------------------------------------------- #
# Modes
# --------------------------------------------------------------------------- #
def run_mode(
    mode: str,
    cache: RefCache,
    cfg: Settings,
    duration: Optional[float],
    audio_file: Optional[str],
    realtime: bool,
    stop: StopFlag,
    sound: SoundCue,
    rep: Reporter,
    style: Style,
    tag: str = "",
) -> ModeResult:
    """Run silence / music / voice through the real listen() loop.

    Every detection is counted (none of these modes stops on a hit).
    `duration` is seconds of audio; None means endless until closed.
    """
    res = ModeResult(mode)
    chunk = int(cfg.slide_size * SAMPLE_RATE)
    reopen = None
    paced = False
    warn_no_signal = False
    show_meter = True

    if mode == "silence":
        inner = InfiniteSilenceStream(duration)
        paced = realtime
        show_meter = False
        label = "feeding silence"
    elif mode == "music":
        rep.tick(f"      {tag}loading music…")
        audio = load_music(audio_file)
        inner = FakeStream(audio, chunk)
        reopen = lambda: FakeStream(audio, chunk)  # noqa: E731  (loops the file)
        paced = realtime
        label = f"playing {Path(audio_file).name}"
    elif mode == "voice":
        inner = open_live_stream(cfg.buffer_size)
        warn_no_signal = True
        label = "waiting for wake word"
    else:
        raise ValueError(f"unknown mode {mode!r}")

    def on_tick(m: MeteredStream):
        clock = fmt_t(m.audio_time) + (f"/{fmt_t(duration)}" if duration else "")
        parts = [f"      {tag}{label}…  {clock}"]
        if show_meter:
            parts.append("level " + m.meter())
        parts.append(f"detections {res.detections}")
        if m.overflows:
            parts.append(f"overruns {m.overflows}")
        if warn_no_signal and m.audio_time >= 3 and m.audio_time - m.last_signal >= 3:
            parts.append("⚠ no signal - mic muted or wrong device?")
        rep.tick("  ".join(parts))

    metered = MeteredStream(inner, stop, deadline=duration, realtime=paced,
                            reopen=reopen, on_tick=on_tick)

    def on_detect(detection, _stream):
        t = metered.audio_time
        res.detections += 1
        res.offsets.append(t)
        plain = f"#{res.detections} @ {fmt_ts(t)}  dist={_dist(detection):.3f}"
        res.events.append(plain)
        rep.line(style.hit(f"      ✔ DETECT {plain}"))
        sound.trigger()

    rep.tick(f"      {tag}starting listener (loading model)…")
    start = time.monotonic()
    run_listen(cache.all_dir, cfg, metered, on_detect)
    res.wall_seconds = time.monotonic() - start
    res.audio_seconds = metered.audio_time
    res.stopped_early = bool(stop.stop and duration is not None
                             and metered.audio_time < duration - 1e-6)
    return res


def leave_one_out_wakeword(
    cache: RefCache,
    cfg: Settings,
    forever: bool,
    stop: StopFlag,
    sound: SoundCue,
    rep: Reporter,
    style: Style,
    quiet: bool = False,
    tag: str = "",
) -> ModeResult:
    """Replay each reference (5 augmentations) against the other references.

    Each stream = 0.5 s silence + padded clip + 0.5 s silence, stopping at the
    first detection. Outcome per stream: HIT (fired at/after clip start), EARLY
    (fired before the clip began, counted as a miss) or MISS (never fired).
    Streams interrupted by Ctrl-C are not counted.
    """
    streams, _aug_names = cache.wake_streams(rep)
    folds = len(cache.refs)
    res = ModeResult("wakeword", folds=folds)
    chunk = int(cfg.slide_size * SAMPLE_RATE)

    rnd = 0
    keep_going = True
    while keep_going and not stop.stop:
        rnd += 1
        res.rounds = rnd
        if forever and not quiet:
            rep.line(style.accent(f"      -- round {rnd} --"))
        for ws in streams:
            if stop.stop:
                break
            box: dict = {"t": None, "d": float("nan")}
            name = f"fold {ws.fold + 1}/{folds} {ws.aug}"
            clip_len = len(ws.audio) / SAMPLE_RATE

            def on_tick(m: MeteredStream, name=name, clip_len=clip_len):
                rep.tick(f"      {tag}{name}  [{ws.ref_name}]  "
                         f"{m.audio_time:.1f}/{clip_len:.1f}s  "
                         f"hits {res.detections}/{res.attempts}")

            metered = MeteredStream(FakeStream(ws.audio, chunk), stop,
                                    halt=lambda box=box: box["t"] is not None,
                                    on_tick=on_tick)

            def on_detect(detection, _stream, box=box, metered=metered):
                if box["t"] is not None:
                    return
                box["t"] = metered.audio_time
                box["d"] = _dist(detection)
                raise StopRun

            rep.tick(f"      {tag}{name}  [{ws.ref_name}]  starting…")
            run_listen(cache.loo_dir(ws.fold), cfg, metered, on_detect)
            res.audio_seconds += metered.audio_time

            if stop.stop and box["t"] is None:
                break  # interrupted mid-stream: not a real miss

            res.attempts += 1
            tally = res.by_aug.setdefault(ws.aug, [0, 0])
            tally[1] += 1
            t = box["t"]
            label = f"{name} [{ws.ref_name}]"
            if t is None:
                res.misses.append(label)
                line = style.bad(f"      ✘ {name}  MISS  (no detection in {metered.audio_time:.1f}s)")
            elif t <= ONSET_S + 1e-6:
                res.early += 1
                res.misses.append(label + " (early)")
                line = style.warn(f"      ! {name}  EARLY  fired at {t:.2f}s, before the clip began "
                                  f"dist={box['d']:.3f}")
            else:
                res.detections += 1
                tally[0] += 1
                lat = t - ONSET_S
                res.latencies.append(lat)
                sound.trigger()
                line = style.ok(f"      ✔ {name}  HIT  dist={box['d']:.3f}  lat={lat:.2f}s")
            if not quiet:
                rep.line(line + style.muted(f"   [{ws.ref_name}]  (hits {res.detections}/{res.attempts})"))
        if not forever:
            keep_going = False

    res.stopped_early = bool(stop.stop)
    return res


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def step_summary(r: ModeResult) -> str:
    if r.mode == "wakeword":
        rate = f"{r.hit_rate * 100:.0f}%" if r.hit_rate is not None else "-"
        lat = f" · median lat {r.median_lat:.2f}s" if r.median_lat is not None else ""
        early = f" · {r.early} early" if r.early else ""
        return (f"      done · {r.attempts} streams · hits {r.detections}/{r.attempts} ({rate})"
                f"{early}{lat}")
    return (f"      done · {r.audio_seconds:.1f}s of audio · {r.detections} detections"
            f" ({r.per_hour:.1f}/h)")


def _verdict(r: ModeResult, style: Style) -> str:
    if r.mode in ("silence", "music"):
        if r.audio_seconds <= 0:
            return style.warn("INCOMPLETE (no audio processed)")
        if r.detections == 0:
            msg = f"PASS: 0 triggers in {r.audio_seconds:.1f}s of audio"
            if r.audio_seconds < SHORT_RUN_S:
                msg += " (short run: not a rate, raise --duration)"
            return style.ok(msg)
        return style.bad(f"FAIL: {r.detections} false alarms ({r.per_hour:.1f}/h)")
    if r.mode == "wakeword":
        if r.attempts == 0:
            return style.warn("INCOMPLETE (no streams completed)")
        rate = r.hit_rate or 0.0
        txt = f"{r.detections}/{r.attempts} hit ({rate * 100:.0f}%)"
        return style.ok(f"PASS: {txt}") if rate >= PASS_RATE else style.bad(f"FAIL: {txt}, need {PASS_RATE * 100:.0f}%")
    return style.muted(f"INFO: {r.detections} detections (no ground truth for live voice)")


def print_report(results: list[ModeResult], threshold: float, style: Style,
                 aborted: bool = False) -> None:
    rule = style.accent("=" * 72)
    print(f"\n{rule}")
    print(style.bold(f"Detection report (threshold {threshold:.3f})"))
    print(rule)
    print(f"{'mode':<10} {'audio s':>9} {'triggers':>10} {'per hour':>10} {'median lat':>11}")
    print(style.accent("-" * 72))
    for r in results:
        name = (r.mode + ("*" if r.stopped_early else "")).ljust(10)
        if r.mode == "wakeword":
            trig, ph = f"{r.detections}/{r.attempts}", "-"
        else:
            trig, ph = str(r.detections), f"{r.per_hour:.1f}"
        lat = f"{r.median_lat:.2f}s" if r.median_lat is not None else "-"
        trig_c, ph_c = trig.rjust(10), ph.rjust(10)
        if r.mode in ("silence", "music") and r.detections > 0:
            trig_c, ph_c = style.bad(trig_c), style.bad(ph_c)
        elif r.mode in ("silence", "music"):
            trig_c, ph_c = style.ok(trig_c), style.ok(ph_c)
        print(f"{name} {r.audio_seconds:>9.1f} {trig_c} {ph_c} {lat:>11}")

    print(rule)
    for r in results:
        print(f"{r.mode:<10} {_verdict(r, style)}")

    # Details
    for r in results:
        if r.mode == "wakeword" and r.by_aug:
            parts = "   ".join(f"{a} {h}/{t}" for a, (h, t) in r.by_aug.items())
            print(style.muted(f"\nwakeword by augmentation: {parts}"))
            if r.rounds > 1 or r.folds:
                print(style.muted(f"rounds started {r.rounds} · folds {r.folds} · early fires {r.early}"))
            if r.misses:
                print(style.muted(f"misses ({len(r.misses)}):"))
                for m in r.misses[:15]:
                    print(style.muted(f"  {m}"))
                if len(r.misses) > 15:
                    print(style.muted(f"  …and {len(r.misses) - 15} more"))
        elif r.events:
            print(style.muted(f"\n{r.mode} detections ({len(r.events)}):"))
            for e in r.events[:10]:
                print(style.muted(f"  {e}"))
            if len(r.events) > 10:
                print(style.muted(f"  …and {len(r.events) - 10} more"))

    notes = []
    if any(r.stopped_early for r in results):
        notes.append("* step ended early (Ctrl-C), numbers cover the audio processed so far")
    if aborted:
        notes.append("run aborted: later steps were not executed")
    for n in notes:
        print(style.warn(n))


def sweep_thresholds(
    cache: RefCache,
    thresholds: list[float],
    cfg: Settings,
    silence_seconds: float,
    stop: StopFlag,
    rep: Reporter,
    err: Style,
    out: Style,
) -> None:
    """Leave-one-out (one round) + synthetic silence at each threshold.

    Silence here runs faster than real time: metrics use audio time, so pacing
    only wastes wall-clock. An interrupted threshold's row is discarded.
    """
    n = len(thresholds)
    print(f"\n{out.accent('Threshold sweep')}  thresholds={thresholds}  "
          f"({silence_seconds:.0f}s silence per threshold)")
    print(out.muted(f"{'thresh':>7}  {'hits':>9}  {'hit %':>6}  {'false/hr':>9}  {'median lat':>10}"))
    done = 0
    for i, t in enumerate(thresholds, 1):
        if stop.stop:
            break
        c = replace(cfg, threshold=t)
        tag = f"[{i}/{n}] thr {t:.3f} · "
        rep.line(err.bold(f"[{i}/{n}] threshold {t:.3f}"))
        pos = leave_one_out_wakeword(cache, c, False, stop, NO_SOUND, rep, err, quiet=True, tag=tag)
        if stop.stop:
            break
        neg = run_mode("silence", cache, c, silence_seconds, None, False, stop, NO_SOUND, rep, err, tag=tag)
        if stop.stop:
            break
        rep.clear()
        lat = f"{pos.median_lat:.2f}s" if pos.median_lat is not None else "-"
        ph = neg.per_hour
        ph_str = (out.bad if ph > 0 else out.ok)(f"{ph:.1f}".rjust(9))
        hits = f"{pos.detections}/{pos.attempts}".rjust(9)
        hits = (out.ok if pos.detections else out.bad)(hits)
        pct = f"{(pos.hit_rate or 0) * 100:.0f}".rjust(6)
        print(f"{t:>7.3f}  {hits}  {pct}  {ph_str}  {lat:>10}", flush=True)
        done += 1
    rep.clear()
    if done < n:
        print(out.warn(f"sweep stopped after {done}/{n} thresholds (interrupted row discarded)"))


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate wake word detection quality")
    parser.add_argument("--references", required=True, help="Folder of reference WAVs")
    parser.add_argument("--mode", choices=MODES + ("all", "sweep"), default="all")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--confirm-windows", type=int, default=2)
    parser.add_argument("--no-vad", action="store_true")
    parser.add_argument("--buffer-size", type=float, default=1.0)
    parser.add_argument("--slide-size", type=float, default=0.5)
    parser.add_argument("--duration", type=float, default=10.0,
                        help="Seconds of audio per silence/music/voice step (default 10; 0 = endless)")
    parser.add_argument("--audio-file", help="Audio file for music mode (--music-file wins)")
    parser.add_argument("--music-file", help="Music file for music mode")
    parser.add_argument("--forever", action="store_true", help="wakeword: repeat rounds until closed")
    parser.add_argument("--sweep", help="Comma-separated thresholds, e.g. 0.15,0.175,0.2")
    parser.add_argument("--sound", default=DEFAULT_SOUND, help="Sound file played on detection")
    parser.add_argument("--color", choices=["auto", "always", "never"], default="auto")
    return parser


def plan_modes(mode_arg: str, cache: RefCache, music_file: Optional[str]) -> tuple[list[str], list[str]]:
    wanted = list(MODES) if mode_arg == "all" else [mode_arg]
    planned, skipped = [], []
    for m in wanted:
        why = None
        if m == "music":
            if not music_file:
                why = "no --music-file / --audio-file"
            elif not Path(music_file).is_file():
                why = f"file not found: {music_file}"
            elif librosa is None:
                why = "librosa not installed"
            elif FakeStream is None:
                why = "benchmark.streaming not importable"
        elif m == "wakeword":
            if FakeStream is None:
                why = "benchmark.streaming not importable"
            elif len(cache.refs) < 2:
                why = "needs at least 2 references"
        (skipped if why else planned).append(f"{m} ({why})" if why else m)
    return planned, skipped


def describe(mode: str, duration: Optional[float], music_file: Optional[str],
             cache: RefCache, forever: bool) -> str:
    span = f"{duration:.0f}s of audio" if duration else "endless, Ctrl-C to finish"
    if mode == "silence":
        return f"synthetic silence, real-time, {span}"
    if mode == "music":
        return f"{Path(music_file).name}, loops if shorter, {span}"
    if mode == "voice":
        return f"mic open ({mic_name()}). Say the wake word. {span}"
    n_aug = 5 if librosa is not None else 3
    rep_txt = ", repeating rounds until Ctrl-C" if forever else ""
    return f"leave-one-out, {len(cache.refs)} folds × {n_aug} augmentations{rep_txt}"


def main(argv=None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    err = make_style(args.color, sys.stderr)
    out = make_style(args.color, sys.stdout)
    rep = Reporter(err)

    thresholds = None
    if args.sweep:
        try:
            thresholds = [float(x) for x in args.sweep.split(",") if x.strip()]
        except ValueError:
            parser.error("--sweep must be comma-separated numbers, e.g. 0.15,0.175,0.2")
    if args.mode == "sweep" and not thresholds:
        parser.error("--mode sweep needs --sweep THRESHOLDS")
    if thresholds is None and args.mode == "sweep":
        thresholds = []

    ref_dir = Path(args.references)
    if not ref_dir.exists():
        rep.line(err.bad(f"References folder not found: {ref_dir}"))
        return 1

    cfg = Settings(args.threshold, args.confirm_windows, not args.no_vad,
                   args.buffer_size, args.slide_size)
    duration = args.duration if args.duration > 0 else None
    music_file = args.music_file or args.audio_file
    sound = SoundCue(args.sound, True)

    cache = RefCache()
    stop: Optional[StopFlag] = None
    try:
        rep.line(err.muted("loading references…"))
        cache.load(ref_dir)
        if not cache.refs:
            rep.line(err.bad(f"No usable .wav references in {ref_dir}"))
            return 1

        skipped_txt = f"{len(cache.skipped)} skipped"
        rep.line(err.bold("lwake eval") +
                 f" · {len(cache.refs)} refs loaded ({skipped_txt}) · threshold {cfg.threshold:.3f}"
                 f" · VAD {'on' if cfg.use_vad else 'off'} · confirm {cfg.confirm_windows}"
                 f" · buffer {cfg.buffer_size}s / slide {cfg.slide_size}s")
        for s in cache.skipped:
            rep.line(err.warn(f"  skipped: {s}"))
        if sound.enabled:
            rep.line(err.muted(f"sound cue: on ({args.sound})"))
        else:
            rep.line(err.muted(f"sound cue: off ({args.sound} not found)"))

        stop = StopFlag()

        # ---- sweep ------------------------------------------------------- #
        if thresholds:
            if FakeStream is None or len(cache.refs) < 2:
                rep.line(err.bad("sweep needs benchmark.streaming and at least 2 references"))
                return 1
            sil = duration if duration else 10.0
            if duration is None:
                rep.line(err.warn("--duration 0 (endless) is not valid for a sweep; using 10s silence"))
            rep.line(err.muted(f"plan: sweep {len(thresholds)} thresholds (Ctrl-C stops the sweep)"))
            sweep_thresholds(cache, thresholds, cfg, sil, stop, rep, err, out)
            return 0

        # ---- normal modes ------------------------------------------------ #
        planned, skipped = plan_modes(args.mode, cache, music_file)
        for s in skipped:
            rep.line(err.warn(f"skipping {s}"))
        if not planned:
            rep.line(err.bad("nothing to run"))
            return 1
        rep.line(err.muted("plan: " + " → ".join(planned) +
                           f"   (Ctrl-C ends the current step; twice within {DOUBLE_CTRL_C_S}s aborts all)"))

        results: list[ModeResult] = []
        failures = 0
        for idx, mode in enumerate(planned, 1):
            if stop.abort:
                break
            stop.next_step()
            rep.phase(idx, len(planned), mode, describe(mode, duration, music_file, cache, args.forever))
            try:
                if mode == "wakeword":
                    res = leave_one_out_wakeword(cache, cfg, args.forever, stop, sound, rep, err)
                else:
                    res = run_mode(mode, cache, cfg, duration, music_file, True,
                                   stop, sound, rep, err)
            except Exception as exc:
                rep.line(err.bad(f"      ✘ {mode} failed: {type(exc).__name__}: {exc}"))
                failures += 1
                continue
            results.append(res)
            rep.line(err.muted(step_summary(res)))
            if stop.stop:
                more = idx < len(planned) and not stop.abort
                hint = f" (Ctrl-C twice within {DOUBLE_CTRL_C_S}s aborts the whole run)" if more else ""
                rep.line(err.warn(f"      ■ ended by Ctrl-C{hint}"))

        rep.clear()
        aborted = stop.abort
        if aborted:
            rep.line(err.warn("run aborted, reporting what was gathered"))
        if not results:
            rep.line(err.warn("[closed before completion, no report]"))
            return 1
        print_report(results, cfg.threshold, out, aborted)
        return 1 if failures else 0
    except KeyboardInterrupt:
        rep.line(err.warn("interrupted"))
        return 130
    finally:
        if stop is not None:
            stop.restore()
        cache.close()


if __name__ == "__main__":
    raise SystemExit(main())
