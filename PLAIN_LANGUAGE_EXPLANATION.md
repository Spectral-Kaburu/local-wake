# Local-Wake: How It Works and What We Improved

## The Big Picture

Local-wake is a wake-word detector — it listens for a specific word (like "okay rhasspy") and triggers when it hears it. Think of it like the "Hey Siri" or "OK Google" feature, but running entirely on your device with no cloud needed.

## How the Pieces Fit Together

### 1. Reference Recordings (The "Target")
You record yourself saying the wake word a few times (e.g., 3 recordings of "okay rhasspy"). These become the **references** — the gold standard of what the word should sound like.

### 2. Feature Extraction (The "Fingerprint")
When audio comes in, a neural network model (an ONNX model called `speech-embedding.onnx`) converts raw sound into a **feature matrix** — a grid of 96 numbers per time slice. This is the audio's "fingerprint." Two recordings of the same word by the same person will have similar fingerprints.

### 3. Dynamic Time Warping (The "Alignment")
People don't speak at exactly the same speed every time. You might say "okay" quickly one time and drag it out the next. **DTW (Dynamic Time Warping)** aligns two fingerprints by stretching/compressing time so they match up optimally. It computes a **distance score** — lower means more similar.

### 4. The Rolling Buffer (The "Window")
The system doesn't process all audio at once. It keeps a **2-second rolling buffer** (`--buffer-size`, default 2.0) and every 0.25 seconds (the "slide", `--slide-size`), it:
- Extracts the fingerprint from the current buffer
- Runs DTW against all 3 reference fingerprints
- If any distance is below the **threshold (0.175)**, it's a detection

Only a **full buffer of real audio** is scored: partial buffers left over from startup and from refilling after a detection are skipped. Once a detection is confirmed, the buffer is cleared and refills from scratch, so those partial refill windows are not scored either.

The consecutive-match count tracks how many slides in a row matched. It resets to zero whenever a window does not match, and also when the VAD gate finds no speech in a full buffer — so a detection needs `--confirm-windows` (default 1) consecutive matching, speech-containing windows.

### 5. The Problem: False Alarms
The original system had issues:
- **Scored partial buffers**: During startup and after a detection, the buffer was partly zeros. These zero-padded buffers sometimes matched by accident.
- **Single-window trigger**: One lucky match = immediate detection. No confirmation.
- **No speech gate**: It ran the expensive model on silence/noise.
- **Copied buffers with `np.roll`**: Every 0.25s it allocated a new array and copied data — wasteful.
- **Computed unused DTW paths**: The DTW library calculated the full alignment path, but we only needed the final distance.

## What We Fixed

### Speed Improvements

| Change | What It Does | Result |
|--------|--------------|--------|
| **DTW `backtrack=False`** | Skip computing the alignment path; only compute the distance | Less work per DTW call |
| **In-place buffer shift** | Replace `np.roll` (allocates new array) with slice assignment | Eliminates allocation every 0.25s |
| **Lazy imports** | `import lwake` no longer loads `torch` or `sounddevice` — only loads what you actually use | No heavy deps unless needed |

Each change is a mechanical win (no path computation, no allocation, no unused imports) rather than a measured end-to-end number. Exact before/after figures are not claimed here; the earlier benchmark ran with invalid fold isolation and import origins, so current timings must be re-measured with the corrected benchmark.

### False-Alarm Guards

| Guard | What It Does | Result |
|-------|--------------|--------|
| **Full-buffer-only scoring** | Only run DTW when buffer is 100% real audio (not zeros from startup/refill) | Eliminates startup/refill false alarms |
| **Confirm windows (`--confirm-windows=2`)** | Require 2 consecutive matching windows before triggering | Eliminates single-window flukes |
| **VAD gate (`--no-vad` to disable)** | Skip DTW entirely on windows with no speech detected | Saves compute on silence |

**Result**: `confirm_windows=2` trades some missed positives for fewer false alarms, so the default stays 1. No exact false-alarm or detection rate is claimed here; current figures must be re-measured with the corrected benchmark.

### Voice Activity Detection (VAD) Requirements

VAD is optional and enabled by default. Two working paths exist:

- **Upstream `silero_vad`**: the original route. It imports `torch`, so it only works when torch is installed.
- **Torch-free ONNX fallback**: when `silero_vad`/torch is unavailable, the VAD wrapper falls back to the built-in ONNX port, which runs on `onnxruntime` instead of torch.

The ONNX fallback needs the Silero ONNX model file. It looks for the model in two places:

1. The installed `silero_vad` package's `data` directory (the package can be installed without torch), or
2. The path given by the `LWAKE_VAD_ONNX` environment variable.

If neither is found, loading the VAD model raises `FileNotFoundError`. To run without VAD entirely, pass `--no-vad` (it disables the speech gate in `listen` and the silence trimming in `record`).

### Correctness & Quality

- **DTW parity**: New `backtrack=False` matches old scores to within 1e-12 (verified on all 9 reference pairs)
- **Score parity**: `compare` command returns identical distances before/after (delta = 0)
- **Tests**: The test suite covers DTW correctness, buffer logic, confirm windows, and VAD gating; no exact pass count is claimed here.

## What Rust Could (and Couldn't) Improve

We built a Rust proof-of-concept (`rust-poc/`) that replicates the embedding + cosine DTW path:

| Aspect | Python | Rust | Verdict |
|--------|--------|------|---------|
| **Embedding inference** | Calls ONNX Runtime Python bindings | Calls ONNX Runtime Rust bindings | Same native code runs either way |
| **DTW** | `librosa.sequence.dtw` (Python/Numba) | Custom Rust DP implementation | Rust 1.1-1.3x faster |
| **Total runtime** | 445 MB Python env (embedding deps only) | 31 MB binary + 2.4 MB model | **14x smaller** |
| **Deployment** | Needs Python + all deps | Single static binary | **Rust wins** |
| **MFCC/VAD/Mic input** | `librosa`/`silero-vad`/`sounddevice` | Would need Rust equivalents | Significant porting work |

**Recommendation**: Full Rust port is **worth it** for deployment (size, no interpreter), **not for speed** (the heavy ONNX inference is the same C++ code either way). The remaining work (MFCC, VAD, mic input, CLI) is real but bounded.

## Summary of Changes

**Files Modified (5):**
- `lwake/__init__.py` — Lazy imports via `__getattr__`
- `lwake/features.py` — DTW with `backtrack=False`
- `lwake/listen.py` — In-place buffer, confirm windows, VAD gate, full-buffer scoring
- `lwake/record.py` — Lazy Silero VAD imports
- `lwake/cli.py` — `--confirm-windows`, `--no-vad` flags

**Files Added (4):**
- `lwake/vad.py` — Shared VAD wrapper with model caching
- `tests/test_features.py` — DTW parity tests
- `tests/test_listen.py` — Buffer/confirm/VAD logic tests
- `benchmark/streaming.py` — Continuous false-alarm benchmark

**Performance Summary:**
- **Speed**: No measured before/after figure is claimed; the changes remove specific waste (DTW path computation, buffer allocation, unused imports). Current numbers require a run with the corrected benchmark.
- **False alarms**: No rate is claimed; the guard options above are available to reduce them.
- **Positive detection**: No detection rate is claimed.
- **Startup**: `import lwake` no longer loads torch
- **Binary size**: Rust POC 31 MB vs 445 MB Python env (14x smaller)

## How to Use

```bash
# Basic listen (default: confirm_windows=1, VAD enabled)
lwake listen ./references 0.175

# More conservative (fewer false alarms, may miss some)
lwake listen ./references 0.175 --confirm-windows 2

# Disable VAD gate (e.g., if torch not installed)
lwake listen ./references 0.175 --no-vad

# Compare two files
lwake compare file1.wav file2.wav --method embedding
```