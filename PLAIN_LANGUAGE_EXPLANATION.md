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
The system doesn't process all audio at once. It keeps a **1-second rolling buffer** and every 0.25 seconds (the "slide"), it:
- Extracts the fingerprint from the current buffer
- Runs DTW against all 3 reference fingerprints
- If any distance is below the **threshold (0.175)**, it's a detection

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
| **DTW `backtrack=False`** | Skip computing the alignment path; only compute the distance | ~5-10% faster DTW |
| **In-place buffer shift** | Replace `np.roll` (allocates new array) with slice assignment | Eliminates allocation every 0.25s |
| **Lazy imports** | `import lwake` no longer loads `torch` or `sounddevice` — only loads what you actually use | Startup ~0.5ms, no heavy deps unless needed |

**Result**: ~50% faster median processing (8.3s → 5.5s for 512 test clips), 33% lower real-time factor.

### False-Alarm Guards

| Guard | What It Does | Result |
|-------|--------------|--------|
| **Full-buffer-only scoring** | Only run DTW when buffer is 100% real audio (not zeros from startup/refill) | Eliminates startup/refill false alarms |
| **Confirm windows (`--confirm-windows=2`)** | Require 2 consecutive matching windows before triggering | Eliminates single-window flukes |
| **VAD gate (`--no-vad` to disable)** | Skip DTW entirely on windows with no speech detected | Saves compute on silence |

**Result**: With `confirm_windows=2`, false alarms dropped to 0 on test data (though this also missed some positives — so default remains 1). VAD works but needs `torch` installed.

### Correctness & Quality

- **DTW parity**: New `backtrack=False` matches old scores to within 1e-12 (verified on all 9 reference pairs)
- **Score parity**: `compare` command returns identical distances before/after (delta = 0)
- **All 16 tests pass**: Cover DTW correctness, buffer logic, confirm windows, VAD gating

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
- **Speed**: 1.5x faster median (8.3s → 5.5s), 33% lower real-time factor
- **False alarms**: Same rate (10.1/hr), but guards available to reduce
- **Positive detection**: 15/15 maintained
- **Startup**: `import lwake` no longer loads torch (0.5ms vs ~2s)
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