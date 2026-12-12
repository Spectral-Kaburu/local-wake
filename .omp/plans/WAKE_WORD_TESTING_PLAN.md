# Wake Word Recording & Testing Plan

## Context
User wants two CLI scripts:
1. **Recording script** — Record multiple wake word samples, trim silence, compute pairwise distances, report if samples are consistent (normal range) or need re-recording
2. **Testing script** — Evaluate detection quality using recorded samples against negative audio

Both build on existing `lwake.record`, `lwake.compare`, `lwake.listen`, and `lwake.features`.

## Approach

### Script 1: `record_wake_word.py` (Interactive Recording & Consistency Check)

**Location**: `/home/spectre/random/local-wake/record_wake_word.py`

**Behavior**:
1. Prompt for wake word phrase and output folder
2. Record N samples (default 5, user-configurable) with VAD trim + padding
3. After each recording, compute distance to all previous samples
4. Show running stats: min/max/mean/std of distances
5. Flag if any distance > threshold (default 0.25, user-configurable)
6. Summary at end: "All samples consistent" or "Sample X outlier — consider re-recording"
6. Save trimmed WAVs to folder with timestamps

**Reuse**: `lwake.record.record`, `lwake.compare.compare`, `lwake.features.extract_embedding_features`

**New logic**: Pairwise distance matrix, outlier detection, interactive prompts

### Script 2: `test_detection.py` (Live Detection Quality Evaluation)

**Location**: `/home/spectre/random/local-wake/test_detection.py`

**Behavior**:
1. Load reference folder (user's recorded wake words)
2. Run **live microphone test** with configurable modes:
   - **Silence test**: Record N seconds of silence → count false triggers
   - **Music test**: Play user-provided music file → count false triggers
   - **Voice test**: User speaks non-wake-word phrases → count false triggers
   - **Wake word test**: User says the wake word → count true positives (leave-one-out)
3. Each mode runs the real `listen()` loop with a live `sounddevice.InputStream`
4. Report per-mode: triggers detected, false alarm rate, latency
5. Optional: `--threshold` sweep to find optimal operating point

**Reuse**: `lwake.listen.listen` (with live `stream` parameter), `lwake.features.extract_embedding_features`

**New logic**: Live microphone loop per mode, mode switching, summary report

### Script 3: `record_wake_word.py` — Updated to support live confirmation

After recording samples, optionally run a quick live test:
- Prompt: "Say the wake word now to verify detection..."
- Run `listen()` for 10s, report if detected
- If not detected: suggest re-recording

## Critical Files & Anchors

| File | Symbol/Region | Reason |
|------|---------------|--------|
| `lwake/record.py` | `record()`, `trim_silence_with_vad()` | Core recording + VAD trim |
| `lwake/compare.py` | `compare()` | Pairwise distance computation |
| `lwake/features.py` | `extract_embedding_features()` | Feature extraction for distances |
| `lwake/listen.py` | `listen()` | Real-time detection loop; accepts `stream` parameter for live mic |
| `benchmark/streaming.py` | `run_positive_test()`, `run_negative_test()` | Evaluation harness patterns |

## Verification

### Script 1: Record & Check
```bash
cd /home/spectre/random/local-wake
python record_wake_word.py --phrase "okay rhasspy" --output ./my_refs --samples 5 --threshold 0.25
# Expect: Records 5 WAVs, prints distance matrix, flags outliers, optionally runs live verify
```

### Script 2: Live Test Detection
```bash
cd /home/spectre/random/local-wake
python test_detection.py --references ./my_refs --threshold 0.175
# Interactive menu: 1) Silence test  2) Music test  3) Voice test  4) Wake word test  5) All
# Expect: Per-mode trigger counts, false alarm rates, latency
```

## Assumptions & Contingencies

- **VAD availability**: If `silero_vad` missing, fall back to no-trim mode with warning (existing `--no-vad` pattern)
- **ONNX model**: `speech-embedding.onnx` must exist in project root or be downloadable
- **Live microphone**: Requires `sounddevice` and working audio input; if unavailable, skip live modes with warning
- **Music test**: User provides `--music-file` path (MP3/WAV/OGG via `soundfile`); if not provided, skip music test
- **Threshold defaults**: Embedding DTW distance 0.175 is current listen default; outlier flag at 0.25
- **Interactive vs batch**: Script 1 is interactive; Script 2 is interactive menu. Add `--mode all` for batch run.