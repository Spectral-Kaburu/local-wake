# Rust feasibility, efficiency, and false alarms

## Context
The user wants a worker-led test of a Rust port, lead-led work on speed and false alarms, and a final explanation in plain language. The package is small, but `listen` reruns the complete 2-second audio model every 0.25 seconds, copies its buffer with `np.roll`, calculates an unused DTW alignment path, and triggers on one low score from any reference. The current benchmark chooses and evaluates a threshold on the same pairwise distances and does not measure continuous background audio; the Qualcomm data is absent and the system Python has no `onnxruntime`. Finish with a runnable Rust proof of concept and report, measured Python improvements that do not reduce positive detection on the test set, before/after speed and false-alarm figures, and a jargon-free account of how recording, feature extraction, matching, listening, and evaluation work.

Base revision: `c7afdec` on `main` (`v0.1.2`). Main working directory: `/home/spectre/random/local-wake`. Lead/report address: `t221`.

## Approach

### 1. Start the independent Rust feasibility worker first
Create the scratch directory and an isolated worktree, then confirm its base:

```bash
cd /home/spectre/random/local-wake
mkdir -p /tmp/agent-runs/w1-rust-feasibility
git worktree add ../local-wake-w1-rust-feasibility -b agent/w1-rust-feasibility
git -C ../local-wake-w1-rust-feasibility rev-parse HEAD  # must print c7afdec...
```

Write `/tmp/agent-runs/w1-rust-feasibility/task.md` with this complete brief:

```text
Goal: prove with executable code whether local-wake's default embedding + cosine-DTW path can be reproduced in Rust, and measure it against the Python base revision. This is a feasibility proof, not a full port.

Workspace: /home/spectre/random/local-wake-w1-rust-feasibility at base c7afdec.
You own ONLY RUST_FEASIBILITY.md and rust-poc/** in that worktree. Do not modify existing Python files, the ONNX model, examples, or project manifests. Put Python environments, downloaded files, and temporary output under /tmp/agent-runs/w1-rust-feasibility. Follow the worker and per-file commit protocol.

Build a small Rust CLI using maintained crates for ONNX Runtime CPU inference, 16 kHz mono PCM WAV input, arrays, and cosine DTW. Reuse the existing lwake/models/speech-embedding.onnx and examples/okay-rhasspy/*.wav; do not substitute another model. Keep MFCC, microphone capture, Silero recording/VAD, and a Python-compatible library API out of the proof, but assess their porting cost in the report.

Provide these exact entry points, runnable from the worktree root:
1. /tmp/agent-runs/w1-rust-feasibility/venv/bin/python rust-poc/check_parity.py
   - Create a Python 3.12 environment at that path and install the base project into it.
   - Compare all three Python and Rust embedding matrices and all nine ordered reference-pair distances against lwake.features on the bundled WAVs.
   - Exit nonzero on a shape mismatch, non-finite value, maximum absolute embedding difference > 1e-4, or maximum absolute normalized-distance difference > 1e-5.
   - Print each maximum difference and the compared shapes.
2. /tmp/agent-runs/w1-rust-feasibility/venv/bin/python rust-poc/benchmark.py --windows 32 --repeats 5
   - Warm up both implementations, then time the same embedding + all-reference DTW work on identical 1-second, 16 kHz windows.
   - Build the deterministic source stream by concatenating the three bundled WAVs in filename order with 0.25 seconds of zeros between them, repeating that sequence as needed. Take 32 one-second windows beginning 0.25 seconds apart, and compare each against all three original references.
   - Use one warmup and five measured repetitions of those 32 windows for each language; print every repetition and the median. Do not include package installation, compilation, or interpreter startup in the timed section.
3. cargo test --manifest-path rust-poc/Cargo.toml
   - Cover at least cosine distance and DTW versus a small hand-calculated case.

Write RUST_FEASIBILITY.md with: exact dependency/crate versions; model input/output facts established by running it; parity results; all timing results; peak memory if measurable; release binary size AND required ONNX Runtime shared-library/model size (never present the bare executable as the whole runtime); total Python environment versus Rust runtime on-disk footprint using the same model and excluding build caches; remaining work for MFCC, recording/VAD, microphone input, CLI and public API; limitations; and a yes/no recommendation for a full port. Distinguish measured facts from estimates. If a dependency or network prevents execution, report the exact blocker rather than claiming the port is impossible.

Acceptance: all three commands above pass; parity tolerances hold; the report contains no unsupported full-port claims; every owned file is committed one file per commit and the worktree is clean.
Report: hc send t221 "STATUS: DONE | <one-line result> | file: RUST_FEASIBILITY.md"
If blocked: hc send t221 "STATUS: BLOCKED | <exact blocker> | needs: <what is needed>"
```

Launch and check delivery; do not wait for the result:

```bash
hc run --bg --name w1-rust-feasibility --cwd /home/spectre/random/local-wake-w1-rust-feasibility omp --model moonshot/kimi-k3.1-pro --thinking high "Read /tmp/agent-runs/w1-rust-feasibility/task.md and execute it exactly."
hc get w1-rust-feasibility --json  # first_message.sent must be true
```

If delivery is false, use `hc read w1-rust-feasibility`, fix the launch cause, and do not blindly resend. End that turn with the delegation summary (worker, Step 5 Preview template, owned files, acceptance commands, base/worktree). The worker's report will arrive as the next input; do not poll or use `hc wait`.

### 2. Verify and independently review the Rust proof
On DONE, inspect the actual report and diff, check that every changed path is `RUST_FEASIBILITY.md` or `rust-poc/**`, and run from the worker worktree:

```bash
git diff --stat c7afdec..HEAD
git diff --name-only c7afdec..HEAD
cargo test --manifest-path rust-poc/Cargo.toml
/tmp/agent-runs/w1-rust-feasibility/venv/bin/python rust-poc/check_parity.py
/tmp/agent-runs/w1-rust-feasibility/venv/bin/python rust-poc/benchmark.py --windows 32 --repeats 5
```

Spawn `rev-rust` using `reviewer` to review the commits `c7afdec..HEAD`, every commit message against its diff, the parity/timing methodology, the exact acceptance commands above, and findings written to `/tmp/agent-runs/rev-rust/findings-r1.md`, reporting to `t221`. Check first-message delivery and end the turn.

On FAIL, send the worker only the findings path, repeat the worker commit gate, and have the same reviewer recheck the new range; maximum two rounds. Do not kill/remove a working or unreported child. After verified PASS, idle worker/reviewer states, and no live committer or helper, clean up only the owned reviewer/worker terminals. Keep `../local-wake-w1-rust-feasibility` and branch `agent/w1-rust-feasibility` for the user to inspect; do not merge the proof into `main`.

### 3. Add a continuous listening benchmark and capture the untouched baseline
Create a detached baseline worktree so later comparisons always run the original production code without stashing or switching branches:

```bash
cd /home/spectre/random/local-wake
git worktree add --detach ../local-wake-baseline c7afdec
mkdir -p /tmp/agent-runs/local-wake-python
uv venv --python 3.12 /tmp/agent-runs/local-wake-python/venv
uv pip install --python /tmp/agent-runs/local-wake-python/venv -e .
```

Download only the 112,563,277-byte Speech Commands test archive into `/tmp`, verify SHA-256 `cc2a00c1147c2254e9be3fa0f779d8c17421dc349b86366567a8edfa9acd51df`, and extract it under `/tmp/agent-runs/local-wake-python/speech-commands`:

```bash
curl --fail -L https://download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz -o /tmp/agent-runs/local-wake-python/speech_commands_test_set_v0.02.tar.gz
printf '%s  %s\n' cc2a00c1147c2254e9be3fa0f779d8c17421dc349b86366567a8edfa9acd51df /tmp/agent-runs/local-wake-python/speech_commands_test_set_v0.02.tar.gz | sha256sum -c -
mkdir -p /tmp/agent-runs/local-wake-python/speech-commands
tar -xzf /tmp/agent-runs/local-wake-python/speech_commands_test_set_v0.02.tar.gz -C /tmp/agent-runs/local-wake-python/speech-commands
```

Add `benchmark/streaming.py`; no existing file exercises the real `listen` loop or measures false alarms over time. Reuse `apply_speed_change`, `add_background_noise`, `add_random_padding`, and `pad_audio` from `benchmark/benchmark.py`. Its command is:

```bash
PYTHONPATH=<production-tree>:/home/spectre/random/local-wake \
  /tmp/agent-runs/local-wake-python/venv/bin/python -m benchmark.streaming \
  --negative-root /tmp/agent-runs/local-wake-python/speech-commands \
  --negative-limit 128 --repeats 5 --output /tmp/agent-runs/local-wake-python/baseline.json
```

Implement the harness exactly as follows:

- Call `lwake.listen.listen` with `threshold=0.175`, `buffer_size=1.0`, `slide_size=0.25`, an in-memory stream, and a recording callback. These are the documented example settings; do not fit a new threshold.
- A fake stream exposes `samplerate=16000`, returns mono chunks shaped `(samples, 1)`, and raises a private end-of-audio exception when exhausted. The harness catches only that exception. Detection callbacks record events and return so evaluation continues.
- Positive test: three leave-one-recording-out folds using `examples/okay-rhasspy`; two originals are references and the held-out recording is the positive. For each fold evaluate five versions: original, speed 0.85, speed 1.15, noise level 0.10, and random padding capped at 1000 samples. Use seed 1337, pad to 12400 samples, and surround each positive with 0.5 seconds of silence. Record detected/total out of 15 and all duplicate events.
- Negative test: recursively load WAVs with `librosa.load(path, sr=16000, mono=True)`. Interleave sorted files round-robin across top-level label directories so a small limit does not select only one word; insert 0.25 seconds of zeros between clips. Treat every event as a false alarm. Record count, audio seconds, and `detections * 3600 / audio_seconds`.
- Timing: warm up once, then run the identical negative stream five times. Save every wall time, their median, and `median_wall_seconds / negative_audio_seconds`. Include positive results and negative events from the first measured run. Write JSON with keys `positive_detected`, `positive_total`, `duplicate_positive_events`, `negative_detections`, `negative_audio_seconds`, `false_alarms_per_hour`, `repeat_wall_seconds`, `median_wall_seconds`, and `real_time_factor`. Missing/empty `--negative-root` is a command error; never silently substitute generated negatives.
- Run baseline with `PYTHONPATH=/home/spectre/random/local-wake-baseline:/home/spectre/random/local-wake`. The baseline tree supplies `lwake` and `benchmark.benchmark`; the main tree supplies only the new `benchmark.streaming` module.

Profile 16 negative clips and one repetition with `python -m cProfile -s tottime` to identify model, DTW, and buffer costs. If the 128-clip baseline has fewer than five false alarms, double `--negative-limit` (256, 512, 1024, 2048, 4890) until it has at least five; use that same limit for every later run. If the full set still has fewer than five, use all 4890 and report absolute counts without claiming a statistically strong rate reduction.

If the verified Speech Commands download is unreachable, use `https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/refs/heads/master`, extract its `recordings` directory as `--negative-root`, and label the result `spoken-digit negatives`; `librosa.load` performs the required 8 kHz to 16 kHz conversion. If both downloads fail, use reversed bundled wake recordings plus deterministic silence/noise, label the result `synthetic negatives`, and do not claim real-world false-alarm performance.

### 4. Make score-preserving speed changes, measuring each one
Keep the public detection JSON and normalized-distance formula unchanged.

1. In `lwake/features.py::dtw_cosine_normalized_distance`, call `librosa.sequence.dtw(..., metric='cosine', backtrack=False)` and discard no computed path because none is requested. Librosa 0.10+ returns the cost matrix directly when backtracking is disabled; use `result[0] if isinstance(result, tuple) else result` so older dependency resolutions that return `(matrix, None)` retain the same behavior. Continue returning `cost_matrix[-1, -1] / (features1.shape[1] + features2.shape[1])`. Compare against the default backtracking call for deterministic embedding and MFCC-shaped inputs; scores must match within `1e-12` for finite valid alignments.
2. In `lwake/listen.py`, replace `np.roll` and its new array with an overlapping in-place slice move followed by copying only the new chunk. Keep a preallocated `np.float32` buffer. For a chunk larger than the buffer, retain only its newest `buffer_size_samples`; for an empty chunk, skip processing. Add `buffered_samples`, incremented by real samples and capped at buffer length, for the next step. Use `audio_buffer.fill(0)` after detection rather than allocating another array.
3. Replace eager imports in `lwake/__init__.py` with module-level `__getattr__` lazy loading for exactly `record`, `compare`, and `listen`; keep `__all__ = ["record", "compare", "listen"]`, return the same function objects on attribute access, cache each loaded function in `globals()`, and raise `AttributeError` for every other missing name. This prevents initial `import lwake` from importing recording/VAD dependencies; each command then loads only what its selected behavior needs. Do not change dependency declarations.

Add `tests/test_features.py` with one embedding-shaped and one MFCC-shaped deterministic matrix pair. Assert that `dtw_cosine_normalized_distance` matches the same manual normalization of `librosa.sequence.dtw(..., backtrack=True)` within `1e-12` for finite valid alignments, so the general unittest command checks the score contract.

For each speed-only edit, use five repetitions and the same baseline worktree/data. A retained speed win must reduce the relevant median by at least 5% and by more than `max(abs(t - median(t)))` from both baseline and candidate repetition sets; otherwise revert that edit. Measure DTW with `timeit.repeat` on precomputed real features so a useful local win is not hidden by model time. Measure startup in five fresh processes and verify that `import lwake` no longer puts `torch` in `sys.modules`. Re-run score parity after the DTW edit.

### 5. Add false-alarm guards test-first, in separate behavior changes
Create `tests/test_listen.py` using `unittest`, a deterministic fake stream, a stubbed support set, and stubbed feature/distance/VAD boundaries. Drive the public `listen` function and assert emitted events, not internal call counts. The old code must fail each new-behavior test for the stated reason.

1. **Do not score zero-padded startup/refill buffers.** In `listen`, score only when `buffered_samples == buffer_size_samples`. After a callback, clear the buffer, set `buffered_samples = 0`, reset confirmation state, and break reference comparison. Tests: (a) a distance of zero for a partially zero-filled first buffer must emit nothing before a full real buffer arrives; (b) after one real detection, no second event may come from the zero-filled refill; (c) `confirm_windows=1` still permits a normal full-buffer event. For an oversized chunk, make the stub distance zero only when the buffer contains exactly its newest samples and assert one event; for one real match followed by an empty terminal chunk, assert exactly one event and no shape error.
2. **Require consecutive evidence.** Append `confirm_windows=2` to `listen(...)` after `stream`, preserving every existing positional argument. Raise `ValueError("confirm_windows must be at least 1")` before opening the stream when it is below 1. For each scored full buffer, track whether any reference is below threshold. Increment a consecutive counter on a match, reset it on a non-match or skipped no-speech window, and emit only when the counter reaches `confirm_windows`. Emit the current window's timestamp, first matching filename, and distance; schema stays `timestamp`, `wakeword`, `distance`. On confirmation, invoke the same callback and perform the refill reset. Tests with threshold `0.175`: distances `[0.10, 0.30, 0.10]` emit zero; `[0.10, 0.10, 0.30]` emits one with distance `0.10`; `confirm_windows=1` with `[0.10]` emits one; zero raises the exact error.
3. **Expose the control without changing old positional calls.** Add CLI `--confirm-windows` with default 2 and pass it by keyword in `cli.listen_cmd`. Document that two windows add up to one extra `slide_size` of detection delay and that 1 restores single-window matching. Keep `callback` and stream injection semantics unchanged.
4. **Gate expensive inference on permissive speech detection last.** Add `lwake/vad.py` with a cached Silero loader and `speech_timestamps(audio, sample_rate, **kwargs)` / `has_speech(audio, sample_rate)` wrappers. Move `record.trim_silence_with_vad` to the wrapper without changing its default VAD settings, so repeated recordings also reuse one model. Live `has_speech` examines the complete real buffer with `threshold=0.25` and `min_speech_duration_ms=100`; if false, skip embedding/DTW and reset consecutive evidence. Append `use_vad=True` after `confirm_windows`; add listen-only `--no-vad` and pass `use_vad=not args.no_vad`. Let model-load errors propagate and close the stream rather than silently listening without the requested gate. Tests: no-speech plus a forced zero DTW distance emits nothing; speech plus two consecutive matches emits one; a no-speech window between two matches prevents confirmation; `use_vad=False` scores a full buffer without asking the VAD boundary.

After confirmation, run the same benchmark. Keep default `confirm_windows=2` only if `positive_detected` is no lower than baseline and negative detections strictly decrease; if any additional positive is missed, make the default 1 while retaining the optional control, and state that confirmation was not safe for the available positives. If positives are unchanged but negatives do not decrease, also retain default 1 rather than claiming an unmeasured improvement.

After VAD, keep it enabled only if `positive_detected` does not decrease, median wall time does not regress beyond the measured repetition noise, and either negative detections strictly decrease beyond the confirmation-only result or VAD passes the 5%-beyond-noise speed-win rule. Otherwise remove the live VAD parameter, CLI flag, wrapper, and record refactor completely; retain the confirmed non-VAD changes. Never keep an unused VAD toggle as a fallback artifact.

Update only the affected README usage text: new listen defaults/flags, confirmation delay, and the fact that full real buffers are required after startup/detection. Do not alter the documented `0.175` example threshold or publish replacement accuracy numbers from the tiny positive set.

### 6. Re-measure, compare, and review the complete Python change
Run the focused tests and the final benchmark using the exact commands in **Verification**. Compare identical negative limits and five repetitions against the saved untouched baseline. Report baseline/final positive detections, false alarms and false-alarms/hour, median wall time, real-time factor, startup time, and the Rust/Python parity and timing figures; distinguish extrapolated rates from measured counts.

If the combined final result has no speed edit that passes the stated noise gate, say that no meaningful speedup was demonstrated and revert speed-only edits that did not pay for themselves. If no guard reduces false alarms without hurting positives, say so rather than claiming success. Do not retune the threshold to manufacture a win.

Spawn `rev-python` using `reviewer` to review the main working-tree diff and all untracked new files against `c7afdec`. Give it the acceptance commands below, require verification of score parity and the exact event tests, and require findings at `/tmp/agent-runs/rev-python/findings-r1.md`. Check launch delivery and end the turn. Use the same two-round fix/recheck limit; the reviewer never edits. After PASS, acceptance commands run by the lead, and an idle/done state, remove only the owned Python reviewer terminal. Keep main changes uncommitted for user inspection unless the user separately asks for a commit.

Finish with a plain-language explanation: references are example recordings; the model turns sound into comparable number sequences; DTW allows small timing differences; a lower distance means a closer match; the rolling buffer chooses what sound to examine; confirmation, speech gating, and refill handling reject chance matches; the benchmark counts misses and wrong alarms. Explain what Rust can and cannot improve, including that ONNX inference remains native work in either language.

## Critical files & anchors
- `lwake/listen.py::listen` — rolling buffer, per-window inference, reference loop, callback and duplicate-trigger reset; almost all live behavior changes converge here.
- `lwake/features.py::dtw_cosine_normalized_distance` — score-preserving `backtrack=False` change and normalization that must remain identical.
- `lwake/record.py::trim_silence_with_vad` — existing Silero settings to preserve if the shared VAD wrapper survives measurement.
- `benchmark/benchmark.py` — existing augmentation/padding functions to reuse in `benchmark/streaming.py`; its same-data threshold selection is not a valid before/after streaming metric.
- `lwake/__init__.py` — three eager exports causing unnecessary recording/VAD imports on every package import.

## Verification
Environment and working directory:

```bash
cd /home/spectre/random/local-wake
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=/tmp/agent-runs/local-wake-python/venv/bin/python
ROOT=/home/spectre/random/local-wake
BASE=/home/spectre/random/local-wake-baseline
DATA=/tmp/agent-runs/local-wake-python/speech-commands
```

Run the new deterministic behavior suite (no microphone; the fake stream covers empty/oversized chunks, startup, refill, confirmation, no-speech transitions, and invalid confirmation):

```bash
PYTHONPATH="$ROOT" "$PY" -m unittest discover -s tests -v
```

Prove the public lazy imports still resolve and avoid Torch at initial import:

```bash
PYTHONPATH="$ROOT" "$PY" -c 'import sys, lwake; assert "torch" not in sys.modules; from lwake import record, compare, listen; assert all(map(callable, (record, compare, listen)))'
/tmp/agent-runs/local-wake-python/venv/bin/lwake --help
/tmp/agent-runs/local-wake-python/venv/bin/lwake listen --help
```

Run score parity for embedding and MFCC-shaped deterministic matrices through `tests/test_features.py`, requiring maximum absolute finite-score difference `<= 1e-12`, and compare the real `compare` caller's full-precision return value before/after:

```bash
PYTHONPATH="$BASE:$ROOT" "$PY" -c 'from lwake.compare import compare; print(repr(compare("examples/okay-rhasspy/okay-rhasspy-00.wav", "examples/okay-rhasspy/okay-rhasspy-01.wav", method="embedding")))' > /tmp/agent-runs/local-wake-python/compare-baseline.txt
PYTHONPATH="$ROOT" "$PY" -c 'from lwake.compare import compare; print(repr(compare("examples/okay-rhasspy/okay-rhasspy-00.wav", "examples/okay-rhasspy/okay-rhasspy-01.wav", method="embedding")))' > /tmp/agent-runs/local-wake-python/compare-final.txt
"$PY" -c 'from pathlib import Path; b=float(Path("/tmp/agent-runs/local-wake-python/compare-baseline.txt").read_text().strip()); f=float(Path("/tmp/agent-runs/local-wake-python/compare-final.txt").read_text().strip()); print(f"baseline={b:.17g} final={f:.17g} delta={abs(b-f):.3g}"); assert abs(b-f) <= 1e-12'
```

Run final continuous behavior with the baseline-selected `N` (128 unless escalation selected a larger value):

```bash
N=128  # Set this to the exact limit selected by the step-3 escalation rule.
PYTHONPATH="$ROOT" "$PY" -m benchmark.streaming --negative-root "$DATA" --negative-limit "$N" --repeats 5 --output /tmp/agent-runs/local-wake-python/final.json
```

Expected observable proof, not merely a successful process:
- Positive output is at least the baseline `positive_detected / 15`; duplicate events do not increase.
- Negative output has fewer `negative_detections` than baseline for a guard to become default; the JSON reports the corresponding false-alarms/hour rather than hiding zero-count uncertainty.
- At least one retained speed change passes the 5%-beyond-noise rule, or the final report explicitly says no meaningful speedup was demonstrated.
- Five final repetition times are present, use the same clips as baseline, and show no VAD regression beyond noise if VAD remains.

Run the three Rust acceptance commands in step 2 and require `rev-rust` and `rev-python` verdicts of PASS. In the final response, include the exact commands actually run and their observed results; do not substitute worker summaries for lead verification.

## Assumptions & contingencies
- Improve the existing Python package in this pass; the Rust work is a proof, not a full rewrite. Recommend a follow-up full port only if parity passes, maintained Rust equivalents exist for the remaining audio/VAD work, and it shows either at least 20% lower median processing time or at least 50% smaller total runtime footprint including ONNX Runtime and the model. Otherwise recommend staying with Python.
- Speed measurements on this x64 machine guide this change; do not claim Raspberry Pi improvements without rerunning there. No detected-positive regression is accepted for a speed win.
- Requiring two windows is worth up to one extra 250 ms at the documented settings, but the measurement rules above automatically return the default to one window if it causes missed positives or no measured false-alarm reduction.
- The fixed `0.175` example threshold and leave-one-out bundled positives provide a controlled comparison, not broad speaker-independent accuracy. Public unrelated speech supplies stronger negative evidence than the existing different-keyword pairwise test; real user false-alarm recordings and the absent Qualcomm set should supersede these proxies when supplied.
- If an agent is blocked by a permission/guard or the review loop still has blockers after two rounds, stop that line of work and tell the user; never use force, sudo, or an unapproved workaround. A failed Rust dependency setup means Rust performance remains unverified, not infeasible; continue the reachable Python work.
