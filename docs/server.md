# tsumugi-server

Stateless HTTP frontend for `tsumugi-ggml` audio analysis. The binary
decodes uploads to interleaved `f32` and calls the shared
`tsumugi_ggml::api::Engine`; all inference behavior (shared encoder pass,
per-analysis results/errors, section phrases plus per-interval genre scores)
lives in the core crate. This document covers the wire contract and how to
run it.

The server takes exactly three bundles: the unified refined bundle (encoder
plus the beat/melody/harmony/key heads and the section head with its
decoding metadata), the genres bundle, and the chords bundle.

## Endpoints

- `GET /healthz` → `{"status": "ok"}`.
- `POST /v1/analyze` (multipart/form-data):
  - exactly one `audio` file part,
  - at least one `analysis` text part, each one of
    `genres` | `chords` | `section_genres` (repeats deduplicated,
    first-seen order),
  - unknown fields are rejected, never fetched (no S3/URL inputs).

## Response shapes

Success is always JSON with the same structure:

```json
{
  "schema_version": 2,
  "duration_seconds": 211.56,
  "provenance": {"refined_bundle": "sheetsage2-refined"},
  "genre_tags": [{"id": 47, "name": "pop"}],
  "results": {"genres": {"scores": [0.99]}},
  "errors": {}
}
```

Partial success keeps HTTP 200 with the same shape: succeeding branches in
`results`, failing ones in `errors`.

- `results` keys are the stable analysis names (`genres`, `chords`,
  `section_genres`); `errors` maps the same names to messages. Analyses are
  independent: one branch can succeed while another fails. `section_genres`
  is a standalone choice: it never requires the `chords` analysis (beat and
  melody state come from the shared encoder pass, not from chords).
- `genre_tags` is the shared catalog, once at the top level in bundle
  (model) order: `[{id, name} × 137]`. Every genre `scores[i]` belongs
  to `genre_tags[i]`; the index is positional, never the numeric tag id,
  and neither array is score-sorted. The catalog is present when `genres`
  or `section_genres` succeeds and omitted otherwise (chords-only
  success, or no genre branch succeeding). The top genre is the argmax
  score index into `genre_tags`.
- `genres` → `{"scores": [× 137 in `genre_tags` order]}`.
- `chords` → `{"duration", "beats", "downbeats", "bars", "meters", "keys", "chords"}`.
- `section_genres` →
  `{"duration", "beats", "downbeats", "bars", "meters", "sections": [{start, end, label, bars,
  "scores": [× 137 in `genre_tags` order]}]}`. Boundaries/labels are literal decoder
  output (repeated adjacent labels are kept, never merged).
- `bars`/`meters` (on `chords` and `section_genres`, from the shared beat
  pass) mirror upstream `HeadBeats`: `bars` is one `{start, beats, unit,
  meter}` per downbeat, where `unit` is the bar's denominator (2, 4, 8 or
  16) chosen by the beat head's `bar_unit` output so the written tempo
  does not jump (upstream `bar_tracker.denominators`), and `meter` is
  `"<beats>/<unit>"` (e.g. `"7/8"`). `meters` lists the candidate
  beats-per-bar values the tracker considered. (Note a section's own
  `bars` field is its bar *count*, unrelated to this list.)
- Partial success (≥ 1 result) is HTTP 200. If every requested analysis
  fails, the same structure is returned with HTTP 500.

Errors outside analysis use `{"error": {"code", "message"}}`:

| Status | Code | Meaning |
| ------ | ---- | ------- |
| 400 | `invalid_request` | bad multipart, missing/duplicate `audio`, bad/overlong `analysis` value, unknown field, wrong content-type |
| 408 | `upload_timeout` | streaming read exceeded `--upload-timeout-secs` |
| 413 | `payload_too_large` | audio bytes over `--max-upload-bytes`, total body over that + 64 KiB framing overhead, decoded audio over `--max-duration-secs` |
| 415 | `unsupported_audio_codec` | unknown container/codec or undecodable AAC profile |
| 422 | `unprocessable_audio` | truncated/corrupt audio (incl. FLAC STREAMINFO length mismatch), empty audio, undecodable interleaved audio |
| 500 | `internal` | all analyses failed (same results/errors shape), semaphore closed, preparation/inference task failed |
| 503 | `busy` | admission saturated (`--max-in-flight` permits held); never waits, retry elsewhere |

## Formats and limits

- Accepted: WAV (RIFF sniffed, `hound` fast path), FLAC, AAC in ADTS or
  MP4/M4A containers via Symphonia (`flac`+`aac`+`isomp4`+`wav`+`pcm`
  features). Ordinary `.m4a` files were tested. Only AAC-LC is supported:
  HE-AAC / HE-AACv2 profiles are rejected as 415. No FFmpeg, no network
  clients.
- Channel count and sample rate are preserved from the decoded stream
  (interleaved `f32`, no resampling). The first decodable audio track wins;
  video/subtitle tracks are skipped.
- Limits are enforced from actual decoded frames, never container metadata
  (one exception: nonzero FLAC STREAMINFO frame counts cross-check
  truncation → 422).
- Defaults: `--max-upload-bytes 67108864` (audio payload; the body as a
  whole may add ≤ 64 KiB multipart overhead, enforced on `Content-Length`
  and while streaming), `--max-duration-secs 900` (15 min), upload timeout
  120 s. `0` disables the duration bound. `--max-in-flight 2` bounds whole
  in-flight requests (see below); must be positive and within semaphore
  limits.
- Concurrency (bounded in-flight pipeline, no queue/cache/spool):
  - Admission (`--max-in-flight`, default 2): whole requests from header
    validation through inference. Acquired with `try_acquire` after the
    `Content-Length` fast path but before the body is consumed; saturated
    means fast 503 `busy` without reading the body. Held across the upload
    read and both waits; while waiting for prep or inference slots, dropping the
    future releases admission because no blocking work has started.
  - CPU prep (1 permit): at most one decode + `Preparer::prepare` job runs
    at a time, off the async runtime in `spawn_blocking`. `prepare` resamples
    mono 24 kHz (and stereo 25.6 kHz only when Chords is requested) using
    engine metadata for branch selection; it performs no GGML and stores no
    log-mel/HCQT. The admission permit moves into the blocking closure and
    returns with the opaque `PreparedAnalysis` (dropped on failure/cancellation
    there), so admission stays bounded during non-cancellable work. Compressed
    bytes and the raw `Audio` are dropped at the closure boundary; only the
    prepared value is held while waiting for an inference slot.
  - Inference allows two songs on GPU and one on CPU. Waiting for a slot
    is cancellable. Once started, the blocking job holds its admission and
    inference permits through final decoding even if the client disconnects.
    The default admission limit is two. Use `--max-in-flight 1` to serialize
    songs and reduce peak host memory.

### CPU and GPU scheduling

The resident worker executes one GPU job at a time. For `chords`, CPU
HCQT production overlaps the encoder and queues up to two batches.
CPU heads start as soon as encoder states are available. The worker
computes the first CNN stem batch, then a second only if it is already
queued and the CPU heads are still running. Prepared stem outputs live
in host memory. Smaller `TSUMUGI_CHORD_BATCH_SIZE` values reduce the size
of each batch and can reduce peak VRAM at the cost of more graph runs.

When the heads are ready, the worker continues immediately. Otherwise
it releases the execution backend and can run another song while the
caller waits for annotations. The caller submits the remaining GPU work
once annotations are ready. Final chord decoding runs on CPU alongside
section scoring or another song. Two active songs can hold two sets of
host encoder states and HCQT buffers, but only one GPU job owns scratch
space at a time. A song waiting to resume may see higher latency.

All GPU graphs stay on the resident inference thread. If a stage fails
early, the consumer closes the feature queue before joining the producer
so a full queue cannot block shutdown. A chord-specific failure still
allows independent genre and section results. CPU-only requests start
HCQT after key estimation. Requests without `chords` skip HCQT entirely.

### GPU watchdog

With a non-CPU `TSUMUGI_GGML_DEVICE`, the HTTP process launches a resident
copy of the same executable. The child loads the models and owns the GPU.
The parent keeps the HTTP connections and prepared PCM until each report
arrives. For chords this costs about 17 MiB of additional host RAM per
minute of audio per active request. CPU-only inference stays in process.

| Option | Default | Applies to one |
| --- | ---: | --- |
| `--gpu-window-timeout-secs` | 15 | encoder window |
| `--gpu-stem-timeout-secs` | 4 | CNN stem batch |
| `--gpu-stack-timeout-secs` | 6 | chord stack batch |

These timers work with diagnostics disabled. They include graph setup and
first use. Allow headroom for cold starts and the largest batch on the target
device. Uploads, waiting for the worker, CPU heads and total song duration
are outside the timers.

On timeout the parent kills and waits for the child before starting a new
one. An unexpected child exit follows the same recovery path. Each unfinished
analysis, including a second song sharing that process, can replay once
from the start. Completed reports and ordinary per-analysis errors are final.
A second interruption or failed restart returns HTTP 500 with code
`internal`. If no jobs remain, the next inference starts the replacement.
Startup allows 120 seconds for model loading. The health endpoint checks
the HTTP parent and stays available during recovery. A driver hang that
prevents process exit may still require host intervention.

Look for `gpu-worker:` lines on stderr for generation, PID, stalled stage
and retry decisions. Inference timing request numbers restart with each
child. No change to the container entrypoint is required.

## Running

Three model bundles are required:

```sh
# CPU (default)
cargo run --release -p tsumugi-server -- \
  --refined outputs/gguf/sheetsage2-refined.gguf \
  --genres outputs/gguf/tsumugi-genres.gguf \
  --chords outputs/gguf/tsumugi-chords.gguf

# macOS Metal (verified device name)
TSUMUGI_GGML_DEVICE=MTL0 cargo run --release -p tsumugi-server -- \
  --refined outputs/gguf/sheetsage2-refined.gguf \
  --genres outputs/gguf/tsumugi-genres.gguf \
  --chords outputs/gguf/tsumugi-chords.gguf

# Linux CUDA (verified device name; needs both the env var and the feature)
TSUMUGI_GGML_DEVICE=CUDA0 cargo run --release -p tsumugi-server --features cuda -- \
  --refined ... --genres ... --chords ...

# Linux Vulkan (same device-name pattern)
TSUMUGI_GGML_DEVICE=Vulkan0 cargo run --release -p tsumugi-server --features vulkan -- \
  --refined ... --genres ... --chords ...
```

`--bind` defaults to `127.0.0.1:3000`; `--threads` defaults to available
parallelism.

Set `TSUMUGI_CHORD_BATCH_SIZE=2` to process up to two windows per Chords batch within each song. The value must be a positive integer. Defaults are 1 for CUDA or im2col and 3 otherwise. Validate outputs against batch 1 before increasing the batch size. Larger batches increase memory use, especially with im2col. Request concurrency remains unchanged.

## GPU weight residency

One dedicated inference thread per `Engine` owns a single resident
`InferenceRuntime` for the configured `TSUMUGI_GGML_DEVICE`. A backend
created at startup validates the device and owns the resident weight buffers.
Each worker job creates an execution backend on first use and releases it
before the next job. Weight buffers survive across jobs and requests.
Only host data crosses the zero-capacity worker channel.

- Lazy first load, no repeat transfers: static weights are uploaded on
  first use per weight (a cache miss uploads that weight exactly once,
  running any layout transform a single time) and reused by every later
  request (cache hits with no `tensor_set`). Nothing is eagerly uploaded
  at load; a warm request transfers only request-specific inputs/scratch.
- CPU semantics: `CPU` holds no shared backend and no residency.
  Per-request CPU backends are created as before (several CPU heads run in
  parallel with varying thread counts), and unscoped CLI use keeps the
  previous per-request upload path on every backend.
- VRAM-full is a clear error, never a fallback: resident allocation
  failures (exhausted context, oversized weights, bind errors) surface as
  per-analysis errors (HTTP 500 shape when all branches fail) with no
  silent CPU fallback and no stale output.

Example request:

```sh
curl -s http://127.0.0.1:3000/v1/analyze \
  -F analysis=genres -F analysis=chords -F analysis=section_genres \
  -F audio=@song.m4a | python3 -m json.tool
```

### Finding slow songs

Set `TSUMUGI_TIMINGS` before starting the process. Leave it unset or set it
to `0` or `off` to disable application timing logs.

| Value | Server stderr |
| --- | --- |
| `1` | One `inference:` summary per request that reaches the engine |
| `detail` | Summary plus `stage:` lines for individual windows, batches and stages |
| `graph` | Detail plus graph uploads, attention selection and encoder graph timings |

The summary includes the process-local `request` number, `audio_s`, branch
counts (`results`, `errors`) and `elapsed_ms` from submission through final
decode. Upload, audio decoding and resampling are excluded. The logger
does not include the filename or audio. Filter for `inference:` to exclude
any diagnostics emitted by the GPU driver or GGML.

- Compare `audio_s`, `window_count` and `stack_count` to see if a long song
  needed more work. Each encoder window covers up to 300 seconds. Each
  chord crop contributes up to 20 seconds. The final batch can be smaller.
- `window_ms`, `stem_ms` and `stack_ms` sum successful encoder windows,
  convolutional stem batches and conditioned chord batches respectively.
  CPU chords use `fused_ms`. Each includes graph setup, execution and
  readback. For each operation, `*_max_ms` gives the slowest invocation,
  `*_max_index` its one-based index, and `*_max_frames` and `*_max_batch`
  its shape. Encoder frames are output frames. Chord frames are HCQT frames.
- `queue_ms` sums waits for the resident worker. `crop_wait_ms` measures
  blocking receives of HCQT batches. `heads_ms` and `decode_ms` measure CPU
  work. `wait_heads_ms` and `wait_decode_ms` measure only the residual waits
  after parallel work. Absent stages have no fields.
- Stages overlap or contain other stages. Do not sum all durations.
  In `detail`, group lines by `request` and use `end_ms` relative to the
  request start to reconstruct the timeline. `front` can finish the song
  immediately. `back` appears only if the worker yielded during CPU work.
- Residency counters sum job deltas for this song alone. A warm request
  should have zero new misses and upload bytes. To compare batch sizes,
  use the same playlist and two clients. Compare audio seconds processed
  per wall second, latency and peak VRAM after warmup.

### Checking Vulkan latency across repeated requests

Run the Vulkan server with `TSUMUGI_TIMINGS=1` and `--max-in-flight 1`.
Keep the same server process running and send the same audio and analysis
selection sequentially, for example:

```sh
for i in $(seq 1 20); do
  curl -fsS -o /dev/null -w "$i %{time_total}s\n" \
    http://127.0.0.1:3000/v1/analyze \
    -F analysis=genres -F analysis=chords -F analysis=section_genres \
    -F audio=@song.wav || break
done
```

Compare `time_total` (end to end) with the server's `inference: device=Vulkan0
elapsed_ms=...` lines. Separate the first request, which can include weight
uploads and shader compilation. On subsequent identical requests, check for
`misses=+0`, `upload_bytes=+0`, and unchanged `retained`, `buffers` and
`tensors`. These counters track only the weight cache, not Vulkan scratch or
driver allocations. If only `time_total` rises, look outside inference first.

## Refined bundle conversion (unified)

The refined bundle is self-contained: the encoder plus all five heads
(beat, melody, harmony, key, section), with the section decoding weights
recorded in the same bundle metadata scheme as the other heads. Build it
with one `convert_to_gguf.py` invocation:

```sh
uv run tools/convert_to_gguf.py --bundle sheetsage2-refined \
  --config /path/to/refined/config.json \
  --head beat=/path/to/beat-v7u.safetensors \
  --head melody=/path/to/melody-m4.safetensors \
  --head harmony=/path/to/chord-detail-c3.safetensors \
  --head key=/path/to/key-k10.safetensors \
  --head section=/path/to/section-s3.safetensors \
  --repo anime-song/SheetSage2-Refined --revision v0.5.0 \
  sheetsage2/model.safetensors outputs/gguf/sheetsage2-refined.gguf
# --hf anime-song/SheetSage2-Refined resolves inputs via the HF cache;
# --f16 stores large matmul/convolution weights as F16.
```

Section metadata lives within Refined: no second file is written, loaded,
or configured. The server, the CLI, and any stored bundles form a physical
set of three (refined, genres, chords).

## Live tests

The ignored live tests in `crates/server/src/main.rs` run the full stack
against real bundles and real audio. Environment (no models or audio are
committed):

- `TSUMUGI_TEST_REFINED` — unified refined bundle (with section head).
- `TSUMUGI_TEST_GENRES`, `TSUMUGI_TEST_CHORDS` — genres/chords bundles.
- `TSUMUGI_TEST_AUDIO` — sample audio (WAV/M4A/FLAC) for the Metal run.

Optional fixture pins (no private filenames in the suite itself):
`TSUMUGI_TEST_EXPECT_DURATION_SECS` (±2 s),
`TSUMUGI_TEST_EXPECT_TOP_GENRE`, `TSUMUGI_TEST_EXPECT_SECTIONS`
(section count), `TSUMUGI_TEST_EXPECT_LABELS` (comma-separated label
sequence).

```sh
# macOS Metal example; default `cargo test` stays green without bundles.
TSUMUGI_GGML_DEVICE=MTL0 \
  TSUMUGI_TEST_REFINED=... TSUMUGI_TEST_GENRES=... TSUMUGI_TEST_CHORDS=... \
  TSUMUGI_TEST_AUDIO=<local-audio> \
  cargo test -p tsumugi-server -- --ignored
```

`live_unified_results_are_meaningful` asserts decoded content, not backend
identity: all three analyses together return 200 with the shared 137-tag
catalog plus compact whole-song and per-section `scores` in catalog order
(never score-sorted; the top genre is the argmax index into `genre_tags`),
non-empty chord/key intervals, and ordered labeled section intervals — then
each analysis alone still returns 200 (branch independence, with the catalog present for either
genre branch alone and omitted for chords alone).
`live_analyze_validation_busy_and_caps` covers
validation, busy-permit (fills every admission permit of the default bound),
and size-cap behavior. `live_serial_busy_is_503` covers the same 503 path
with a `max-in-flight = 1` harness.

### Engine residency regression

The ignored `engine_resident_warm_reuses_weights` test in
`crates/inference/src/api.rs` locks in the residency invariant against real
bundles without touching HTTP: it loads the engine, runs the same
genres+chords+section_genres selection over two different-length synthetic
waveforms (30 s then 45 s, generated deterministically in-test, no audio
fixtures), and asserts all three branches succeed on both runs while worker
stats show first-run uploads (positive new misses/bytes) followed by a
fully resident second run (no new misses/bytes, positive new hits). Stats
are read through the crate-internal worker handle; no public stats surface
was added and the response schema is unchanged. Missing bundles or a
missing/non-GPU `TSUMUGI_GGML_DEVICE` fail loudly instead of skipping:

```sh
TSUMUGI_GGML_DEVICE=MTL0 \
  TSUMUGI_TEST_REFINED=... TSUMUGI_TEST_GENRES=... TSUMUGI_TEST_CHORDS=... \
  cargo test -p tsumugi-ggml -- --ignored engine_resident_warm_reuses_weights
```
