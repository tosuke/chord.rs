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
  "schema_version": 1,
  "duration_seconds": 211.56,
  "provenance": {"refined_bundle": "sheetsage2-refined"},
  "results": {"genres": {"genres": [{"id": 47, "name": "pop", "score": 0.99}]}},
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
- `genres` → `{"genres": [{"id", "name", "score"} × 137, best first]}`.
- `chords` → `{"duration", "beats", "downbeats", "keys", "chords"}`.
- `section_genres` →
  `{"duration", "beats", "downbeats", "sections": [{start, end, label, bars,
  "genres": [× 137, best first]}]}`. Boundaries/labels are literal decoder
  output (repeated adjacent labels are kept, never merged).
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
    read and both waits; while waiting for CPU/GPU permits, dropping the
    future releases admission because no blocking work has started.
  - CPU prep (1 permit): at most one decode + `Engine::prepare` job runs
    at a time, off the async runtime in `spawn_blocking`. `prepare` resamples
    mono 24 kHz (and stereo 25.6 kHz only when Chords is requested) using
    engine metadata for branch selection; it performs no GGML and stores no
    log-mel/HCQT. The admission permit moves into the blocking closure and
    returns with the opaque `PreparedAnalysis` (dropped on failure/cancellation
    there), so admission stays bounded during non-cancellable work. Compressed
    bytes and the raw `Audio` are dropped at the closure boundary; only the
    prepared value is held while waiting for the GPU permit.
  - GPU inference (1 permit): at most one `Engine::analyze_prepared` job runs
    at a time. The permit is awaited asynchronously after preparation, so a
    cancelled waiter never starts GPU work; the single `spawn_blocking`
    inference job then holds both admission and GPU permits even if the client
    disconnects mid-inference.
  - Default 2 keeps one upload/CPU-prep able to overlap one GPU inference;
    `--max-in-flight 1` is strict serial single-flight (no overlap, smaller
    transient peak). Relative throughput is not claimed here; the parent
    benchmarks the final builds. The live `busy` tests cover both: the
    default bound by filling all permits, and a `max-in-flight = 1` harness
    for the serial case.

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

## GPU weight residency

One dedicated inference thread per `Engine` owns a single resident
`InferenceRuntime` for the configured `TSUMUGI_GGML_DEVICE`. The backend is
created once at startup and the device is validated there: an unavailable
backend fails load, never the first request. Every `analyze_prepared`
request runs on that thread inside the runtime scope, so the cache survives
whichever Tokio blocking thread submitted it. The HTTP design is unchanged:
the single GPU permit still bounds in-flight inference, the rendezvous to
the worker holds no queue, and `prepare` stays GGML-free.

- Lazy first load, no repeat transfers: static weights are uploaded on
  first use per weight (a cache miss uploads that weight exactly once,
  running any layout transform a single time) and reused by every later
  request (cache hits with no `tensor_set`). Nothing is eagerly uploaded
  at load; a warm request transfers only request-specific inputs/scratch.
- CPU semantics: `CPU` holds no shared backend and no residency.
  Per-request CPU backends are created as before (several CPU heads run in
  parallel with varying thread counts), and unscoped CLI use keeps the
  previous per-request upload path on every backend.
- `TSUMUGI_TIMINGS` evidence: each graph scope logs
  `graph uploads <tensors> <bytes>; resident hits=.. misses=..
  upload_bytes=.. retained=.. buffers=.. tensors=..`, and each request logs
  its own delta line:
  `inference: device=.. hits=+.. misses=+.. upload_bytes=+.. retained=..
  buffers=.. tensors=..`.
  A warm request therefore asserts request-by-request: zero new misses and
  zero new upload bytes alongside steady retained totals.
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
identity: all three analyses together return 200 with full 137-score genre
lists (whole-song and per section, best first), non-empty chord/key
intervals, and ordered labeled section intervals — then each analysis alone
still returns 200 (branch independence).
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
