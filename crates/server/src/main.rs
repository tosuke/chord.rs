//! `tsumugi-server`: stateless synchronous `POST /v1/analyze` over Axum.
//!
//! Contract implemented here:
//! - multipart form with exactly one `audio` file part and at least one
//!   repeated `analysis` text part (`genres` | `chords` | `section_genres`);
//! - pure-Rust decoding (WAV via `hound`, FLAC/AAC/MP4 via Symphonia) that
//!   preserves channels + sample rate as interleaved `f32`;
//! - bounded in-flight pipeline: an admission semaphore (`--max-in-flight`)
//!   reserved *before* the body is consumed, a single CPU-prep permit for
//!   decode + resample, and engine-selected inference permits. Queued uploads
//!   fail fast with 503 instead of buffering while inference is busy; both
//!   blocking jobs run on `spawn_blocking` and never on the async executor.

mod decode;
mod subprocess;
use tsumugi_ggml::api::{Engine, Preparer};

use std::{net::SocketAddr, path::PathBuf, sync::Arc, time::Duration};

use axum::{
    Json,
    body::Body,
    extract::{
        DefaultBodyLimit, FromRequest, Request, State,
        multipart::{Multipart, MultipartError},
    },
    http::{HeaderMap, HeaderValue, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use clap::Parser;
use serde_json::{Value, json};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, TryAcquireError};
use tower_http::limit::RequestBodyLimitLayer;

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

fn default_threads() -> i32 {
    std::thread::available_parallelism()
        .map(|n| n.get() as i32)
        .unwrap_or(4)
        .max(1)
}

/// Stateless audio-analysis HTTP server (bounded in-flight pipeline:
/// admission plus one CPU-prep and engine-selected inference permits).
#[derive(Debug, Parser)]
#[command(name = "tsumugi-server", version)]
struct Args {
    #[arg(long, hide = true)]
    inference_worker: bool,

    /// Watchdog deadline per GPU encoder window.
    #[arg(long, default_value_t = 15, value_parser = clap::value_parser!(u64).range(1..))]
    gpu_window_timeout_secs: u64,
    /// Watchdog deadline per GPU chord stem batch.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u64).range(1..))]
    gpu_stem_timeout_secs: u64,
    /// Watchdog deadline per GPU chord stack batch.
    #[arg(long, default_value_t = 6, value_parser = clap::value_parser!(u64).range(1..))]
    gpu_stack_timeout_secs: u64,

    /// Bind address. Loopback by default; set explicitly to expose.
    #[arg(long, default_value = "127.0.0.1:3000")]
    bind: String,

    /// Unified SheetSage2 refined bundle (GGUF): encoder plus the
    /// beat/melody/harmony/key heads and the section head with its decoding
    /// metadata.
    #[arg(long)]
    refined: PathBuf,
    /// Tsumugi-Genres bundle (GGUF).
    #[arg(long)]
    genres: PathBuf,
    /// Tsumugi-Chords bundle (GGUF).
    #[arg(long)]
    chords: PathBuf,

    /// GGML CPU threads.
    #[arg(long, default_value_t = default_threads())]
    threads: i32,

    /// Reject audio payloads larger than this many bytes. The HTTP body as a
    /// whole may be a little larger: bounded multipart framing overhead is
    /// allowed on top (see `total_body_cap`). Both are enforced while
    /// streaming, so a missing `Content-Length` does not bypass them.
    #[arg(long, default_value_t = 64 * 1024 * 1024)]
    max_upload_bytes: usize,

    /// Reject audio longer than this many seconds, counted from actual
    /// decoded frames (never container metadata). Default 15 minutes.
    #[arg(long, default_value_t = 900)]
    max_duration_secs: u64,

    /// Timeout for reading the multipart upload.
    #[arg(long, default_value_t = 120)]
    upload_timeout_secs: u64,

    /// Maximum concurrent in-flight `POST /v1/analyze` requests, from
    /// admission (before the body is read) through inference. Additional
    /// requests fail fast with 503 `busy` without consuming the body.
    /// Default 2 allows at most two requests through the pipeline; use 1
    /// for strict serial single-flight.
    #[arg(long, default_value_t = 2)]
    max_in_flight: usize,
}

// ---------------------------------------------------------------------------
// State + errors
// ---------------------------------------------------------------------------

enum Backend {
    Local(Engine),
    Gpu(subprocess::Supervisor),
}

#[derive(Clone)]
struct AppState {
    engine: Arc<Backend>,
    /// Admission semaphore: bounds whole in-flight requests (upload read +
    /// CPU-prep wait/work + GPU wait/work). Acquired with `try_acquire`
    /// before the body is touched; saturated means stable 503.
    admission: Arc<Semaphore>,
    /// Single CPU-prep permit: at most one decode + resample job runs at a
    /// time, limiting competition and transient RAM (compressed bytes +
    /// decoded PCM + resampled buffers coexist only here).
    cpu: Arc<Semaphore>,
    /// Engine-selected inference slots: one on CPU and two on GPU. Acquired
    /// asynchronously after preparation; a waiter cancelled before
    /// acquisition never starts inference work.
    gpu: Arc<Semaphore>,
    max_upload_bytes: usize,
    max_duration_secs: u64,
    upload_timeout: Duration,
}

fn error_json(
    status: StatusCode,
    code: &str,
    message: impl Into<String>,
) -> (StatusCode, Json<Value>) {
    (
        status,
        Json(json!({"error": {"code": code, "message": message.into()}})),
    )
}

/// Bounded allowance for multipart framing (boundaries, part headers and the
/// small `analysis` text fields) on top of the audio payload cap, so a
/// maximum-size upload is not rejected for its envelope.
const MULTIPART_OVERHEAD_BYTES: usize = 64 * 1024;

/// Total HTTP body cap: the audio payload cap plus bounded framing overhead.
/// `max_upload_bytes` stays an audio payload cap everywhere, including the
/// `Content-Length` fast path; this is the cap that bounds the body itself.
const fn total_body_cap(max_audio_bytes: usize) -> usize {
    max_audio_bytes.saturating_add(MULTIPART_OVERHEAD_BYTES)
}

/// Status for an analyzed report: partial success (at least one analysis
/// produced a result) stays 200 with the same `results`/`errors` structure;
/// if every requested analysis failed there is nothing to return, so the
/// same structure goes out with a 5xx.
fn report_status(results_is_empty: bool) -> StatusCode {
    if results_is_empty {
        StatusCode::INTERNAL_SERVER_ERROR
    } else {
        StatusCode::OK
    }
}

// ---------------------------------------------------------------------------
// `analysis` parsing (pure, unit-tested without models).
// ---------------------------------------------------------------------------

/// Parse repeated `analysis` values, deduplicated in first-seen order.
fn parse_analyses(
    raw: &[String],
) -> Result<Vec<tsumugi_ggml::api::Analysis>, (StatusCode, Json<Value>)> {
    use tsumugi_ggml::api::Analysis;
    if raw.is_empty() {
        return Err(error_json(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "at least one `analysis` field is required (`genres`, `chords`, `section_genres`)",
        ));
    }
    let mut out = Vec::with_capacity(raw.len());
    for value in raw {
        let analysis = match value.as_str() {
            "genres" => Analysis::Genres,
            "chords" => Analysis::Chords,
            "section_genres" => Analysis::SectionGenres,
            _ => {
                return Err(error_json(
                    StatusCode::BAD_REQUEST,
                    "invalid_request",
                    format!(
                        "invalid `analysis` value {value:?}; expected `genres`, `chords` or `section_genres`"
                    ),
                ));
            }
        };
        if !out.contains(&analysis) {
            out.push(analysis);
        }
    }
    Ok(out)
}

/// Multipart filenames are untrusted; only the extension seeds Symphonia's
/// probe hint, and overlong names are ignored rather than rejected.
fn sanitize_filename(name: Option<&str>) -> Option<String> {
    let name = name?.trim();
    if name.is_empty() || name.len() > 256 {
        return None;
    }
    if name.contains('/') || name.contains('\\') || name.contains('\0') {
        return None;
    }
    Some(name.to_string())
}

// ---------------------------------------------------------------------------
// Routes
// ---------------------------------------------------------------------------

async fn healthz() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

/// Map decoder failures to stable HTTP responses. Kept as a pure function so
/// the 415/422/413 contract is unit-tested without model bundles.
fn decode_error_response(err: decode::DecodeError) -> (StatusCode, Json<Value>) {
    match err {
        decode::DecodeError::Unsupported(msg) => error_json(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "unsupported_audio_codec",
            msg,
        ),
        decode::DecodeError::Corrupt(msg) => {
            error_json(StatusCode::UNPROCESSABLE_ENTITY, "unprocessable_audio", msg)
        }
        decode::DecodeError::TooLong(msg) => {
            error_json(StatusCode::PAYLOAD_TOO_LARGE, "payload_too_large", msg)
        }
    }
}

/// True when `err` wraps the typed body-cap signal at any depth. Framework
/// limiters surface an over-cap streaming body as
/// `multer::Error::StreamReadFailed` around a bare
/// `http_body_util::LengthLimitError`; Axum's `MultipartError::status()`
/// only recognizes that signal when it arrives boxed as `axum::Error`, so
/// without this walk the limiter stack (and every chunked or
/// `Content-Length`-less upload) falls through to `400 invalid_request`
/// (`failed to read stream`) instead of the stable 413. Walking the full
/// `source()` chain keeps the mapping exact without matching strings.
fn is_body_limit_error(err: &(dyn std::error::Error + 'static)) -> bool {
    let mut current = Some(err);
    while let Some(source) = current {
        if source
            .downcast_ref::<http_body_util::LengthLimitError>()
            .is_some()
        {
            return true;
        }
        current = source.source();
    }
    false
}

/// Map an Axum multipart failure to the stable error JSON. Framework
/// body-limit rejections become 413: the ones `MultipartError::status()`
/// already recognizes, plus over-cap streaming bodies (no `Content-Length`
/// / chunked) whose typed `LengthLimitError` is nested inside
/// `multer::Error::StreamReadFailed` (see `is_body_limit_error`).
/// Everything else is a 400.
fn multipart_rejection(err: MultipartError) -> (StatusCode, Json<Value>) {
    if err.status() == StatusCode::PAYLOAD_TOO_LARGE || is_body_limit_error(&err) {
        return error_json(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            "request body exceeds size limit",
        );
    }
    error_json(
        StatusCode::BAD_REQUEST,
        "invalid_request",
        format!("invalid multipart body: {}", err.body_text()),
    )
}

struct Upload {
    bytes: Vec<u8>,
    filename: Option<String>,
    analyses: Vec<String>,
}

/// Stream one multipart body with hard byte caps, without trusting
/// `Content-Length`. `max_audio_bytes` caps the `audio` part payload;
/// `total_cap` caps the whole body including bounded framing overhead.
/// Returns the single `audio` part plus every `analysis` value. Unknown
/// fields (including any S3/URL fetch hints) are rejected so the endpoint
/// stays stateless with no spool/queue/cache.
async fn read_upload(
    mut multipart: Multipart,
    max_audio_bytes: usize,
    total_cap: usize,
) -> Result<Upload, (StatusCode, Json<Value>)> {
    let mut audio: Option<(Vec<u8>, Option<String>)> = None;
    let mut analyses: Vec<String> = Vec::new();
    let mut total: usize = 0;
    // Account one chunk against the total body cap. Returns true when the
    // chunk fits; the caller pushes it after a true return.
    let mut charge = |len: usize| -> Result<(), (StatusCode, Json<Value>)> {
        total = total.saturating_add(len);
        if total > total_cap {
            return Err(error_json(
                StatusCode::PAYLOAD_TOO_LARGE,
                "payload_too_large",
                format!("upload exceeds {total_cap} byte total limit"),
            ));
        }
        Ok(())
    };

    while let Some(mut field) = multipart.next_field().await.map_err(multipart_rejection)? {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "audio" => {
                if audio.is_some() {
                    return Err(error_json(
                        StatusCode::BAD_REQUEST,
                        "invalid_request",
                        "exactly one `audio` field is required",
                    ));
                }
                let filename = field.file_name().map(str::to_string);
                let mut bytes = Vec::new();
                while let Some(chunk) = field.chunk().await.map_err(multipart_rejection)? {
                    charge(chunk.len())?;
                    if bytes.len() + chunk.len() > max_audio_bytes {
                        return Err(error_json(
                            StatusCode::PAYLOAD_TOO_LARGE,
                            "payload_too_large",
                            format!("audio exceeds {max_audio_bytes} byte payload limit"),
                        ));
                    }
                    bytes.extend_from_slice(&chunk);
                }
                if bytes.is_empty() {
                    return Err(error_json(
                        StatusCode::BAD_REQUEST,
                        "invalid_request",
                        "`audio` field is empty",
                    ));
                }
                audio = Some((bytes, filename));
            }
            "analysis" => {
                // Small text values; cap each at 64 bytes to avoid abuse.
                let mut text = Vec::new();
                while let Some(chunk) = field.chunk().await.map_err(multipart_rejection)? {
                    charge(chunk.len())?;
                    if text.len() + chunk.len() > 64 {
                        return Err(error_json(
                            StatusCode::BAD_REQUEST,
                            "invalid_request",
                            "invalid `analysis` value: too long",
                        ));
                    }
                    text.extend_from_slice(&chunk);
                }
                let value = String::from_utf8(text).map_err(|_| {
                    error_json(
                        StatusCode::BAD_REQUEST,
                        "invalid_request",
                        "invalid `analysis` value: must be UTF-8 text",
                    )
                })?;
                if analyses.len() >= 8 {
                    return Err(error_json(
                        StatusCode::BAD_REQUEST,
                        "invalid_request",
                        "too many `analysis` values",
                    ));
                }
                analyses.push(value.trim().to_string());
            }
            _ => {
                return Err(error_json(
                    StatusCode::BAD_REQUEST,
                    "invalid_request",
                    format!(
                        "unknown multipart field {name:?}; only `audio` and `analysis` are accepted"
                    ),
                ));
            }
        }
    }

    let (bytes, filename) = audio.ok_or_else(|| {
        error_json(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "exactly one `audio` field is required",
        )
    })?;
    Ok(Upload {
        bytes,
        filename,
        analyses,
    })
}

/// Try to reserve admission without waiting. Saturated means stable 503 so
/// load balancers can retry elsewhere; the caller must invoke this before
/// touching the request body. Kept as a helper so the ordering
/// (admission-before-body) is unit-tested without model bundles.
fn try_admission(
    admission: &Arc<Semaphore>,
) -> Result<OwnedSemaphorePermit, (StatusCode, Json<Value>)> {
    admission
        .clone()
        .try_acquire_owned()
        .map_err(|err| match err {
            TryAcquireError::NoPermits => error_json(
                StatusCode::SERVICE_UNAVAILABLE,
                "busy",
                "server is busy; retry later",
            ),
            TryAcquireError::Closed => error_json(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal",
                "server is shutting down",
            ),
        })
}

/// CPU preparation on a blocking thread: waits for the single CPU-prep
/// permit (cancellable; dropping the future while waiting releases
/// admission because no work has started), then runs `work` in
/// `spawn_blocking` with both admission and CPU permits held inside the
/// closure. Admission is returned with the prepared value on success and
/// dropped inside on failure; if the outer future is cancelled while the
/// blocking job runs, the thread still owns both permits until it finishes,
/// so admission stays bounded during non-cancellable work. `work` is CPU-only:
/// decode plus `Preparer::prepare` (resampling mono 24 kHz, and stereo 25.6 kHz
/// only for Chords, using engine metadata for branch selection; no GGML and
/// no log-mel/HCQT).
async fn cpu_prepare<T>(
    admission: OwnedSemaphorePermit,
    cpu: Arc<Semaphore>,
    work: impl FnOnce() -> Result<T, (StatusCode, Json<Value>)> + Send + 'static,
) -> Result<(OwnedSemaphorePermit, T), (StatusCode, Json<Value>)>
where
    T: Send + 'static,
{
    let cpu_permit = cpu.acquire_owned().await.map_err(|_| {
        error_json(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            "server is shutting down",
        )
    })?;
    tokio::task::spawn_blocking(move || {
        let _cpu_hold = cpu_permit;
        // Admission stays inside for the whole blocking job.
        match work() {
            Ok(value) => Ok((admission, value)),
            Err(err) => {
                drop(admission);
                Err(err)
            }
        }
    })
    .await
    .map_err(|_| {
        error_json(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            "preparation task failed",
        )
    })?
}

/// Inference on a blocking thread: acquires an engine-selected inference
/// slot asynchronously first (cancellable; a future cancelled here never starts
/// GPU work and drops admission plus the prepared value), then runs `work`
/// in `spawn_blocking` with both permits held inside. Cancellation
/// mid-inference does not release early: the thread owns both permits until
/// it finishes.
async fn gpu_infer<T>(
    admission: OwnedSemaphorePermit,
    gpu: Arc<Semaphore>,
    work: impl FnOnce() -> Result<T, (StatusCode, Json<Value>)> + Send + 'static,
) -> Result<T, (StatusCode, Json<Value>)>
where
    T: Send + 'static,
{
    let gpu_permit = gpu.acquire_owned().await.map_err(|_| {
        error_json(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            "server is shutting down",
        )
    })?;
    tokio::task::spawn_blocking(move || {
        let _admission_hold = admission;
        let _gpu_hold = gpu_permit;
        work()
    })
    .await
    .map_err(|_| {
        error_json(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            "inference task failed",
        )
    })?
}

async fn analyze(
    State(state): State<AppState>,
    headers: HeaderMap,
    req: Request,
) -> Result<impl IntoResponse, (StatusCode, Json<Value>)> {
    let total_cap = total_body_cap(state.max_upload_bytes);

    // Header-only fast path: reject without touching the body. The declared
    // size is the whole body, so the audio payload cap plus bounded framing
    // overhead applies here. The streaming parser below re-enforces both
    // caps, so a missing or lying header cannot bypass them.
    if let Some(value) = headers.get(header::CONTENT_LENGTH)
        && let Ok(text) = value.to_str()
        && let Ok(declared) = text.trim().parse::<usize>()
        && declared > total_cap
    {
        return Err(error_json(
            StatusCode::PAYLOAD_TOO_LARGE,
            "payload_too_large",
            format!("upload exceeds {total_cap} byte total limit"),
        ));
    }

    // Reserve admission BEFORE consuming the body, so uploads queued beyond
    // `--max-in-flight` fail fast with 503 instead of buffering tens of
    // megabytes first. Never wait: a saturated admission semaphore means a
    // stable 503 so load balancers can retry elsewhere. The permit is held
    // across the streaming read: dropping the upload (client disconnect,
    // timeout) releases it.
    let admission = try_admission(&state.admission)?;

    // Parse the multipart envelope here (not as an extractor) so a wrong
    // content-type also yields the stable error JSON.
    let multipart = Multipart::from_request(req, &state).await.map_err(|_| {
        error_json(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "invalid multipart body: expected multipart/form-data with a valid boundary",
        )
    })?;

    let upload = tokio::time::timeout(
        state.upload_timeout,
        read_upload(multipart, state.max_upload_bytes, total_cap),
    )
    .await
    .map_err(|_| {
        error_json(
            StatusCode::REQUEST_TIMEOUT,
            "upload_timeout",
            "timed out reading upload",
        )
    })??;

    let requested = parse_analyses(&upload.analyses)?;
    let filename = sanitize_filename(upload.filename.as_deref());

    // Stage 1 (CPU-only, one at a time): decode plus `Preparer::prepare`
    // off the async runtime. `prepare` resamples mono 24 kHz (and stereo
    // 25.6 kHz only when Chords is requested) using engine metadata for
    // branch selection; it performs no GGML and stores no log-mel/HCQT.
    // The admission permit moves into the blocking job and returns with the
    // prepared value, so admission stays bounded even if the outer future is
    // cancelled while blocking work runs. The compressed `bytes` and the raw
    // `Audio` are dropped at the closure boundary; only the opaque
    // `PreparedAnalysis` is held while waiting for the GPU permit below.
    let max_duration_secs = state.max_duration_secs;
    let bytes = upload.bytes;
    let cpu = state.cpu.clone();
    let preparer = Preparer;
    let (admission, prepared) = cpu_prepare(admission, cpu, move || {
        let decoded = decode::decode_bytes(bytes, filename.as_deref(), max_duration_secs)
            .map_err(decode_error_response)?;

        let audio = tsumugi_ggml::audio::Audio::from_interleaved(
            decoded.samples,
            decoded.channels,
            decoded.rate,
        )
        .map_err(|err| {
            error_json(
                StatusCode::UNPROCESSABLE_ENTITY,
                "unprocessable_audio",
                format!("invalid decoded audio: {err}"),
            )
        })?;
        let prepared = preparer.prepare(&audio, &requested);
        drop(audio);
        Ok::<_, (StatusCode, Json<Value>)>(prepared)
    })
    .await?;

    // Stage 2: async-wait for an inference slot first so a cancelled waiter
    // never starts inference and drops the prepared input;
    // then run the single blocking inference job holding both permits even
    // if the client disconnects mid-inference. GGML never touches the async
    // executor.
    let engine = state.engine.clone();
    let gpu = state.gpu.clone();
    gpu_infer(admission, gpu, move || match &*engine {
        Backend::Local(engine) => {
            let report = engine.analyze_prepared(prepared);
            Ok((report_status(report.results.is_empty()), Json(report)).into_response())
        }
        Backend::Gpu(worker) => {
            let (empty, json) = worker.analyze(prepared).ok_or_else(|| {
                error_json(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "internal",
                    "GPU inference failed",
                )
            })?;
            Ok((
                report_status(empty),
                [(header::CONTENT_TYPE, "application/json")],
                json,
            )
                .into_response())
        }
    })
    .await
}

// `oneshot_request` helper for handler tests (tower is a web crate).
#[cfg(test)]
trait OneshotRequest {
    async fn oneshot_request(
        self,
        req: axum::http::Request<axum::body::Body>,
    ) -> Result<axum::response::Response, std::convert::Infallible>;
}

#[cfg(test)]
impl OneshotRequest for axum::Router {
    async fn oneshot_request(
        self,
        req: axum::http::Request<axum::body::Body>,
    ) -> Result<axum::response::Response, std::convert::Infallible> {
        use tower::ServiceExt;
        Ok(self.oneshot(req).await.unwrap())
    }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

fn build_router(state: AppState) -> axum::Router {
    let total_cap = total_body_cap(state.max_upload_bytes);
    axum::Router::new()
        .route("/v1/analyze", post(analyze))
        .route("/healthz", get(healthz))
        // Explicit bounds everywhere: the global body cap (same total the
        // streaming parser enforces) for all extractors, including ones that
        // consume the body directly like `Multipart`. Framework 413s that
        // escape the handler (e.g. the layer's early `Content-Length`
        // rejection, before the handler runs) are remapped to the stable
        // error JSON below instead of Axum's default text.
        .layer(DefaultBodyLimit::max(total_cap))
        .layer(RequestBodyLimitLayer::new(total_cap))
        .layer(middleware::from_fn(stable_payload_too_large))
        .with_state(state)
}

/// Remap framework 413s to the stable error JSON. Handler-produced 413s
/// already use it (left untouched via the `application/json` check); this
/// only rewrites Axum/tower-http default text rejections so every
/// `payload_too_large` a client can observe has the same shape.
async fn stable_payload_too_large(req: Request, next: Next) -> Response {
    let res = next.run(req).await;
    if res.status() != StatusCode::PAYLOAD_TOO_LARGE {
        return res;
    }
    let is_json = res
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|content_type| content_type.starts_with("application/json"));
    if is_json {
        return res;
    }
    let (mut parts, _body) = res.into_parts();
    parts.headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    let payload = serde_json::to_vec(&json!({"error": {
        "code": "payload_too_large",
        "message": "request body exceeds size limit",
    }}))
    .expect("static error payload serializes");
    Response::from_parts(parts, Body::from(payload))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    if args.threads <= 0 {
        return Err("threads must be positive".into());
    }
    if args.max_in_flight == 0 || args.max_in_flight > Semaphore::MAX_PERMITS {
        return Err("max-in-flight must be positive and within semaphore limits".into());
    }

    let paths = tsumugi_ggml::api::ModelPaths {
        refined: args.refined,
        genres: args.genres,
        chords: args.chords,
    };
    if args.inference_worker {
        subprocess::run(Engine::load(paths, args.threads)?);
    }
    let (engine, inference_slots) =
        if std::env::var("TSUMUGI_GGML_DEVICE").is_ok_and(|d| d != "CPU") {
            let mut command = std::process::Command::new(std::env::current_exe()?);
            command
                .arg("--inference-worker")
                .arg("--refined")
                .arg(paths.refined)
                .arg("--genres")
                .arg(paths.genres)
                .arg("--chords")
                .arg(paths.chords)
                .arg("--threads")
                .arg(args.threads.to_string());
            let worker = subprocess::Supervisor::start(
                command,
                subprocess::Limits {
                    window: Duration::from_secs(args.gpu_window_timeout_secs),
                    stem: Duration::from_secs(args.gpu_stem_timeout_secs),
                    stack: Duration::from_secs(args.gpu_stack_timeout_secs),
                },
            )?;
            let slots = worker.slots;
            (Backend::Gpu(worker), slots)
        } else {
            let engine = Engine::load(paths, args.threads)?;
            let slots = engine.inference_slots();
            (Backend::Local(engine), slots)
        };
    let state = AppState {
        engine: Arc::new(engine),
        admission: Arc::new(Semaphore::new(args.max_in_flight)),
        cpu: Arc::new(Semaphore::new(1)),
        gpu: Arc::new(Semaphore::new(inference_slots)),
        max_upload_bytes: args.max_upload_bytes,
        max_duration_secs: args.max_duration_secs,
        upload_timeout: Duration::from_secs(args.upload_timeout_secs.max(1)),
    };

    let addr: SocketAddr = args.bind.parse()?;
    tokio::runtime::Runtime::new()?.block_on(serve(addr, state))
}

async fn serve(addr: SocketAddr, state: AppState) -> Result<(), Box<dyn std::error::Error>> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    eprintln!("tsumugi-server listening on {addr}");
    axum::serve(listener, build_router(state)).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analyses_require_at_least_one() {
        let err = parse_analyses(&[]).unwrap_err();
        assert_eq!(err.0, StatusCode::BAD_REQUEST);
    }

    #[test]
    fn analyses_reject_invalid_values() {
        let err = parse_analyses(&["genres".into(), "s3-url".into()]).unwrap_err();
        assert_eq!(err.0, StatusCode::BAD_REQUEST);
    }

    #[test]
    fn analyses_dedupe_preserving_order() {
        use tsumugi_ggml::api::Analysis;
        let parsed = parse_analyses(&["chords".into(), "genres".into(), "chords".into()]).unwrap();
        assert_eq!(parsed, vec![Analysis::Chords, Analysis::Genres]);
    }

    #[test]
    fn analyses_accept_section_genres() {
        use tsumugi_ggml::api::Analysis;
        let parsed = parse_analyses(&["section_genres".into()]).unwrap();
        assert_eq!(parsed, vec![Analysis::SectionGenres]);
        assert_eq!(parsed[0].as_str(), "section_genres");
    }

    #[test]
    fn error_body_is_stable() {
        let (status, Json(body)) = error_json(StatusCode::SERVICE_UNAVAILABLE, "busy", "x");
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["error"]["code"], "busy");
    }

    #[test]
    fn filenames_are_sanitized() {
        assert!(sanitize_filename(None).is_none());
        assert!(sanitize_filename(Some("")).is_none());
        assert_eq!(
            sanitize_filename(Some("take.m4a")).as_deref(),
            Some("take.m4a")
        );
        assert!(sanitize_filename(Some("../etc/passwd")).is_none());
    }

    #[test]
    fn total_cap_adds_bounded_overhead() {
        assert_eq!(
            total_body_cap(64 * 1024 * 1024),
            64 * 1024 * 1024 + 64 * 1024
        );
        assert_eq!(total_body_cap(0), MULTIPART_OVERHEAD_BYTES);
        assert_eq!(total_body_cap(usize::MAX), usize::MAX);
    }

    #[test]
    fn report_status_5xx_only_when_all_failed() {
        assert_eq!(report_status(false), StatusCode::OK);
        assert_eq!(report_status(true), StatusCode::INTERNAL_SERVER_ERROR);
    }

    /// Framework 413s (plain-text rejections from the body-limit layer) are
    /// remapped to the stable error JSON; handler JSON and other statuses
    /// pass through untouched. No models needed: this exercises the
    /// middleware directly.
    #[tokio::test]
    async fn framework_413s_become_stable_json() {
        use axum::body::to_bytes;
        use axum::routing::post;

        async fn text_413() -> (StatusCode, &'static str) {
            (StatusCode::PAYLOAD_TOO_LARGE, "Request body too large")
        }
        async fn json_413() -> (StatusCode, Json<Value>) {
            error_json(StatusCode::PAYLOAD_TOO_LARGE, "payload_too_large", "custom")
        }
        async fn ok() -> &'static str {
            "ok"
        }
        async fn post_raw(
            app: axum::Router,
            content_length: Option<&str>,
        ) -> (StatusCode, Value, String) {
            let mut builder = axum::http::Request::builder()
                .method("POST")
                .uri("/t")
                .header(header::CONTENT_TYPE, "text/plain");
            if let Some(len) = content_length {
                builder = builder.header(header::CONTENT_LENGTH, len);
            }
            let req = builder.body(Body::from("short")).unwrap();
            let res = app.oneshot_request(req).await.unwrap();
            let status = res.status();
            let content_type = res
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_string();
            let bytes = to_bytes(res.into_body(), 64 * 1024).await.unwrap();
            let json: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
            (status, json, content_type)
        }

        // Handler text 413 -> stable JSON.
        let app = axum::Router::new()
            .route("/t", post(text_413))
            .layer(middleware::from_fn(stable_payload_too_large));
        let (status, body, content_type) = post_raw(app, None).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(body["error"]["code"], "payload_too_large");
        assert!(content_type.starts_with("application/json"));

        // Handler JSON 413 passes through untouched.
        let app = axum::Router::new()
            .route("/t", post(json_413))
            .layer(middleware::from_fn(stable_payload_too_large));
        let (status, body, _) = post_raw(app, None).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(body["error"]["message"], "custom");

        // Non-413 passes through.
        let app = axum::Router::new()
            .route("/t", post(ok))
            .layer(middleware::from_fn(stable_payload_too_large));
        let (status, _, _) = post_raw(app, None).await;
        assert_eq!(status, StatusCode::OK);

        // The layer's early Content-Length rejection is also stable JSON.
        let app = axum::Router::new()
            .route("/t", post(ok))
            .layer(RequestBodyLimitLayer::new(16))
            .layer(middleware::from_fn(stable_payload_too_large));
        let (status, body, content_type) = post_raw(app, Some("99999")).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(body["error"]["code"], "payload_too_large");
        assert!(content_type.starts_with("application/json"));
    }

    /// Over-cap streaming uploads without `Content-Length` are a typed
    /// 413, never a 400.
    ///
    /// Regression (the full integrated Metal run hit this in
    /// `live_analyze_validation_busy_and_caps`): with a tiny cap and no
    /// `Content-Length` header, the framework `Limited` rejection arrives
    /// as `multer::Error::StreamReadFailed` (`failed to read stream`)
    /// around a bare `http_body_util::LengthLimitError`, which Axum's
    /// `MultipartError::status()` does not recognize, so the upload fell
    /// through to `400 invalid_request` instead of the stable 413. This
    /// replays the real limiter stack (same layers and order, real
    /// `read_upload` accounting) with a stub consumer, so it runs
    /// model-free and fails on the old mapping.
    #[tokio::test]
    async fn over_cap_stream_without_content_length_is_413() {
        use axum::routing::post;

        const MAX_AUDIO: usize = 16;
        const TOTAL_CAP: usize = total_body_cap(MAX_AUDIO);
        const BOUNDARY: &str = "regression-boundary";

        async fn stub_consume(
            req: Request,
        ) -> Result<impl IntoResponse, (StatusCode, Json<Value>)> {
            let multipart = Multipart::from_request(req, &()).await.map_err(|_| {
                error_json(
                    StatusCode::BAD_REQUEST,
                    "invalid_request",
                    "invalid multipart body: expected multipart/form-data with a valid boundary",
                )
            })?;
            let upload = read_upload(multipart, MAX_AUDIO, TOTAL_CAP).await?;
            Ok(Json(json!({"audio_bytes": upload.bytes.len()})))
        }

        fn stub_router() -> axum::Router {
            // Same limiter stack (and order) as `build_router`.
            axum::Router::new()
                .route("/t", post(stub_consume))
                .layer(DefaultBodyLimit::max(TOTAL_CAP))
                .layer(RequestBodyLimitLayer::new(TOTAL_CAP))
                .layer(middleware::from_fn(stable_payload_too_large))
        }

        fn multipart_body(audio_bytes: usize) -> Vec<u8> {
            let mut body = Vec::new();
            body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
            body.extend_from_slice(b"Content-Disposition: form-data; name=\"analysis\"\r\n\r\n");
            body.extend_from_slice(b"genres\r\n");
            body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
            body.extend_from_slice(
                b"Content-Disposition: form-data; name=\"audio\"; filename=\"s\"\r\nContent-Type: application/octet-stream\r\n\r\n",
            );
            body.extend_from_slice(&vec![0u8; audio_bytes]);
            body.extend_from_slice(b"\r\n");
            body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
            body
        }

        async fn post_stub(
            content_length: Option<String>,
            body: Vec<u8>,
        ) -> (StatusCode, Value, String) {
            use axum::body::to_bytes;
            let app = stub_router();
            let mut builder = axum::http::Request::builder()
                .method("POST")
                .uri("/t")
                .header(
                    header::CONTENT_TYPE,
                    format!("multipart/form-data; boundary={BOUNDARY}"),
                );
            if let Some(len) = content_length {
                builder = builder.header(header::CONTENT_LENGTH, len);
            }
            let res = app
                .oneshot_request(builder.body(Body::from(body)).unwrap())
                .await
                .unwrap();
            let status = res.status();
            let response_content_type = res
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_string();
            let bytes = to_bytes(res.into_body(), 64 * 1024).await.unwrap();
            (
                status,
                serde_json::from_slice(&bytes).unwrap_or(Value::Null),
                response_content_type,
            )
        }

        // Over the total cap with no `Content-Length` (chunked shape):
        // typed 413, not `400 invalid_request`.
        let (status, body, content_type) = post_stub(None, multipart_body(TOTAL_CAP + 1024)).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
        assert_eq!(body["error"]["code"], "payload_too_large");
        assert!(content_type.starts_with("application/json"),);

        // Same over-cap body with a lying under-cap `Content-Length`:
        // still a typed 413 once the stream itself trips the cap.
        let (status, body, _) =
            post_stub(Some("128".to_string()), multipart_body(TOTAL_CAP + 1024)).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
        assert_eq!(body["error"]["code"], "payload_too_large");

        // Exact audio cap plus framing overhead passes: the total cap is
        // the audio cap *plus* `MULTIPART_OVERHEAD_BYTES`, not a second
        // audio cap.
        let (status, body, _) = post_stub(None, multipart_body(MAX_AUDIO)).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["audio_bytes"], MAX_AUDIO);

        // One byte over the audio cap is still a (precise) 413.
        let (status, body, _) = post_stub(None, multipart_body(MAX_AUDIO + 1)).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
        assert_eq!(body["error"]["code"], "payload_too_large");

        // Malformed multipart under the cap stays a 400: the chain walk
        // must not over-correct genuine parse failures into 413s.
        let (status, body, _) = post_stub(None, b"not multipart at all".to_vec()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"]["code"], "invalid_request");
    }

    /// Model-free admission ordering: with admission saturated, even a
    /// garbage (non-multipart) body is a 503 `busy`, never a 400. The stub
    /// mirrors production order (`try_admission` before any body work), so a
    /// 503 here proves the router rejects before consuming the body.
    #[tokio::test]
    async fn admission_is_reserved_before_body() {
        use axum::routing::post;

        async fn stub(
            State(admission): State<Arc<Semaphore>>,
            _req: Request,
        ) -> Result<impl IntoResponse, (StatusCode, Json<Value>)> {
            let _permit = try_admission(&admission)?;
            Err::<(StatusCode, Json<Value>), _>(error_json(
                StatusCode::BAD_REQUEST,
                "invalid_request",
                "unreached",
            ))
        }

        async fn post_stub(app: axum::Router, body: Vec<u8>) -> (StatusCode, Value) {
            use axum::body::to_bytes;
            let req = axum::http::Request::builder()
                .method("POST")
                .uri("/t")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body))
                .unwrap();
            let res = app.oneshot_request(req).await.unwrap();
            let status = res.status();
            let bytes = to_bytes(res.into_body(), 64 * 1024).await.unwrap();
            (
                status,
                serde_json::from_slice(&bytes).unwrap_or(Value::Null),
            )
        }

        let admission = Arc::new(Semaphore::new(1));
        let app = || {
            axum::Router::new()
                .route("/t", post(stub))
                .with_state(admission.clone())
        };

        // Unsaturated: passes admission, stub body error is 400.
        let (status, body) = post_stub(app(), b"{}".to_vec()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"]["code"], "invalid_request");

        // Saturated: same garbage body is 503 without reading it.
        let _held = admission.clone().try_acquire_owned().unwrap();
        let (status, body) = post_stub(app(), b"{}".to_vec()).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        assert_eq!(body["error"]["code"], "busy");
    }

    /// Pipeline overlap without models: job 1 holds the GPU (blocking on a
    /// oneshot), job 2 finishes CPU prep before job 1 releases the GPU, a
    /// third admission attempt fails fast, and GPU concurrency never exceeds
    /// one. Deterministic via `Notify`/oneshots; no sleeps.
    #[tokio::test]
    async fn prep_overlaps_gpu_and_third_rejected() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::sync::{Notify, oneshot};

        let admission = Arc::new(Semaphore::new(2));
        let cpu = Arc::new(Semaphore::new(1));
        let gpu = Arc::new(Semaphore::new(1));

        let gpu_entered = Arc::new(Notify::new());
        let prep2_done = Arc::new(Notify::new());
        let active = Arc::new(AtomicUsize::new(0));
        let max_active = Arc::new(AtomicUsize::new(0));
        let (release_tx, release_rx) = oneshot::channel::<()>();

        // Job 1: fast CPU prep, then GPU work held until the test releases it.
        let j1 = tokio::spawn({
            let admission_permit = admission.clone().try_acquire_owned().unwrap();
            let cpu = cpu.clone();
            let gpu = gpu.clone();
            let entered = gpu_entered.clone();
            let active = active.clone();
            let max = max_active.clone();
            async move {
                let (adm, _) = cpu_prepare(admission_permit, cpu, || {
                    Ok::<u8, (StatusCode, Json<Value>)>(1)
                })
                .await
                .unwrap();
                gpu_infer(adm, gpu, move || {
                    let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                    max.fetch_max(cur, Ordering::SeqCst);
                    entered.notify_one();
                    let _ = release_rx.blocking_recv();
                    active.fetch_sub(1, Ordering::SeqCst);
                    Ok::<u8, (StatusCode, Json<Value>)>(1)
                })
                .await
                .unwrap();
            }
        });
        gpu_entered.notified().await;
        assert_eq!(active.load(Ordering::SeqCst), 1);

        // Job 2: prep must complete while job 1 still holds the GPU.
        let j2 = tokio::spawn({
            let admission_permit = admission.clone().try_acquire_owned().unwrap();
            let cpu = cpu.clone();
            let gpu = gpu.clone();
            let prepd = prep2_done.clone();
            let active = active.clone();
            let max = max_active.clone();
            async move {
                let (adm, value) = cpu_prepare(admission_permit, cpu, move || {
                    prepd.notify_one();
                    Ok::<u8, (StatusCode, Json<Value>)>(2)
                })
                .await
                .unwrap();
                assert_eq!(value, 2);
                gpu_infer(adm, gpu, move || {
                    let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                    max.fetch_max(cur, Ordering::SeqCst);
                    active.fetch_sub(1, Ordering::SeqCst);
                    Ok::<u8, (StatusCode, Json<Value>)>(2)
                })
                .await
                .unwrap();
            }
        });
        prep2_done.notified().await;
        // Second prep finished while the first GPU job is still held; the
        // GPU itself never overlapped.
        assert_eq!(active.load(Ordering::SeqCst), 1);
        assert_eq!(max_active.load(Ordering::SeqCst), 1);

        // Third request: admission saturated (jobs 1+2 hold both permits),
        // so `try_admission` fails fast with stable 503 before any body work.
        let third = try_admission(&admission);
        assert!(third.is_err());
        let (status, body) = third.unwrap_err();
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["error"]["code"], "busy");

        let _ = release_tx.send(());
        j1.await.unwrap();
        j2.await.unwrap();
        assert_eq!(max_active.load(Ordering::SeqCst), 1);
    }

    /// GPU admission can use two resident slots while keeping both request
    /// admission permits held for the full blocking jobs.
    #[tokio::test]
    async fn two_inference_slots_hold_admission_until_work_finishes() {
        use tokio::sync::{Semaphore, oneshot};

        async fn request(
            admission: OwnedSemaphorePermit,
            cpu: Arc<Semaphore>,
            inference: Arc<Semaphore>,
            entered: Arc<Semaphore>,
            release: oneshot::Receiver<()>,
        ) {
            let (admission, _) =
                cpu_prepare(admission, cpu, || Ok::<u8, (StatusCode, Json<Value>)>(1))
                    .await
                    .unwrap();
            gpu_infer(admission, inference, move || {
                entered.add_permits(1);
                let _ = release.blocking_recv();
                Ok::<u8, (StatusCode, Json<Value>)>(1)
            })
            .await
            .unwrap();
        }

        let admission = Arc::new(Semaphore::new(2));
        let cpu = Arc::new(Semaphore::new(1));
        let inference = Arc::new(Semaphore::new(2));
        let entered = Arc::new(Semaphore::new(0));
        let mut releases = Vec::new();
        let mut jobs = Vec::new();
        for _ in 0..2 {
            let (release, release_rx) = oneshot::channel();
            releases.push(release);
            jobs.push(tokio::spawn(request(
                admission.clone().try_acquire_owned().unwrap(),
                cpu.clone(),
                inference.clone(),
                entered.clone(),
                release_rx,
            )));
        }

        tokio::time::timeout(Duration::from_secs(5), entered.acquire_many(2))
            .await
            .expect("both inference slots start without waiting for a release")
            .expect("entered semaphore remains open")
            .forget();
        assert_eq!(admission.available_permits(), 0);
        let (status, body) = try_admission(&admission).unwrap_err();
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["error"]["code"], "busy");

        for release in releases {
            let _ = release.send(());
        }
        for job in jobs {
            job.await.unwrap();
        }
        assert_eq!(admission.available_permits(), 2);
    }

    /// A future dropped while async-waiting for the GPU permit never starts
    /// GPU work and releases admission. Deterministic: the waiter future is
    /// polled exactly once to `Pending` while the GPU permit is deliberately
    /// held, then dropped; no spawn/abort race and no yields. (Overlap of a
    /// running GPU job with CPU prep is covered independently by
    /// `prep_overlaps_gpu_and_third_rejected`.)
    #[tokio::test]
    async fn cancelled_gpu_waiter_never_runs() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::task::Poll;
        use std::time::Duration;

        let admission = Arc::new(Semaphore::new(1));
        let gpu = Arc::new(Semaphore::new(1));
        let _gpu_hold = gpu.clone().acquire_owned().await.unwrap();

        let started = Arc::new(AtomicBool::new(false));
        let admission_permit = admission.clone().try_acquire_owned().unwrap();
        let mut waiter = Box::pin(gpu_infer(admission_permit, gpu.clone(), {
            let started = started.clone();
            move || {
                started.store(true, Ordering::SeqCst);
                Ok::<u8, (StatusCode, Json<Value>)>(1)
            }
        }));
        // Poll exactly once: with the GPU permit held the waiter must pend
        // without entering the blocking closure.
        let was_pending = std::future::poll_fn(|cx| match waiter.as_mut().poll(cx) {
            Poll::Pending => Poll::Ready(true),
            Poll::Ready(_) => Poll::Ready(false),
        })
        .await;
        assert!(
            was_pending,
            "GPU waiter must pend while the GPU permit is held"
        );
        drop(waiter);
        // Dropping a pending waiter releases admission and never runs it.
        assert!(
            !started.load(Ordering::SeqCst),
            "cancelled waiter must never start GPU work"
        );
        let _permit =
            tokio::time::timeout(Duration::from_secs(10), admission.clone().acquire_owned())
                .await
                .expect("admission releases after dropping a pending GPU waiter")
                .unwrap();
        drop(_gpu_hold);
        assert!(
            !started.load(Ordering::SeqCst),
            "releasing the GPU late must not run dropped work"
        );
    }

    /// Dropping a future while waiting for the CPU permit releases admission
    /// and never runs the blocking work. Deterministic: the waiter future is
    /// polled exactly once to `Pending` while the CPU permit is deliberately
    /// held, then dropped; no spawn/abort race and no yields.
    #[tokio::test]
    async fn dropping_cpu_wait_releases_admission() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::task::Poll;
        use std::time::Duration;

        let admission = Arc::new(Semaphore::new(1));
        let cpu = Arc::new(Semaphore::new(1));
        let _cpu_hold = cpu.clone().acquire_owned().await.unwrap();

        let ran = Arc::new(AtomicBool::new(false));
        let admission_permit = admission.clone().try_acquire_owned().unwrap();
        assert!(admission.clone().try_acquire_owned().is_err());
        let mut waiter = Box::pin(cpu_prepare(admission_permit, cpu.clone(), {
            let ran = ran.clone();
            move || {
                ran.store(true, Ordering::SeqCst);
                Ok::<u8, (StatusCode, Json<Value>)>(1)
            }
        }));
        // Poll exactly once: with the CPU permit held the waiter must pend
        // without entering the blocking closure.
        let was_pending = std::future::poll_fn(|cx| match waiter.as_mut().poll(cx) {
            Poll::Pending => Poll::Ready(true),
            Poll::Ready(_) => Poll::Ready(false),
        })
        .await;
        assert!(
            was_pending,
            "CPU waiter must pend while the CPU permit is held"
        );
        drop(waiter);
        assert!(
            !ran.load(Ordering::SeqCst),
            "cancelled CPU waiter must never run blocking work"
        );
        let _permit =
            tokio::time::timeout(Duration::from_secs(10), admission.clone().acquire_owned())
                .await
                .expect("admission releases after dropping a pending CPU waiter")
                .unwrap();
    }

    /// Running blocking work keeps its permits across outer cancellation:
    /// aborting while a CPU job (and separately a GPU job) is blocked inside
    /// `spawn_blocking` must not free admission/CPU/GPU early; the permits
    /// stay held until the blocking thread finishes, then release. Entry is a
    /// `Notify` awaited under a timeout; release is awaited as real semaphore
    /// acquisitions under a timeout. No sleeps, no yield-count assumptions.
    #[tokio::test]
    async fn blocking_work_holds_permits_across_cancellation() {
        use std::time::Duration;
        use tokio::sync::{Notify, oneshot};

        // CPU phase: abort the outer waiter mid-blocking; permits stay held.
        {
            let admission = Arc::new(Semaphore::new(1));
            let cpu = Arc::new(Semaphore::new(1));
            let entered = Arc::new(Notify::new());
            let (release_tx, release_rx) = oneshot::channel::<()>();
            let admission_permit = admission.clone().try_acquire_owned().unwrap();
            let handle = tokio::spawn({
                let cpu = cpu.clone();
                let entered = entered.clone();
                async move {
                    let _ = cpu_prepare(admission_permit, cpu, move || {
                        entered.notify_one();
                        let _ = release_rx.blocking_recv();
                        Ok::<u8, (StatusCode, Json<Value>)>(1)
                    })
                    .await;
                }
            });
            tokio::time::timeout(Duration::from_secs(10), entered.notified())
                .await
                .expect("CPU blocking work must start");
            assert!(admission.clone().try_acquire_owned().is_err());
            assert!(cpu.clone().try_acquire_owned().is_err());
            handle.abort();
            let _ = handle.await;
            // The blocking thread still owns both permits: `release` has not
            // been sent yet, so it cannot have exited regardless of how the
            // abort was scheduled.
            assert!(admission.clone().try_acquire_owned().is_err());
            assert!(cpu.clone().try_acquire_owned().is_err());
            let _ = release_tx.send(());
            // Await the actual post-release acquisitions under a timeout
            // instead of polling with yields.
            tokio::time::timeout(Duration::from_secs(10), async {
                let _a = admission.clone().acquire_owned().await.unwrap();
                let _c = cpu.clone().acquire_owned().await.unwrap();
            })
            .await
            .expect("permits release after blocking CPU work finishes");
        }

        // GPU phase: same guarantee for admission + GPU permits.
        {
            let admission = Arc::new(Semaphore::new(1));
            let gpu = Arc::new(Semaphore::new(1));
            let entered = Arc::new(Notify::new());
            let (release_tx, release_rx) = oneshot::channel::<()>();
            let admission_permit = admission.clone().try_acquire_owned().unwrap();
            let handle = tokio::spawn({
                let gpu = gpu.clone();
                let entered = entered.clone();
                async move {
                    let _ = gpu_infer(admission_permit, gpu, move || {
                        entered.notify_one();
                        let _ = release_rx.blocking_recv();
                        Ok::<u8, (StatusCode, Json<Value>)>(1)
                    })
                    .await;
                }
            });
            tokio::time::timeout(Duration::from_secs(10), entered.notified())
                .await
                .expect("GPU blocking work must start");
            assert!(admission.clone().try_acquire_owned().is_err());
            assert!(gpu.clone().try_acquire_owned().is_err());
            handle.abort();
            let _ = handle.await;
            assert!(admission.clone().try_acquire_owned().is_err());
            assert!(gpu.clone().try_acquire_owned().is_err());
            let _ = release_tx.send(());
            tokio::time::timeout(Duration::from_secs(10), async {
                let _a = admission.clone().acquire_owned().await.unwrap();
                let _g = gpu.clone().acquire_owned().await.unwrap();
            })
            .await
            .expect("permits release after blocking GPU work finishes");
        }
    }

    #[test]
    fn decode_failures_map_to_stable_codes() {
        let (status, Json(body)) =
            decode_error_response(decode::DecodeError::Unsupported("he-aac".into()));
        assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert_eq!(body["error"]["code"], "unsupported_audio_codec");

        let (status, Json(body)) =
            decode_error_response(decode::DecodeError::Corrupt("truncated".into()));
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(body["error"]["code"], "unprocessable_audio");

        let (status, Json(body)) =
            decode_error_response(decode::DecodeError::TooLong("too long".into()));
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
        assert_eq!(body["error"]["code"], "payload_too_large");
    }

    /// Shared live-harness helpers. The integration environment provides
    /// the three physical bundles (`TSUMUGI_TEST_REFINED`,
    /// `TSUMUGI_TEST_GENRES`, `TSUMUGI_TEST_CHORDS`) plus a sample M4A/FLAC
    /// (`TSUMUGI_TEST_AUDIO`). `TSUMUGI_TEST_REFINED` is the unified
    /// refined bundle (encoder plus beat/melody/harmony/key heads and the
    /// section head with its decoding metadata). Tests are ignored
    /// otherwise so `cargo test` stays green without multi-GB bundles.
    ///
    /// Device selection stays in the core (e.g. `TSUMUGI_GGML_DEVICE=MTL0`
    /// for macOS Metal): these tests assert decoded musical content, never
    /// backend identity, so the same suite validates Metal on local
    /// audio via `TSUMUGI_TEST_AUDIO` with no committed models or audio.
    struct LiveHarness {
        state: AppState,
        bytes: Vec<u8>,
        boundary: &'static str,
    }

    impl LiveHarness {
        fn load(max_upload_bytes: usize) -> Self {
            Self::load_with(
                tsumugi_ggml::api::ModelPaths {
                    refined: std::env::var("TSUMUGI_TEST_REFINED").unwrap().into(),
                    genres: std::env::var("TSUMUGI_TEST_GENRES").unwrap().into(),
                    chords: std::env::var("TSUMUGI_TEST_CHORDS").unwrap().into(),
                },
                max_upload_bytes,
            )
        }

        fn load_with(paths: tsumugi_ggml::api::ModelPaths, max_upload_bytes: usize) -> Self {
            Self::load_with_flight(paths, max_upload_bytes, 2)
        }

        /// Variant with an explicit admission bound. Live 503 tests use
        /// `max_in_flight = 1` for strict single-flight, or fill all permits
        /// of the default bound; both prove admission-before-body.
        fn load_serial(max_upload_bytes: usize) -> Self {
            Self::load_with_flight(
                tsumugi_ggml::api::ModelPaths {
                    refined: std::env::var("TSUMUGI_TEST_REFINED").unwrap().into(),
                    genres: std::env::var("TSUMUGI_TEST_GENRES").unwrap().into(),
                    chords: std::env::var("TSUMUGI_TEST_CHORDS").unwrap().into(),
                },
                max_upload_bytes,
                1,
            )
        }

        fn load_with_flight(
            paths: tsumugi_ggml::api::ModelPaths,
            max_upload_bytes: usize,
            max_in_flight: usize,
        ) -> Self {
            let engine = tsumugi_ggml::api::Engine::load(paths, 2).unwrap();
            let inference_slots = engine.inference_slots();
            let audio_path = std::env::var("TSUMUGI_TEST_AUDIO").unwrap();
            Self {
                state: AppState {
                    engine: Arc::new(Backend::Local(engine)),
                    admission: Arc::new(Semaphore::new(max_in_flight)),
                    cpu: Arc::new(Semaphore::new(1)),
                    gpu: Arc::new(Semaphore::new(inference_slots)),
                    max_upload_bytes,
                    max_duration_secs: 900,
                    upload_timeout: Duration::from_secs(120),
                },
                bytes: std::fs::read(&audio_path).unwrap(),
                boundary: "test-boundary-1234",
            }
        }

        fn multipart_body(&self, analyses: &[&str], audio: Option<&str>) -> Vec<u8> {
            let boundary = self.boundary;
            let mut body = Vec::new();
            for analysis in analyses {
                body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
                body.extend_from_slice(
                    b"Content-Disposition: form-data; name=\"analysis\"\r\n\r\n",
                );
                body.extend_from_slice(format!("{analysis}\r\n").as_bytes());
            }
            if let Some(filename) = audio {
                body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
                body.extend_from_slice(
                    format!(
                        "Content-Disposition: form-data; name=\"audio\"; filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
                    )
                    .as_bytes(),
                );
                body.extend_from_slice(&self.bytes);
                body.extend_from_slice(b"\r\n");
            }
            body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
            body
        }

        async fn post_raw(
            &self,
            state: &AppState,
            content_type: &str,
            content_length: Option<&str>,
            body: Vec<u8>,
        ) -> (StatusCode, Value, String) {
            use axum::body::to_bytes;
            let app = build_router(state.clone());
            let mut builder = axum::http::Request::builder()
                .method("POST")
                .uri("/v1/analyze")
                .header(header::CONTENT_TYPE, content_type);
            if let Some(len) = content_length {
                builder = builder.header(header::CONTENT_LENGTH, len);
            }
            let response = app
                .oneshot_request(builder.body(axum::body::Body::from(body)).unwrap())
                .await
                .unwrap();
            let status = response.status();
            let response_content_type = response
                .headers()
                .get(header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_string();
            let bytes = to_bytes(response.into_body(), 16 * 1024 * 1024)
                .await
                .unwrap();
            (
                status,
                serde_json::from_slice(&bytes).unwrap(),
                response_content_type,
            )
        }

        fn multipart_content_type(&self) -> String {
            format!("multipart/form-data; boundary={}", self.boundary)
        }
    }

    /// Full-stack validation, busy and cap behavior. Compatible with the
    /// stub core used for isolated checks (all analyses succeed there).
    #[tokio::test]
    #[ignore]
    async fn live_analyze_validation_busy_and_caps() {
        let h = LiveHarness::load(64 * 1024 * 1024);
        let content_type = h.multipart_content_type();

        // Happy path: 200 with `results`/`errors` keyed by analysis.
        let (status, body, _) = h
            .post_raw(
                &h.state,
                &content_type,
                None,
                h.multipart_body(&["genres", "chords"], Some("sample")),
            )
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(body.get("results").is_some(), "{body}");
        assert!(body.get("errors").is_some(), "{body}");

        // Invalid `analysis` value is a 400 with a stable error code.
        let (status, body, _) = h
            .post_raw(
                &h.state,
                &content_type,
                None,
                h.multipart_body(&["nope"], Some("sample")),
            )
            .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["code"], "invalid_request");

        // Unknown fields (S3/URL fetch hints, etc.) are rejected, not fetched.
        let mut bad = h.multipart_body(&["genres"], Some("sample"));
        let extra = format!(
            "--{b}\r\nContent-Disposition: form-data; name=\"s3_url\"\r\n\r\ns3://x\r\n--{b}--\r\n",
            b = h.boundary
        );
        bad.splice(
            bad.len() - format!("--{}--\r\n", h.boundary).len()..,
            extra.into_bytes(),
        );
        let (status, _, _) = h.post_raw(&h.state, &content_type, None, bad).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        // Busy: fill every admission permit (default `max-in-flight` is 2;
        // a `max-in-flight = 1` harness in `live_serial_busy_is_503` covers the
        // strict serial case). Queued requests fail fast with 503 — even when
        // the body itself is invalid (admission is reserved before the body
        // is consumed) or not multipart at all.
        let _held0 = h.state.admission.clone().try_acquire_owned().unwrap();
        let _held1 = h.state.admission.clone().try_acquire_owned().unwrap();
        assert!(
            h.state.admission.clone().try_acquire_owned().is_err(),
            "admission is saturated for the busy check"
        );
        let (status, body, _) = h
            .post_raw(
                &h.state,
                &content_type,
                None,
                h.multipart_body(&["genres"], Some("sample")),
            )
            .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["error"]["code"], "busy");

        let (status, body, _) = h
            .post_raw(
                &h.state,
                &content_type,
                None,
                h.multipart_body(&["nope"], Some("sample")),
            )
            .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        assert_eq!(body["error"]["code"], "busy");

        let (status, body, _) = h
            .post_raw(&h.state, "application/json", None, b"{}".to_vec())
            .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        assert_eq!(body["error"]["code"], "busy");

        // Audio payload cap: a tiny cap rejects the real upload with 413.
        let tiny = LiveHarness::load(16);
        let tiny_content_type = tiny.multipart_content_type();
        let (status, body, _) = tiny
            .post_raw(
                &tiny.state,
                &tiny_content_type,
                None,
                tiny.multipart_body(&["genres"], Some("sample")),
            )
            .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
        assert_eq!(body["error"]["code"], "payload_too_large");

        // Lying/huge Content-Length is rejected as stable JSON 413 without
        // reading the body (framework layer path).
        let (status, body, response_content_type) = h
            .post_raw(
                &h.state,
                &content_type,
                Some("200000000"),
                h.multipart_body(&["genres"], Some("sample")),
            )
            .await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
        assert_eq!(body["error"]["code"], "payload_too_large");
        assert!(response_content_type.starts_with("application/json"),);
    }

    /// Shared genre catalog: exactly 137 `{id, name}` entries in bundle
    /// (model) order, present once at the top level whenever a genre
    /// branch succeeded. `scores[i]` belongs to `genre_tags[i]`; the index
    /// is positional, never the numeric tag id, and neither array is
    /// score-sorted.
    fn assert_genre_tags(body: &Value) -> usize {
        let tags = body
            .get("genre_tags")
            .and_then(Value::as_array)
            .expect("genre responses carry a top-level `genre_tags` catalog");
        assert_eq!(tags.len(), 137, "catalog carries all 137 genre tags");
        for tag in tags {
            assert!(
                tag.get("id").and_then(Value::as_u64).is_some(),
                "every genre tag has a numeric id"
            );
            assert!(
                tag.get("name").and_then(Value::as_str).is_some(),
                "every genre tag has a name"
            );
            assert!(
                tag.get("score").is_none(),
                "catalog tags carry no scores (scores live in `scores` arrays)"
            );
        }
        tags.len()
    }

    /// Compact genre scores: a numeric `scores` array in catalog order.
    /// Length must match the shared catalog; every score is finite. The
    /// array is intentionally not best-first: the top genre is the argmax
    /// index into `genre_tags`.
    fn assert_genre_scores(value: &Value, tag_count: usize) {
        let scores = value
            .get("scores")
            .and_then(Value::as_array)
            .expect("genre payload has a `scores` array");
        assert_eq!(scores.len(), tag_count, "scores line up with the catalog");
        for score in scores {
            let score = score.as_f64().expect("every genre score is numeric");
            assert!(score.is_finite(), "genre scores are finite");
        }
    }

    /// Whole-song genre branch: shared catalog plus one `scores` array in
    /// the same order.
    fn assert_genres_branch(body: &Value) {
        let tag_count = assert_genre_tags(body);
        assert_genre_scores(&body["results"]["genres"], tag_count);
    }

    /// Top genre name: argmax over the compact `scores`, then index into
    /// the shared catalog (positional, not by numeric id).
    fn top_genre_name(body: &Value) -> String {
        let tags = body["genre_tags"]
            .as_array()
            .expect("top genre needs the catalog");
        let scores = body["results"]["genres"]["scores"]
            .as_array()
            .expect("top genre needs whole-song scores");
        let (index, _) = scores
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.as_f64().unwrap().total_cmp(&b.as_f64().unwrap()))
            .expect("scores are non-empty");
        tags[index]["name"]
            .as_str()
            .expect("catalog tag has a name")
            .to_string()
    }

    /// Tracked bars as upstream `HeadBeats` writes them: one entry per
    /// downbeat with its beat count, the `bar_unit` denominator (`unit`)
    /// chosen for it, and the combined `meter` (`"<beats>/<unit>"`).
    /// `meters` lists the candidate beats-per-bar values considered.
    fn assert_bars_value(value: &Value) {
        let bars = value
            .get("bars")
            .and_then(Value::as_array)
            .expect("result has a `bars` array");
        assert!(!bars.is_empty(), "a real song decodes to bars");
        assert!(
            value
                .get("meters")
                .and_then(Value::as_array)
                .is_some_and(|meters| !meters.is_empty()),
            "result has candidate `meters`"
        );
        let mut prev_start = f64::NEG_INFINITY;
        for bar in bars {
            let start = bar["start"].as_f64().expect("every bar has a start");
            let beats = bar["beats"].as_u64().expect("every bar has a beat count");
            let unit = bar["unit"]
                .as_u64()
                .expect("every bar has a `unit` denominator");
            assert!(
                [2, 4, 8, 16].contains(&unit),
                "bar denominator is a beat unit, got {unit}"
            );
            assert_eq!(
                bar["meter"].as_str(),
                Some(format!("{beats}/{unit}").as_str()),
                "bar meter combines its beats and unit"
            );
            assert!(start > prev_start, "bars are ordered");
            prev_start = start;
        }
    }

    /// Chords payload: duration plus non-empty beats/downbeats/keys/chords
    /// with ordered chord intervals carrying literal labels.
    fn assert_chords_value(value: &Value) {
        for key in ["duration", "beats", "downbeats", "keys", "chords"] {
            assert!(value.get(key).is_some(), "chords has `{key}`");
        }
        assert_bars_value(value);
        assert!(
            !value["beats"].as_array().unwrap().is_empty(),
            "a real song decodes to beats"
        );
        let keys = value["keys"].as_array().expect("chords has a `keys` array");
        assert!(!keys.is_empty(), "a real song decodes to keys");
        for key in keys {
            assert!(
                key.get("key").and_then(Value::as_str).is_some(),
                "every key entry names its key"
            );
        }
        let chords = value["chords"]
            .as_array()
            .expect("chords has a `chords` array");
        assert!(!chords.is_empty(), "a real song decodes to chords");
        let mut prev_end = 0.0;
        for chord in chords {
            let start = chord
                .get("start")
                .and_then(Value::as_f64)
                .expect("every chord has a start");
            let end = chord
                .get("end")
                .and_then(Value::as_f64)
                .expect("every chord has an end");
            assert!(start < end, "chord intervals are non-empty");
            assert!(
                start >= prev_end,
                "chord intervals are ordered and non-overlapping"
            );
            prev_end = end;
            assert!(
                chord.get("label").and_then(Value::as_str).is_some(),
                "every chord has a literal label"
            );
        }
    }

    /// Section-genres payload: at least one interval with literal
    /// boundaries/labels/bars, each interval carrying all 137 genre scores
    /// as a compact `scores` array in catalog order. Optional fixture pins
    /// (documented on the meaningful test) check the section count and
    /// label sequence without hardcoding any private filename in the suite
    /// itself.
    fn assert_section_genres_value(body: &Value) {
        let value = &body["results"]["section_genres"];
        for key in ["duration", "beats", "downbeats", "sections"] {
            assert!(value.get(key).is_some(), "section_genres has `{key}`");
        }
        assert_bars_value(value);
        let sections = value["sections"]
            .as_array()
            .expect("section_genres has a `sections` array");
        assert!(!sections.is_empty(), "a real song decodes to sections");
        let tag_count = assert_genre_tags(body);
        let mut prev_end = 0.0;
        for section in sections {
            let start = section
                .get("start")
                .and_then(Value::as_f64)
                .expect("every section has a start");
            let end = section
                .get("end")
                .and_then(Value::as_f64)
                .expect("every section has an end");
            assert!(start < end, "section intervals are non-empty");
            assert!(
                start >= prev_end,
                "section intervals are ordered and non-overlapping"
            );
            prev_end = end;
            assert!(
                section
                    .get("label")
                    .and_then(Value::as_str)
                    .is_some_and(|label| !label.is_empty()),
                "every section has a literal label"
            );
            assert!(
                section
                    .get("bars")
                    .and_then(Value::as_u64)
                    .is_some_and(|bars| bars >= 1),
                "every section spans at least one bar"
            );
            assert_genre_scores(section, tag_count);
        }
        if let Ok(expected) = std::env::var("TSUMUGI_TEST_EXPECT_SECTIONS") {
            let expected: usize = expected
                .parse()
                .expect("TSUMUGI_TEST_EXPECT_SECTIONS parses as usize");
            assert_eq!(
                sections.len(),
                expected,
                "section count matches the fixture pin"
            );
        }
        if let Ok(expected) = std::env::var("TSUMUGI_TEST_EXPECT_LABELS") {
            let expected: Vec<&str> = expected.split(',').map(str::trim).collect();
            let actual: Vec<&str> = sections
                .iter()
                .map(|section| section["label"].as_str().expect("labels are strings"))
                .collect();
            assert_eq!(
                actual, expected,
                "section label sequence matches the fixture pin"
            );
        }
    }

    /// End-to-end musical content on the unified refined bundle: all three
    /// analyses together return HTTP 200 with all three results, each
    /// payload structurally meaningful (one shared 137-tag catalog with
    /// compact whole-song and per-section `scores` in catalog order,
    /// non-empty chord/key/section intervals with literal labels), and
    /// each analysis requested alone still returns 200 (branch
    /// independence: `section_genres` needs no `chords` analysis).
    ///
    /// Intended to run on Metal (`TSUMUGI_GGML_DEVICE=MTL0` with
    /// `TSUMUGI_TEST_AUDIO` pointing at local audio). Optional
    /// pins describe the fixture without hardcoding private filenames in
    /// the suite: `TSUMUGI_TEST_EXPECT_DURATION_SECS` (±2 s),
    /// `TSUMUGI_TEST_EXPECT_TOP_GENRE`, `TSUMUGI_TEST_EXPECT_SECTIONS`
    /// (section count) and `TSUMUGI_TEST_EXPECT_LABELS` (comma-separated
    /// label sequence). No models or audio are committed.
    /// Strict serial admission (`max-in-flight = 1`): holding the single
    /// admission permit makes even a valid upload fail fast with 503 `busy`
    /// before the body is consumed. Model-free 503 ordering is covered in
    /// `admission_is_reserved_before_body`; this exercises the same path
    /// through the real router with real bundles.
    #[tokio::test]
    #[ignore]
    async fn live_serial_busy_is_503() {
        let h = LiveHarness::load_serial(64 * 1024 * 1024);
        let content_type = h.multipart_content_type();
        let _held = h.state.admission.clone().try_acquire_owned().unwrap();
        let (status, body, _) = h
            .post_raw(
                &h.state,
                &content_type,
                None,
                h.multipart_body(&["genres"], Some("sample")),
            )
            .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        assert_eq!(body["error"]["code"], "busy");
    }

    #[tokio::test]
    #[ignore]
    async fn live_unified_results_are_meaningful() {
        let h = LiveHarness::load(64 * 1024 * 1024);
        let content_type = h.multipart_content_type();

        // All three analyses together: one shared encoder pass, HTTP 200.
        let (status, body, _) = h
            .post_raw(
                &h.state,
                &content_type,
                None,
                h.multipart_body(&["genres", "chords", "section_genres"], Some("sample")),
            )
            .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["schema_version"], 2);
        assert!(
            body["errors"]
                .as_object()
                .is_some_and(|errors| errors.is_empty()),
            "unified bundle succeeds everywhere: {body}"
        );
        let duration = body["duration_seconds"]
            .as_f64()
            .expect("duration_seconds is numeric");
        assert!(duration > 0.0, "duration is positive: {body}");
        if let Ok(expected) = std::env::var("TSUMUGI_TEST_EXPECT_DURATION_SECS") {
            let expected: f64 = expected
                .parse()
                .expect("TSUMUGI_TEST_EXPECT_DURATION_SECS parses as f64");
            assert!(
                (duration - expected).abs() < 2.0,
                "duration {duration} is within 2 s of {expected}"
            );
        }
        assert_eq!(body["provenance"]["refined_bundle"], "sheetsage2-refined");

        assert_genres_branch(&body);
        if let Ok(expected) = std::env::var("TSUMUGI_TEST_EXPECT_TOP_GENRE") {
            assert_eq!(
                top_genre_name(&body).as_str(),
                expected.as_str(),
                "top genre matches the fixture pin"
            );
        }
        assert_chords_value(&body["results"]["chords"]);
        assert_section_genres_value(&body);

        // Branch independence: each analysis alone is still HTTP 200 with
        // an empty errors map. Genre branches carry the shared catalog;
        // chords alone omits it.
        for analysis in ["genres", "chords", "section_genres"] {
            let (status, body, _) = h
                .post_raw(
                    &h.state,
                    &content_type,
                    None,
                    h.multipart_body(&[analysis], Some("sample")),
                )
                .await;
            assert_eq!(status, StatusCode::OK, "{analysis}: {body}");
            assert!(
                body["results"].get(analysis).is_some(),
                "{analysis} succeeds alone: {body}"
            );
            assert!(
                body["errors"]
                    .as_object()
                    .is_some_and(|errors| errors.is_empty()),
                "{analysis} has no errors alone: {body}"
            );
            match analysis {
                "genres" => assert_genres_branch(&body),
                "section_genres" => assert_section_genres_value(&body),
                _ => {
                    assert_chords_value(&body["results"]["chords"]);
                    assert!(
                        body.get("genre_tags").is_none(),
                        "chords alone omits the genre catalog: {body}"
                    );
                }
            }
        }
    }
}
