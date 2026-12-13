//! Immutable GPU weight residency for the inference thread.
//!
//! The engine worker lane constructs one [`InferenceRuntime`] on the
//! inference thread and runs every request window inside
//! [`InferenceRuntime::run`]. While the closure executes, the thread-local
//! slot holds a same-thread [`Rc`] to a [`RequestGpu`]. Its execution
//! backend is shared within the request, then freed so native graph caches,
//! scratch pools and error state cannot carry over to the next request.
//! The immutable weights in [`ResidentGpu`] are shared across requests.
//! [`Runner::new`] retains the request owner, so an escaping runner keeps
//! both its execution backend and its weight buffers alive. Each runner
//! still owns a fresh GGML context, graph and allocator.
//!
//! Weight tensors live in a dedicated long-lived GGML context owned by the
//! [`ResidentGpu`] and in chunked backend buffers (an aligned bump arena):
//!
//! * cache key = (source mmap pointer, source length, full
//!   `namespace + prefix + name`, ggml dims, ggml dtype). The pointer/length
//!   pair identifies the engine's read-only mmap for the runtime's thread
//!   lifetime; every engine owns its runtime, so mappings never cross
//!   engines and no static cross-engine key exists. Only model weights with
//!   caller-invariant dims may use this path, so the map stays bounded;
//!   request-specific inputs and scratch are never cached.
//! * transform closures run only on a miss; hits reuse the persisted typed
//!   tensor without another `ggml_backend_tensor_set`.
//! * resident leaves are pre-allocated (`data != NULL`, `buffer != NULL`),
//!   so `ggml_gallocr_alloc_graph` treats them as pre-allocated and never
//!   reallocates or frees them early. They are plain immutable leaves
//!   (named, no input/output flags) usable as cross-context `src` pointers.
//! * drop order is synchronize backend, free chunk buffers, free resident
//!   context, free backend. Allocation failures return errors; there is no
//!   silent GPU fallback. [`ResidentGpu::drop`] always frees the backend,
//!   even if the inner borrow is unexpectedly taken.
//! * meta-pool exhaustion never reaches `ggml_new_object` (which aborts in
//!   debug): `insert` preflights `ggml_used_mem` + `ggml_tensor_overhead`
//!   against `ggml_get_mem_size`, validates dims/dtype/bytes with checked
//!   arithmetic, and uses only checked offset arithmetic for chunk bumps.
//!
//! CPU backends stay unshared: [`InferenceRuntime`] holds no GPU owner for
//! `CPU`, [`Runner`] always creates a fresh CPU backend (many CPU heads run
//! in parallel with varying thread counts), and unscoped CLI use (no
//! runtime) keeps the previous per-request behaviour for every device.

use crate::ggml::{
    Backend, Context, Tensor, ggml_backend_buffer_get_base, ggml_backend_buffer_get_size,
    ggml_backend_buffer_set_usage, ggml_backend_buft_alloc_buffer,
    ggml_backend_buft_get_alignment, ggml_backend_buft_get_alloc_size,
    ggml_backend_buft_get_max_size, ggml_backend_buffer_free, ggml_backend_free,
    ggml_backend_dev_init, ggml_backend_get_default_buffer_type, ggml_backend_get_device,
    ggml_backend_init_by_name, ggml_backend_synchronize, ggml_backend_tensor_alloc,
    ggml_backend_tensor_set, ggml_free, ggml_get_mem_size, ggml_init, ggml_init_params,
    ggml_nbytes, ggml_new_tensor, ggml_tensor_overhead, ggml_type_size, ggml_used_mem,
    GGML_BACKEND_BUFFER_USAGE_WEIGHTS, GGML_STATUS_SUCCESS, GGML_TYPE_COUNT,
};
use std::{
    cell::{OnceCell, RefCell},
    collections::HashMap,
    ffi::CString,
    ptr::NonNull,
    rc::Rc,
};

/// Number of tensor structs the resident context can hold.
///
/// Weights are bounded (model callers use invariant dims), so a fixed
/// metadata arena is sufficient; exhaustion returns an error instead of
/// growing silently. Preflighted before every `ggml_new_tensor`.
const RESIDENT_CTX_TENSORS: usize = 32768;
/// Preferred chunk size for resident backend buffers (64 MiB).
const CHUNK_SIZE: usize = 64 * 1024 * 1024;
/// Maximum ggml dims supported (`ggml_new_tensor` asserts 1..=4).
const MAX_DIMS: usize = 4;

thread_local! {
    static CURRENT: RefCell<Option<Rc<RequestGpu>>> = const { RefCell::new(None) };
}

/// Clone the active request without holding a TLS borrow across backend calls.
pub(crate) fn current_gpu() -> Option<Rc<RequestGpu>> {
    CURRENT.with(|cell| cell.borrow().clone())
}

pub(crate) struct RequestGpu {
    weights: Rc<ResidentGpu>,
    execution: OnceCell<Result<NonNull<Backend>, &'static str>>,
}

impl RequestGpu {
    pub(crate) fn device(&self) -> &str {
        self.weights.device()
    }

    pub(crate) fn backend(&self) -> Result<NonNull<Backend>, &'static str> {
        *self.execution.get_or_init(|| {
            // Use exactly the device that owns the resident buffer type. The
            // allocation backend remains live but never executes a graph.
            let backend = unsafe {
                let device = ggml_backend_get_device(self.weights.backend.as_ptr());
                ggml_backend_dev_init(device, std::ptr::null())
            };
            NonNull::new(backend).ok_or("failed to create request ggml backend")
        })
    }

    fn uses_backend(&self, backend: NonNull<Backend>) -> bool {
        self.execution.get() == Some(&Ok(backend))
    }
}

impl Drop for RequestGpu {
    fn drop(&mut self) {
        if let Some(Ok(backend)) = self.execution.take() {
            // Drop the execution backend before releasing the resident weights.
            unsafe {
                ggml_backend_synchronize(backend.as_ptr());
                ggml_backend_free(backend.as_ptr());
            }
        }
    }
}

/// Cache key for one persisted weight tensor.
///
/// * `src_ptr`/`src_len`: identity of the source mmap slice
///   (`TensorView::data()` pointer/length). Per-engine mappings have the
///   thread lifetime and unique source pointers, so keys never collide
///   across engines (each engine owns its runtime).
/// * `name`: full `namespace + prefix + name`, so bundled heads with the
///   same short name stay distinct.
/// * `dims`: ggml dims as passed to the graph (contiguous layout).
/// * `dtype`: ggml dtype tag (typed tensors: F32 stays F32, F16 stays F16).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct ResidentKey {
    src_ptr: usize,
    src_len: usize,
    name: String,
    dims: Vec<i64>,
    dtype: u32,
}

/// Snapshot of residency counters and byte accounting.
#[derive(Clone, Copy, Debug, Default)]
pub struct ResidentStats {
    /// Cache hits (reused without upload).
    pub hits: u64,
    /// Cache misses (each uploaded exactly once).
    pub misses: u64,
    /// Total weight bytes uploaded (sum of `data.len()` on misses).
    pub upload_bytes: u64,
    /// Sum of backend alloc sizes for retained tensors (includes padding).
    pub retained_bytes: usize,
    /// Sum of chunk buffer sizes.
    pub buffer_bytes: usize,
    /// Number of retained tensors.
    pub tensors: usize,
}

struct Chunk {
    buffer: NonNull<crate::ggml::ggml_backend_buffer>,
    size: usize,
    offset: usize,
}

struct ResidentInner {
    ctx: NonNull<Context>,
    buft: *mut crate::ggml::ggml_backend_buffer_type,
    chunks: Vec<Chunk>,
    map: HashMap<ResidentKey, NonNull<Tensor>>,
    hits: u64,
    misses: u64,
    upload_bytes: u64,
    retained_bytes: usize,
    buffer_bytes: usize,
}

/// Allocation backend plus immutable weights owned by one inference thread.
struct ResidentGpu {
    device: String,
    backend: NonNull<Backend>,
    inner: RefCell<ResidentInner>,
}

impl ResidentGpu {
    pub(crate) fn device(&self) -> &str {
        &self.device
    }

    fn stats(&self) -> ResidentStats {
        let inner = self.inner.borrow();
        ResidentStats {
            hits: inner.hits,
            misses: inner.misses,
            upload_bytes: inner.upload_bytes,
            retained_bytes: inner.retained_bytes,
            buffer_bytes: inner.buffer_bytes,
            tensors: inner.map.len(),
        }
    }

    fn find(
        &self,
        src_ptr: usize,
        src_len: usize,
        name: &str,
        dims: &[i64],
        dtype: u32,
    ) -> Option<NonNull<Tensor>> {
        let key = ResidentKey {
            src_ptr,
            src_len,
            name: name.to_string(),
            dims: dims.to_vec(),
            dtype,
        };
        let mut inner = self.inner.borrow_mut();
        if let Some(&node) = inner.map.get(&key) {
            inner.hits += 1;
            Some(node)
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn insert(
        &self,
        src_ptr: usize,
        src_len: usize,
        name: &str,
        dims: &[i64],
        dtype: u32,
        bytes: &[u8],
    ) -> Result<NonNull<Tensor>, Box<dyn std::error::Error>> {
        validate_dims_dtype_bytes(dims, dtype, bytes, name)?;
        let key = ResidentKey {
            src_ptr,
            src_len,
            name: name.to_string(),
            dims: dims.to_vec(),
            dtype,
        };
        let mut inner = self.inner.borrow_mut();
        if let Some(&node) = inner.map.get(&key) {
            inner.hits += 1;
            return Ok(node);
        }
        let ctx = inner.ctx;
        let buft = inner.buft;
        if buft.is_null() {
            return Err("resident weights require a GPU buffer type".into());
        }
        // Preflight the meta pool: `ggml_new_object` aborts in debug builds
        // on exhaustion, so never call FFI without capacity.
        let used = unsafe { ggml_used_mem(ctx.as_ptr()) };
        let capacity = unsafe { ggml_get_mem_size(ctx.as_ptr()) };
        let need = unsafe { ggml_tensor_overhead() };
        let end = used
            .checked_add(need)
            .ok_or("resident context size overflow")?;
        if end > capacity {
            return Err(
                "resident ggml context exhausted (too many unique weights)".into(),
            );
        }
        // SAFETY: preflighted above; the tensor struct is owned by the
        // resident context for the owner lifetime.
        let node = unsafe {
            ggml_new_tensor(ctx.as_ptr(), dtype, dims.len() as i32, dims.as_ptr())
        };
        if node.is_null() {
            return Err("resident ggml context exhausted".into());
        }
        // SAFETY: `node` is a live tensor struct; `buft` is the backend's
        // borrowed buffer type.
        let alloc_size = unsafe { ggml_backend_buft_get_alloc_size(buft, node) };
        if alloc_size == 0 {
            return Err("ggml backend reports zero alloc size".into());
        }
        let nbytes = unsafe { ggml_nbytes(node) };
        if nbytes != bytes.len() {
            return Err(format!(
                "resident weight size mismatch for {name}: tensor needs {nbytes}, got {}",
                bytes.len()
            )
            .into());
        }
        let align = unsafe { ggml_backend_buft_get_alignment(buft) };
        let align = align.max(1);
        let max_size = unsafe { ggml_backend_buft_get_max_size(buft) };
        // Bump-allocate inside existing chunks with base-aware alignment,
        // all checked to avoid wrapping.
        let mut placed: Option<(usize, usize)> = None;
        for (index, chunk) in inner.chunks.iter().enumerate() {
            // SAFETY: chunk buffers are live until owner `Drop`.
            let base =
                unsafe { ggml_backend_buffer_get_base(chunk.buffer.as_ptr()) } as usize;
            if base == 0 {
                continue;
            }
            let addr = base
                .checked_add(chunk.offset)
                .ok_or("resident offset overflow")?;
            let pad = (align - (addr % align)) % align;
            let start = chunk
                .offset
                .checked_add(pad)
                .ok_or("resident offset overflow")?;
            let end = start
                .checked_add(alloc_size)
                .ok_or("resident size overflow")?;
            if end <= chunk.size {
                let abs = base
                    .checked_add(start)
                    .ok_or("resident address overflow")?;
                placed = Some((index, abs));
                break;
            }
        }
        let (chunk_index, abs_addr) = match placed {
            Some(v) => v,
            None => {
                let need = alloc_size.checked_add(align).ok_or("resident size overflow")?;
                let chunk_size = CHUNK_SIZE.max(need);
                if max_size != 0 && chunk_size > max_size {
                    return Err("resident weight exceeds backend max buffer size".into());
                }
                // SAFETY: `buft` is live; the new buffer is owned by this
                // owner and freed in `Drop`.
                let buffer = unsafe { ggml_backend_buft_alloc_buffer(buft, chunk_size) };
                let Some(buffer) = NonNull::new(buffer) else {
                    return Err("failed to allocate resident GPU buffer".into());
                };
                unsafe {
                    ggml_backend_buffer_set_usage(
                        buffer.as_ptr(),
                        GGML_BACKEND_BUFFER_USAGE_WEIGHTS,
                    )
                };
                let base =
                    unsafe { ggml_backend_buffer_get_base(buffer.as_ptr()) } as usize;
                if base == 0 {
                    unsafe { ggml_backend_buffer_free(buffer.as_ptr()) };
                    return Err("resident GPU buffer has no base pointer".into());
                }
                let size = unsafe { ggml_backend_buffer_get_size(buffer.as_ptr()) };
                if size < alloc_size {
                    unsafe { ggml_backend_buffer_free(buffer.as_ptr()) };
                    return Err("resident GPU buffer too small".into());
                }
                let pad = (align - (base % align)) % align;
                let offset = pad.checked_add(alloc_size).ok_or("resident offset overflow")?;
                if offset > size {
                    unsafe { ggml_backend_buffer_free(buffer.as_ptr()) };
                    return Err("resident GPU buffer too small".into());
                }
                let abs = base.checked_add(pad).ok_or("resident address overflow")?;
                inner.chunks.push(Chunk {
                    buffer,
                    size,
                    offset,
                });
                let index = inner.chunks.len() - 1;
                inner.buffer_bytes += size;
                (index, abs)
            }
        };
        // Advance the bump offset for the reused-chunk case; the new-chunk
        // case already set it above.
        if placed.is_some() {
            let chunk = &mut inner.chunks[chunk_index];
            let base =
                unsafe { ggml_backend_buffer_get_base(chunk.buffer.as_ptr()) } as usize;
            let off = abs_addr
                .checked_sub(base)
                .ok_or("resident address underflow")?;
            chunk.offset = off.checked_add(alloc_size).ok_or("resident offset overflow")?;
        }
        let chunk_buffer = inner.chunks[chunk_index].buffer;
        // SAFETY: `abs_addr` was range-checked inside its chunk, the tensor
        // has no buffer yet and is not a view.
        let status = unsafe {
            ggml_backend_tensor_alloc(
                chunk_buffer.as_ptr(),
                node,
                abs_addr as *mut std::ffi::c_void,
            )
        };
        if status != GGML_STATUS_SUCCESS {
            return Err("failed to bind resident weight to GPU buffer".into());
        }
        // SAFETY: `bytes` length was checked against `ggml_nbytes`; the
        // tensor is now bound to a live backend buffer.
        unsafe {
            ggml_backend_tensor_set(node, bytes.as_ptr().cast(), 0, bytes.len());
        }
        let node = NonNull::new(node).ok_or("resident tensor is null")?;
        inner.map.insert(key, node);
        inner.misses += 1;
        inner.upload_bytes += bytes.len() as u64;
        inner.retained_bytes += alloc_size;
        Ok(node)
    }
}

impl Drop for ResidentGpu {
    fn drop(&mut self) {
        unsafe {
            ggml_backend_synchronize(self.backend.as_ptr());
            // Synchronize first, then free chunk buffers, resident context,
            // and finally the backend. The backend is always freed, even if
            // the inner borrow is unexpectedly taken.
            if let Ok(mut inner) = self.inner.try_borrow_mut() {
                for chunk in inner.chunks.drain(..) {
                    ggml_backend_buffer_free(chunk.buffer.as_ptr());
                }
                inner.map.clear();
                ggml_free(inner.ctx.as_ptr());
                inner.buft = std::ptr::null_mut();
                inner.retained_bytes = 0;
                inner.buffer_bytes = 0;
            }
            ggml_backend_free(self.backend.as_ptr());
        }
    }
}

/// Validate dims/dtype before any ggml FFI.
///
/// Rejects empty or >4 dims, non-positive dims, and unknown dtypes so
/// `ggml_new_tensor` never sees an invalid shape (its asserts would abort).
pub(crate) fn validate_shape(
    dims: &[i64],
    dtype: u32,
    name: &str,
) -> Result<usize, Box<dyn std::error::Error>> {
    if dims.is_empty() || dims.len() > MAX_DIMS {
        return Err(format!("invalid dims for resident weight {name}").into());
    }
    if dtype >= GGML_TYPE_COUNT {
        return Err(format!("invalid dtype for resident weight {name}").into());
    }
    let type_size = unsafe { ggml_type_size(dtype) };
    if type_size == 0 {
        return Err(format!("unsupported dtype for resident weight {name}").into());
    }
    let mut elements: usize = 1;
    for &d in dims {
        if d < 1 {
            return Err(format!("invalid dim for resident weight {name}").into());
        }
        let dim = usize::try_from(d).map_err(|_| format!("dim overflow for {name}"))?;
        elements = elements
            .checked_mul(dim)
            .ok_or_else(|| format!("shape overflow for resident weight {name}"))?;
    }
    let expected = elements
        .checked_mul(type_size)
        .ok_or_else(|| format!("size overflow for resident weight {name}"))?;
    Ok(expected)
}

fn validate_dims_dtype_bytes(
    dims: &[i64],
    dtype: u32,
    bytes: &[u8],
    name: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let expected = validate_shape(dims, dtype, name)?;
    if expected != bytes.len() {
        return Err(format!(
            "resident weight size mismatch for {name}: dims need {expected}, got {}",
            bytes.len()
        )
        .into());
    }
    Ok(())
}

/// Owned GPU backend plus immutable resident weights for one inference thread.
///
/// Created and owned by the engine worker lane on the inference thread;
/// `run` scopes an [`Rc`] clone for [`Runner::new`] reuse. `Rc` is
/// `!Send + !Sync`, so neither the runtime nor any resident runner crosses
/// threads.
pub struct InferenceRuntime {
    gpu: Option<Rc<ResidentGpu>>,
}

impl InferenceRuntime {
    /// Create the thread-owned backend. `CPU` holds no shared backend and
    /// no residency (per-request CPU backends stay unchanged). Any other
    /// `TSUMUGI_GGML_DEVICE` value initializes the resident allocation backend
    /// at startup; failure is an error with no silent fallback.
    pub fn new(threads: i32) -> Result<Self, Box<dyn std::error::Error>> {
        let _ = threads;
        let device =
            std::env::var("TSUMUGI_GGML_DEVICE").unwrap_or_else(|_| "CPU".to_string());
        if device == "CPU" {
            return Ok(Self { gpu: None });
        }
        let name = CString::new(device.clone()).map_err(|_| "invalid ggml backend name")?;
        // SAFETY: null parameters request the default device; the returned
        // backend is owned by the new `ResidentGpu` and freed in its `Drop`.
        let backend = unsafe { ggml_backend_init_by_name(name.as_ptr(), std::ptr::null()) };
        let Some(backend) = NonNull::new(backend) else {
            return Err("requested ggml backend is unavailable".into());
        };
        // SAFETY: backend is live; the buffer type is borrowed, not owned.
        let buft = unsafe { ggml_backend_get_default_buffer_type(backend.as_ptr()) };
        if buft.is_null() {
            unsafe { ggml_backend_free(backend.as_ptr()) };
            return Err("ggml backend has no default buffer type".into());
        }
        let mem_size = RESIDENT_CTX_TENSORS
            .checked_mul(unsafe { ggml_tensor_overhead() })
            .ok_or("resident context size overflow")?;
        // SAFETY: owned context for tensor structs only (`no_alloc`); data
        // lives in chunk buffers. Freed in `ResidentGpu::drop` after
        // synchronizing and freeing those buffers.
        let ctx = unsafe {
            ggml_init(ggml_init_params {
                mem_size,
                mem_buffer: std::ptr::null_mut(),
                no_alloc: true,
            })
        };
        let Some(ctx) = NonNull::new(ctx) else {
            unsafe { ggml_backend_free(backend.as_ptr()) };
            return Err("failed to allocate resident ggml context".into());
        };
        Ok(Self {
            gpu: Some(Rc::new(ResidentGpu {
                device,
                backend,
                inner: RefCell::new(ResidentInner {
                    ctx,
                    buft,
                    chunks: Vec::new(),
                    map: HashMap::new(),
                    hits: 0,
                    misses: 0,
                    upload_bytes: 0,
                    retained_bytes: 0,
                    buffer_bytes: 0,
                }),
            })),
        })
    }

    /// Scope a fresh execution backend (created on first use) around `f`.
    /// Saves and restores any outer scope even if `f` panics. Runners keep
    /// the request owner alive if they escape this scope.
    pub fn run<T>(&self, f: impl FnOnce() -> T) -> T {
        struct Guard {
            prev: Option<Rc<RequestGpu>>,
        }
        impl Drop for Guard {
            fn drop(&mut self) {
                CURRENT.with(|cell| *cell.borrow_mut() = self.prev.take());
            }
        }
        let prev = CURRENT.with(|cell| {
            let mut slot = cell.borrow_mut();
            let prev = slot.take();
            *slot = self.gpu.as_ref().map(|weights| Rc::new(RequestGpu {
                weights: Rc::clone(weights),
                execution: OnceCell::new(),
            }));
            prev
        });
        let _guard = Guard { prev };
        f()
    }

    /// Device string this runtime was created for (`TSUMUGI_GGML_DEVICE`,
    /// `CPU` when unset). Engine-lane contract for per-request logging and
    /// explicit backend-choice tests.
    pub fn device(&self) -> &str {
        self.gpu.as_ref().map(|gpu| gpu.device()).unwrap_or("CPU")
    }

    /// Whether weight residency is active (non-CPU backend owned).
    /// Test-only helper for backend-choice assertions.
    #[cfg(test)]
    pub fn is_resident(&self) -> bool {
        self.gpu.is_some()
    }

    /// Current counters plus retained/buffer byte accounting.
    pub fn stats(&self) -> ResidentStats {
        self.gpu.as_ref().map(|gpu| gpu.stats()).unwrap_or_default()
    }
}

/// Resident lookup for [`Builder`](crate::graph::Builder) weights.
///
/// Returns the persisted node on a hit without running any transform.
/// `None` means residency is inactive (unscoped CLI or CPU, or a backend
/// mismatch for an explicitly CPU-scoped runner inside a GPU scope): the
/// caller must use the normal upload path.
pub(crate) fn lookup(
    src_ptr: usize,
    src_len: usize,
    full_name: &str,
    dims: &[i64],
    dtype: u32,
    builder_backend: NonNull<Backend>,
) -> Option<NonNull<Tensor>> {
    let gpu = current_gpu()?;
    if !gpu.uses_backend(builder_backend) {
        return None;
    }
    gpu.weights.find(src_ptr, src_len, full_name, dims, dtype)
}

/// Resident insert for [`Builder`](crate::graph::Builder) weights.
///
/// Returns `None` when residency is inactive (caller falls back to uploads).
/// On active residency returns `Some(Ok(node))` after uploading exactly
/// once, or `Some(Err)` for allocation errors (no silent fallback).
#[allow(clippy::too_many_arguments)]
pub(crate) fn insert(
    src_ptr: usize,
    src_len: usize,
    full_name: &str,
    dims: &[i64],
    dtype: u32,
    bytes: &[u8],
    builder_backend: NonNull<Backend>,
) -> Option<Result<NonNull<Tensor>, Box<dyn std::error::Error>>> {
    let gpu = current_gpu()?;
    if !gpu.uses_backend(builder_backend) {
        return None;
    }
    Some(gpu.weights.insert(src_ptr, src_len, full_name, dims, dtype, bytes))
}

/// `TSUMUGI_TIMINGS` helper: per-scope retained/upload evidence.
///
/// Prints cumulative hits/misses/upload bytes plus retained and buffer bytes
/// when a runtime is scoped; silent otherwise so CLI output is unchanged.
pub(crate) fn eprintln_stats(scope: &str, scope_uploads: usize, scope_bytes: usize) {
    if !crate::timings::graph_enabled() {
        return;
    }
    match current_gpu() {
        Some(gpu) => {
            let stats = gpu.weights.stats();
            eprintln!(
                "{scope}: graph uploads {scope_uploads} tensors {scope_bytes} bytes; \
                 resident hits={} misses={} upload_bytes={} retained={} buffers={} tensors={}",
                stats.hits,
                stats.misses,
                stats.upload_bytes,
                stats.retained_bytes,
                stats.buffer_bytes,
                stats.tensors
            );
        }
        None => {
            eprintln!("{scope}: graph uploads {scope_uploads} tensors {scope_bytes} bytes");
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::ggml::InferenceRuntime as ContractRuntime;
    use crate::graph::{self, Builder};
    use crate::weights::{Dtype, TensorView, Weights};
    use std::borrow::Cow;

    fn dummy_weights_bytes() -> Vec<u8> {
        use gguf_rs_lib::builder::GGUFBuilder;
        use gguf_rs_lib::format::MetadataValue;
        let builder = GGUFBuilder::new()
            .add_metadata(
                "general.architecture",
                MetadataValue::String("test".to_string()),
            )
            .add_metadata("bundle.kind", MetadataValue::String("test".to_string()));
        let (bytes, _) = builder
            .add_f32_tensor("w", vec![4], vec![10.0, 20.0, 30.0, 40.0])
            .expect("tensor")
            .build_to_bytes()
            .expect("build");
        bytes
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn warm_resident_weight_has_no_stale_output() {
        let bundle = dummy_weights_bytes();
        let weights = Weights::parse(&bundle).expect("parse");
        let runtime = ContractRuntime::new(2).expect("runtime");
        let before = runtime.stats();

        // Source weight bytes owned by the test (mmap analogue): pointer
        // identity plus full name/dims/dtype form the cache key.
        let source_f32 = vec![10.0f32, 20.0, 30.0, 40.0];
        let source_bytes = f32_bytes(&source_f32);
        let source = TensorView::new(Dtype::F32, vec![4], &source_bytes).expect("view");

        // First graph: fresh runner/builder/scratch, mul resident * input.
        let first = runtime.run(|| {
            let runner = crate::ggml::Runner::new(2).expect("runner");
            let mut builder = Builder::new(&runner, &weights);
            let hit_before = runtime.stats().hits;
            let w = builder
                .constant_weight(&source, "w", &[4], || Cow::Borrowed(&source_bytes))
                .expect("weight");
            let x = builder.input(&[4], Cow::Owned(f32_bytes(&[1.0, 2.0, 3.0, 4.0])));
            let y = unsafe { crate::ggml::ggml_mul(builder.ctx, w, x) };
            builder.prepare(&runner, y).expect("prepare");
            let mut runner = runner;
            runner.compute().expect("compute");
            let values = unsafe { graph::read(y, 4) };
            (values, hit_before)
        });
        assert_eq!(first.0, vec![10.0, 40.0, 90.0, 160.0]);

        let mid = runtime.stats();
        // Second graph: fresh runner/builder with different input values and
        // an extra add node (different graph shape) reusing the same weight.
        let second_transform_calls = std::cell::Cell::new(0);
        let second = runtime.run(|| {
            let runner = crate::ggml::Runner::new(2).expect("runner");
            let mut builder = Builder::new(&runner, &weights);
            let w = builder
                .constant_weight(&source, "w", &[4], || {
                    second_transform_calls.set(1);
                    Cow::Borrowed(source_bytes.as_slice())
                })
                .expect("weight");
            let x = builder.input(&[4], Cow::Owned(f32_bytes(&[5.0, 6.0, 7.0, 8.0])));
            let y = unsafe {
                let m = crate::ggml::ggml_mul(builder.ctx, w, x);
                crate::ggml::ggml_add(builder.ctx, m, x)
            };
            builder.prepare(&runner, y).expect("prepare");
            let mut runner = runner;
            runner.compute().expect("compute");
            unsafe { graph::read(y, 4) }
        });
        // (w*x)+x with w=[10,20,30,40], x=[5,6,7,8].
        assert_eq!(second, vec![55.0, 126.0, 217.0, 328.0]);
        // Different inputs give different outputs: no stale reuse of scratch.
        assert_ne!(first.0, second);

        let after = runtime.stats();
        if runtime.is_resident() {
            // One upload total; the warm run hit without transforming again.
            assert_eq!(mid.misses, before.misses + 1);
            assert_eq!(after.misses, mid.misses);
            assert_eq!(after.hits, mid.hits + 1);
            assert_eq!(second_transform_calls.get(), 0);
            assert!(after.retained_bytes > 0);
            assert!(after.buffer_bytes >= after.retained_bytes);
        } else {
            // CPU/unscoped fallback stays correct; the transform runs per
            // request and no resident bytes are retained.
            assert_eq!(second_transform_calls.get(), 1);
            assert_eq!(after.retained_bytes, 0);
        }
    }

    #[test]
    fn weight_api_reuses_typed_tensor() {
        let bundle = dummy_weights_bytes();
        let weights = Weights::parse(&bundle).expect("parse");
        let runtime = ContractRuntime::new(2).expect("runtime");
        let source_bytes = f32_bytes(&[10.0, 20.0, 30.0, 40.0]);
        let before = runtime.stats();

        let first = runtime.run(|| {
            let runner = crate::ggml::Runner::new(2).expect("runner");
            let mut builder = Builder::new(&runner, &weights);
            let w = builder.weight("w", &[4]).expect("weight");
            let x = builder.input(&[4], Cow::Owned(f32_bytes(&[1.0, 1.0, 1.0, 1.0])));
            let y = unsafe { crate::ggml::ggml_mul(builder.ctx, w, x) };
            builder.prepare(&runner, y).expect("prepare");
            let mut runner = runner;
            runner.compute().expect("compute");
            unsafe { graph::read(y, 4) }
        });
        assert_eq!(first, vec![10.0, 20.0, 30.0, 40.0]);

        let mid = runtime.stats();
        let _ = source_bytes;
        let second = runtime.run(|| {
            let runner = crate::ggml::Runner::new(2).expect("runner");
            let mut builder = Builder::new(&runner, &weights);
            let w = builder.weight("w", &[4]).expect("weight");
            let x = builder.input(&[4], Cow::Owned(f32_bytes(&[2.0, 2.0, 2.0, 2.0])));
            let y = unsafe { crate::ggml::ggml_mul(builder.ctx, w, x) };
            builder.prepare(&runner, y).expect("prepare");
            let mut runner = runner;
            runner.compute().expect("compute");
            unsafe { graph::read(y, 4) }
        });
        assert_eq!(second, vec![20.0, 40.0, 60.0, 80.0]);

        let after = runtime.stats();
        if runtime.is_resident() {
            assert_eq!(mid.misses, before.misses + 1);
            assert_eq!(after.misses, mid.misses);
            assert_eq!(after.hits, mid.hits + 1);
        }
    }

    fn dummy_f16_weights_bytes() -> Vec<u8> {
        use gguf_rs_lib::builder::GGUFBuilder;
        use gguf_rs_lib::format::MetadataValue;
        use gguf_rs_lib::tensor::TensorType;
        let f16: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect();
        let builder = GGUFBuilder::new()
            .add_metadata(
                "general.architecture",
                MetadataValue::String("test".to_string()),
            )
            .add_metadata("bundle.kind", MetadataValue::String("test".to_string()));
        let (bytes, _) = builder
            .add_tensor("wf16", vec![4], TensorType::F16, f16)
            .expect("tensor")
            .build_to_bytes()
            .expect("build");
        bytes
    }

    #[test]
    fn weight_f32_reuses_typed_f16_tensor() {
        let bundle = dummy_f16_weights_bytes();
        let weights = Weights::parse(&bundle).expect("parse");
        let runtime = ContractRuntime::new(2).expect("runtime");
        let before = runtime.stats();

        let first = runtime.run(|| {
            let runner = crate::ggml::Runner::new(2).expect("runner");
            let mut builder = Builder::new(&runner, &weights);
            let w = builder.weight_f32("wf16", &[4]).expect("weight");
            let x = builder.input(&[4], Cow::Owned(f32_bytes(&[1.0, 1.0, 1.0, 1.0])));
            let y = unsafe { crate::ggml::ggml_mul(builder.ctx, w, x) };
            builder.prepare(&runner, y).expect("prepare");
            let mut runner = runner;
            runner.compute().expect("compute");
            unsafe { graph::read(y, 4) }
        });
        assert_eq!(first, vec![1.0, 2.0, 3.0, 4.0]);

        let mid = runtime.stats();
        let second = runtime.run(|| {
            let runner = crate::ggml::Runner::new(2).expect("runner");
            let mut builder = Builder::new(&runner, &weights);
            let w = builder.weight_f32("wf16", &[4]).expect("weight");
            let x = builder.input(&[4], Cow::Owned(f32_bytes(&[10.0, 10.0, 10.0, 10.0])));
            let y = unsafe { crate::ggml::ggml_mul(builder.ctx, w, x) };
            builder.prepare(&runner, y).expect("prepare");
            let mut runner = runner;
            runner.compute().expect("compute");
            unsafe { graph::read(y, 4) }
        });
        assert_eq!(second, vec![10.0, 20.0, 30.0, 40.0]);
        assert_ne!(first, second);

        let after = runtime.stats();
        if runtime.is_resident() {
            // Typed F16 persisted once; the warm run casts in-graph with no
            // new upload.
            assert_eq!(mid.misses, before.misses + 1);
            assert_eq!(after.misses, mid.misses);
            assert_eq!(after.hits, mid.hits + 1);
        }
    }

    #[test]
    fn execution_backend_is_request_scoped() {
        let runtime = ContractRuntime::new(2).expect("runtime");
        if !runtime.is_resident() {
            return;
        }
        let finished = runtime.run(|| {
            let request = super::current_gpu().expect("request scope");
            let first = crate::ggml::Runner::on_device(2, runtime.device()).expect("runner");
            let second = crate::ggml::Runner::on_device(2, runtime.device()).expect("runner");
            assert_eq!(first.backend, second.backend);
            assert_ne!(first.backend, request.weights.backend);
            let nested = runtime.run(|| {
                let runner = crate::ggml::Runner::on_device(2, runtime.device()).expect("runner");
                assert_ne!(first.backend, runner.backend);
                let nested = super::current_gpu().expect("nested request scope");
                assert!(std::rc::Rc::ptr_eq(&request.weights, &nested.weights));
                std::rc::Rc::downgrade(&nested)
            });
            assert!(nested.upgrade().is_none());
            assert!(std::rc::Rc::ptr_eq(&request, &super::current_gpu().unwrap()));
            std::rc::Rc::downgrade(&request)
        });
        assert!(finished.upgrade().is_none());
        assert!(super::current_gpu().is_none());
    }

    #[test]
    fn escaping_runner_outlives_runtime() {
        // A runner/graph built inside `run` retains its resident owner, so
        // dropping the runtime before compute/drop is safe on every backend
        // (live Metal proof when available, no fixture).
        let bundle = dummy_weights_bytes();
        let weights = Weights::parse(&bundle).expect("parse");
        let runtime = ContractRuntime::new(2).expect("runtime");
        let source_f32 = vec![2.0f32, 3.0, 4.0, 5.0];
        let source_bytes = f32_bytes(&source_f32);
        let source = TensorView::new(Dtype::F32, vec![4], &source_bytes).expect("view");
        let (runner, output) = runtime.run(|| {
            let runner = crate::ggml::Runner::new(2).expect("runner");
            let mut builder = Builder::new(&runner, &weights);
            let w = builder
                .constant_weight(&source, "w", &[4], || Cow::Borrowed(&source_bytes))
                .expect("weight");
            let x = builder.input(&[4], Cow::Owned(f32_bytes(&[3.0, 2.0, 1.0, 0.5])));
            let y = unsafe { crate::ggml::ggml_mul(builder.ctx, w, x) };
            builder.prepare(&runner, y).expect("prepare");
            (runner, y)
        });
        drop(runtime);
        let mut runner = runner;
        runner.compute().expect("compute after runtime drop");
        let values = unsafe { graph::read(output, 4) };
        assert_eq!(values, vec![6.0, 6.0, 4.0, 2.5]);
    }

    #[test]
    fn resident_rejects_bad_dims_before_ffi() {
        let bundle = dummy_weights_bytes();
        let weights = Weights::parse(&bundle).expect("parse");
        let runtime = ContractRuntime::new(2).expect("runtime");
        let source_bytes = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
        let source = TensorView::new(Dtype::F32, vec![4], &source_bytes).expect("view");
        runtime.run(|| {
            let runner = crate::ggml::Runner::new(2).expect("runner");
            let mut builder = Builder::new(&runner, &weights);
            assert!(builder.constant_weight(&source, "w", &[], || Cow::Borrowed(&source_bytes)).is_err());
            assert!(builder.constant_weight(&source, "w", &[0], || Cow::Borrowed(&source_bytes)).is_err());
            assert!(builder
                .constant_weight(&source, "w", &[4, 4], || Cow::Borrowed(&source_bytes))
                .is_err());
        });
    }
}
