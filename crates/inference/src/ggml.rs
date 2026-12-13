use std::{ffi::CString, ptr::NonNull, rc::Rc};

#[path = "resident.rs"]
pub(crate) mod resident;

// Engine-lane contract path; used by the engine worker lane and by tests.
pub use self::resident::InferenceRuntime;
use self::resident::{RequestGpu, current_gpu};
pub use llama_cpp_sys_2::*;
pub use llama_cpp_sys_2::{
    ggml_backend as Backend, ggml_cgraph as Graph, ggml_context as Context,
    ggml_gallocr as Allocator, ggml_init_params as InitParams, ggml_tensor as Tensor,
};

pub struct Runner {
    pub ctx: NonNull<Context>,
    pub(crate) backend: NonNull<Backend>,
    allocator: NonNull<Allocator>,
    graph: NonNull<Graph>,
    /// Keeps the shared request backend and resident leaves alive until
    /// after this runner releases its scratch. `None` means this runner
    /// owns its backend directly (CPU and unscoped CLI use).
    request: Option<Rc<RequestGpu>>,
}

impl Runner {
    pub fn new(threads: i32) -> Result<Self, &'static str> {
        let device = std::env::var("TSUMUGI_GGML_DEVICE").unwrap_or_else(|_| "CPU".into());
        Self::on_device(threads, &device)
    }

    pub fn on_device(threads: i32, device: &str) -> Result<Self, &'static str> {
        // Share an execution backend only within the current request.
        if let Some(owner) = Self::scoped_owner(device) {
            let backend = owner.backend()?;
            return Self::with_backend(threads, device, backend, Some(owner));
        }
        let backend_name = CString::new(device).map_err(|_| "invalid ggml backend name")?;
        // SAFETY: the backend is freshly created here and owned by the runner.
        let backend = unsafe {
            if device == "CPU" {
                ggml_backend_cpu_init()
            } else {
                ggml_backend_init_by_name(backend_name.as_ptr(), std::ptr::null())
            }
        };
        let Some(backend) = NonNull::new(backend) else {
            return Err("requested ggml backend is unavailable");
        };
        // SAFETY: `backend` is live and owned; `with_backend` takes over
        // ownership on success and frees it on failure below.
        unsafe { Self::with_backend_owned(threads, device, backend) }
    }

    fn scoped_owner(device: &str) -> Option<Rc<RequestGpu>> {
        // `CPU` never shares: many CPU heads run in parallel with varying
        // thread counts, each with its own backend.
        if device == "CPU" {
            return None;
        }
        let owner = current_gpu()?;
        if owner.device() != device {
            return None;
        }
        Some(owner)
    }

    /// Build a fresh context/graph/allocator around `backend`.
    fn with_backend(
        threads: i32,
        device: &str,
        backend: NonNull<Backend>,
        request: Option<Rc<RequestGpu>>,
    ) -> Result<Self, &'static str> {
        const NODES: usize = 16384;
        let owns_backend = request.is_none();
        // SAFETY: The context owns metadata, the allocator owns graph
        // storage, and all pointers created from this context are used
        // within the runner's lifetime. A resident runner additionally holds
        // its owner `Rc`, so the shared backend outlives this runner even if
        // the runtime is dropped first.
        unsafe {
            let Some(ctx) = NonNull::new(ggml_init(InitParams {
                mem_size: NODES * ggml_tensor_overhead()
                    + ggml_graph_overhead_custom(NODES, false),
                mem_buffer: std::ptr::null_mut(),
                no_alloc: true,
            })) else {
                if owns_backend {
                    ggml_backend_free(backend.as_ptr());
                }
                return Err("failed to allocate ggml context");
            };
            let Some(graph) = NonNull::new(ggml_new_graph_custom(ctx.as_ptr(), NODES, false))
            else {
                if owns_backend {
                    ggml_backend_free(backend.as_ptr());
                }
                ggml_free(ctx.as_ptr());
                return Err("failed to allocate ggml graph");
            };
            if device == "CPU" {
                ggml_backend_cpu_set_n_threads(backend.as_ptr(), threads);
            }
            let buffer_type = ggml_backend_get_default_buffer_type(backend.as_ptr());
            let Some(allocator) = NonNull::new(ggml_gallocr_new(buffer_type)) else {
                if owns_backend {
                    ggml_backend_free(backend.as_ptr());
                }
                ggml_free(ctx.as_ptr());
                return Err("failed to create graph allocator");
            };
            Ok(Self {
                ctx,
                backend,
                allocator,
                graph,
                request,
            })
        }
    }

    /// Ownership-taking wrapper for freshly created backends.
    unsafe fn with_backend_owned(
        threads: i32,
        device: &str,
        backend: NonNull<Backend>,
    ) -> Result<Self, &'static str> {
        // SAFETY: caller guarantees `backend` is freshly created and owned.
        // `with_backend` frees it on failure when there is no resident owner.
        Self::with_backend(threads, device, backend, None)
    }

    pub unsafe fn allocate(&self, outputs: &[*mut Tensor]) -> Result<(), String> {
        unsafe {
            for &output in outputs {
                ggml_set_output(output);
                ggml_build_forward_expand(self.graph.as_ptr(), output);
            }
            let graph = self.graph.as_ptr();
            for i in 0..ggml_graph_n_nodes(graph) {
                let node = ggml_graph_node(graph, i);
                if !ggml_backend_supports_op(self.backend.as_ptr(), node) {
                    let name = std::ffi::CStr::from_ptr(ggml_op_desc(node)).to_string_lossy();
                    return Err(format!(
                        "requested ggml backend does not support {name} at graph node {i}"
                    ));
                }
            }
            ggml_gallocr_alloc_graph(self.allocator.as_ptr(), self.graph.as_ptr())
                .then_some(())
                .ok_or_else(|| "failed to allocate ggml graph".to_string())
        }
    }

    pub fn compute(&mut self) -> Result<(), &'static str> {
        let status =
            unsafe { ggml_backend_graph_compute(self.backend.as_ptr(), self.graph.as_ptr()) };
        if status == GGML_STATUS_SUCCESS {
            Ok(())
        } else {
            Err("ggml graph computation failed")
        }
    }
}

impl Drop for Runner {
    fn drop(&mut self) {
        unsafe {
            // Synchronize while the backend is guaranteed live (owned, or
            // retained by our request Rc), then release scratch before
            // the retained owner is dropped with the remaining fields.
            ggml_backend_synchronize(self.backend.as_ptr());
            ggml_gallocr_free(self.allocator.as_ptr());
            ggml_free(self.ctx.as_ptr());
            if self.request.is_none() {
                ggml_backend_free(self.backend.as_ptr());
            }
        }
        // The request owner drops with the fields, after scratch is freed.
    }
}
