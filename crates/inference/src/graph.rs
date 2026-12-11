use crate::ggml::*;
use crate::weights::{TensorView, Weights};
use std::{borrow::Cow, cell::Cell, error::Error};

pub type Node = *mut Tensor;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Numeric shape for [`Builder::attention`].
#[derive(Clone, Copy, Debug)]
pub struct AttentionShape {
    pub width: i64,
    pub heads: i64,
    pub queries: i64,
    pub scale: f32,
}

pub struct Builder<'a> {
    pub ctx: *mut Context,
    backend: std::ptr::NonNull<Backend>,
    weights: &'a Weights<'a>,
    uploads: Vec<(Node, Cow<'a, [u8]>)>,
    attention_counts: Cell<(usize, usize)>,
    pub prefix: String,
    /// Tensor namespace for bundled heads (e.g. `beat.` inside
    /// `sheetsage2-refined.gguf`).
    /// Single-model graphs use the empty namespace.
    pub namespace: String,
}

impl<'a> Builder<'a> {
    pub fn new(runner: &Runner, weights: &'a Weights<'a>) -> Self {
        Self {
            ctx: runner.ctx.as_ptr(),
            backend: runner.backend,
            weights,
            uploads: Vec::new(),
            attention_counts: Cell::new((0, 0)),
            prefix: String::new(),
            namespace: String::new(),
        }
    }

    /// Bundle-aware builder sharing one GGUF with several tensor namespaces
    /// (used for the refined heads inside `sheetsage2-refined.gguf`).
    pub fn with_namespace(runner: &Runner, weights: &'a Weights<'a>, namespace: &str) -> Self {
        let mut builder = Self::new(runner, weights);
        builder.namespace = namespace.to_string();
        builder
    }

    pub fn set_weights(&mut self, weights: &'a Weights<'a>) {
        self.weights = weights;
        self.prefix.clear();
        self.namespace.clear();
    }

    pub fn backend(&self) -> std::ptr::NonNull<Backend> {
        self.backend
    }

    pub fn input(&mut self, dims: &[i64], bytes: impl Into<Cow<'a, [u8]>>) -> Node {
        self.input_type(dims, bytes, GGML_TYPE_F32)
    }

    pub fn input_type(
        &mut self,
        dims: &[i64],
        bytes: impl Into<Cow<'a, [u8]>>,
        dtype: ggml_type,
    ) -> Node {
        let node = self.input_slot(dims, dtype);
        self.uploads.push((node, bytes.into()));
        node
    }

    pub fn input_slot(&self, dims: &[i64], dtype: ggml_type) -> Node {
        unsafe {
            // ggml stores dimension zero contiguously. Safetensors stores the last
            // dimension contiguously, so callers pass the dimensions in reverse.
            let node = ggml_new_tensor(self.ctx, dtype, dims.len() as i32, dims.as_ptr());
            ggml_set_input(node);
            // Retain this buffer across repeated evaluations of the graph.
            ggml_set_output(node);
            node
        }
    }

    pub fn tensor(&self, name: &str, shape: &[i64]) -> Result<TensorView<'a>> {
        let name = format!("{}{}{name}", self.namespace, self.prefix);
        let tensor = self.weights.tensor(&name, shape)?;
        if !tensor
            .shape()
            .iter()
            .copied()
            .eq(shape.iter().map(|&d| d as usize))
        {
            return Err(format!("unexpected dtype or shape for {name}").into());
        }
        Ok(tensor)
    }

    pub fn weight(&mut self, name: &str, dims: &[i64]) -> Result<Node> {
        let fullname = format!("{}{}{name}", self.namespace, self.prefix);
        let shape: Vec<_> = dims.iter().rev().copied().collect();
        let view = self.weights.tensor(&fullname, &shape)?;
        let expected: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        if view.shape() != expected.as_slice() {
            return Err(format!("unexpected shape for {fullname}").into());
        }
        // Persisted GPU path reuses the typed tensor without another upload;
        // CPU and unscoped CLI fall back to per-request uploads below.
        let bytes: &'a [u8] = view.data();
        self.constant_weight(&view, name, dims, || Cow::Borrowed(bytes))
    }

    /// Transformed (or plain) weight with immutable GPU residency.
    ///
    /// * `source.dtype()` selects the persisted ggml dtype; `data()` must
    ///   return bytes matching `dims` in that dtype (same check as uploads).
    /// * cache key = (source mmap pointer/length, full
    ///   `namespace + prefix + name`, ggml `dims`, dtype). Model callers must
    ///   use invariant dims so the map stays bounded; inputs and scratch
    ///   must use [`Builder::input`] and are never cached.
    /// * the transform runs only on a miss; hits return the resident leaf
    ///   with no `tensor_set`. Unscoped CLI (no runtime) and CPU still
    ///   return a valid graph node via the normal upload path.
    /// * the resident node is a cross-context immutable leaf
    ///   (`data/buffer` pre-allocated), so the per-request allocator treats
    ///   it as pre-allocated and never frees it early.
    pub fn constant_weight(
        &mut self,
        source: &TensorView<'a>,
        name: &str,
        dims: &[i64],
        data: impl FnOnce() -> Cow<'a, [u8]>,
    ) -> Result<Node> {
        let full = format!("{}{}{name}", self.namespace, self.prefix);
        let dtype = source.ggml_dtype();
        // Validate shape/dtype before any FFI on every path (CPU fallback
        // included); `ggml_new_tensor` asserts would otherwise abort.
        let expected = crate::ggml::resident::validate_shape(dims, dtype, &full)?;
        let src_ptr = source.data().as_ptr() as usize;
        let src_len = source.data().len();
        if let Some(node) =
            crate::ggml::resident::lookup(src_ptr, src_len, &full, dims, dtype, self.backend)
        {
            return Ok(node.as_ptr());
        }
        let bytes = data();
        if bytes.len() != expected {
            return Err(format!(
                "resident weight size mismatch for {full}: dims need {expected}, got {}",
                bytes.len()
            )
            .into());
        }
        if let Some(result) = crate::ggml::resident::insert(
            src_ptr,
            src_len,
            &full,
            dims,
            dtype,
            &bytes,
            self.backend,
        ) {
            return result.map(|node| node.as_ptr());
        }
        Ok(self.input_type(dims, bytes, dtype))
    }

    /// Weight node as F32 for elementwise ops: `mul`/`add` require equal
    /// operand types on Metal, so an F16-stored weight is cast in-graph.
    pub fn weight_f32(&mut self, name: &str, dims: &[i64]) -> Result<Node> {
        let node = self.weight(name, dims)?;
        unsafe {
            if (*node).type_ == GGML_TYPE_F16 {
                Ok(ggml_cast(self.ctx, node, GGML_TYPE_F32))
            } else {
                Ok(node)
            }
        }
    }

    pub fn norm(&mut self, x: Node, name: &str, width: i64) -> Result<Node> {
        self.norm_eps(x, name, width, 1e-5)
    }

    pub fn norm_eps(&mut self, x: Node, name: &str, width: i64, eps: f32) -> Result<Node> {
        let w = self.weight(&format!("{name}.weight"), &[width])?;
        let b = self.weight(&format!("{name}.bias"), &[width])?;
        unsafe {
            let normalized = ggml_norm(self.ctx, x, eps);
            Ok(ggml_add(self.ctx, ggml_mul(self.ctx, normalized, w), b))
        }
    }

    pub fn linear(&mut self, x: Node, name: &str, input: i64, output: i64) -> Result<Node> {
        let w = self.weight(&format!("{name}.weight"), &[input, output])?;
        let b = self.weight(&format!("{name}.bias"), &[output])?;
        unsafe { Ok(ggml_add(self.ctx, ggml_mul_mat(self.ctx, w, x), b)) }
    }

    /// Inputs must be live, compatible tensors of this graph.
    pub unsafe fn flash_attention(&self, q: Node, k: Node, v: Node, scale: f32) -> Option<Node> {
        unsafe {
            let (k, v) = if std::env::var_os("TSUMUGI_TRIAL_KV16").is_some() {
                (
                    ggml_cast(self.ctx, k, GGML_TYPE_F16),
                    ggml_cast(self.ctx, v, GGML_TYPE_F16),
                )
            } else {
                (k, v)
            };
            let flash =
                ggml_flash_attn_ext(self.ctx, q, k, v, std::ptr::null_mut(), scale, 0.0, 0.0);
            ggml_flash_attn_ext_set_prec(flash, GGML_PREC_F32);
            let enabled =
                std::env::var_os("TSUMUGI_FLASH_ATTENTION").is_none_or(|value| value != "0");
            let supported = enabled && ggml_backend_supports_op(self.backend.as_ptr(), flash);
            let (fused, fallback) = self.attention_counts.get();
            self.attention_counts.set((
                fused + usize::from(supported),
                fallback + usize::from(!supported),
            ));
            supported.then_some(flash)
        }
    }

    /// Attention shape for [`Builder::attention`]: head width, head count,
    /// query length and softmax scale. Groups the four numeric parameters
    /// so tiled flash/matmul fallback stays a single call.
    /// Inputs are [head width, time, heads]. The output is
    /// [head width, heads, query time], matching ggml's flash attention.
    pub unsafe fn attention(&self, q: Node, k: Node, v: Node, shape: AttentionShape) -> Node {
        unsafe {
            let AttentionShape {
                width,
                heads,
                queries,
                scale,
            } = shape;
            let ctx = self.ctx;
            if let Some(flash) = self.flash_attention(q, k, v, scale) {
                return flash;
            }
            // Tile only the query axis. Every softmax still sees all keys.
            let q = ggml_cont(ctx, q);
            let k = ggml_cont(ctx, k);
            let v = ggml_cont(ctx, ggml_transpose(ctx, v));
            let row = width as usize * 4;
            // Keep the largest score matrix well below one full attention window.
            let vulkan = std::ffi::CStr::from_ptr(ggml_backend_name(self.backend.as_ptr()))
                .to_bytes()
                .starts_with(b"Vulkan");
            let tile = if vulkan { 1024 } else { 256 };
            let mut pieces = Vec::new();
            for start in (0..queries).step_by(tile as usize) {
                let count = tile.min(queries - start);
                let query = ggml_view_3d(
                    ctx,
                    q,
                    width,
                    count,
                    heads,
                    row,
                    queries as usize * row,
                    start as usize * row,
                );
                let logits = ggml_mul_mat(ctx, k, ggml_cont(ctx, query));
                let probabilities =
                    ggml_soft_max_ext(ctx, logits, std::ptr::null_mut(), scale, 0.0);
                let attended = ggml_mul_mat(ctx, v, probabilities);
                pieces.push(ggml_cont(ctx, ggml_permute(ctx, attended, 0, 2, 1, 3)));
            }
            while pieces.len() > 1 {
                pieces = pieces
                    .chunks(2)
                    .map(|pair| match pair {
                        [a, b] => ggml_concat(ctx, *a, *b, 2),
                        [a] => *a,
                        _ => unreachable!(),
                    })
                    .collect();
            }
            pieces[0]
        }
    }

    pub fn prepare(self, runner: &Runner, output: Node) -> Result<()> {
        self.prepare_outputs(runner, &[output])
    }

    pub fn prepare_outputs(self, runner: &Runner, outputs: &[Node]) -> Result<()> {
        let (flash, fallback) = self.attention_counts.get();
        if flash + fallback > 0 && std::env::var_os("TSUMUGI_TIMINGS").is_some() {
            eprintln!("attention graph: {flash} flash, {fallback} matmul/softmax");
        }
        let scope_tensors = self.uploads.len();
        let scope_bytes: usize = self.uploads.iter().map(|(_, data)| data.len()).sum();
        unsafe {
            runner.allocate(outputs)?;
            for (tensor, data) in self.uploads {
                assert_eq!(ggml_nbytes(tensor), data.len());
                ggml_backend_tensor_set(tensor, data.as_ptr().cast(), 0, data.len());
            }
        }
        // Per-scope evidence: graph uploads plus cumulative resident
        // hits/misses/upload bytes and retained/buffer bytes, so a warm
        // request shows zero new weight uploads.
        crate::ggml::resident::eprintln_stats("graph", scope_tensors, scope_bytes);
        Ok(())
    }
}

/// The caller supplies a live and allocated F32 tensor with exactly `count` elements.
pub unsafe fn read(output: Node, count: usize) -> Vec<f32> {
    let mut values = vec![0.0_f32; count];
    unsafe {
        assert_eq!(ggml_nbytes(output), size_of_val(&*values));
        ggml_backend_tensor_get(output, values.as_mut_ptr().cast(), 0, size_of_val(&*values));
    }
    values
}

/// The caller supplies a live, allocated graph input.
pub unsafe fn write_input(input: Node, bytes: &[u8]) -> Result<()> {
    unsafe {
        if ggml_nbytes(input) != bytes.len() {
            return Err("unexpected graph input size".into());
        }
        ggml_backend_tensor_set(input, bytes.as_ptr().cast(), 0, bytes.len());
    }
    Ok(())
}

pub fn f32_le_bytes(values: &[f32]) -> Cow<'_, [u8]> {
    #[cfg(target_endian = "little")]
    {
        // f32 has no padding and the byte slice borrows the input.
        Cow::Borrowed(unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values))
        })
    }
    #[cfg(target_endian = "big")]
    Cow::Owned(
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    )
}
