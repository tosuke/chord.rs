use crate::weights::Weights;
use crate::{
    ggml::*,
    graph::{Builder, Node, read},
};
use crate::weights::{Dtype, TensorView};
use std::{borrow::Cow, error::Error};

const WIDTH: i64 = 256;
const QUERIES: i64 = 4;
const STRIDE: i64 = 4;
pub const CLASSES: usize = 784;

pub struct Readout {
    runner: Runner,
    output: Node,
    frames: usize,
}

impl Readout {
    pub fn new(
        weights: &Weights<'_>,
        features: TensorView<'_>,
        threads: i32,
    ) -> Result<Self, Box<dyn Error>> {
        let [steps, queries, width] = features.shape() else {
            return Err("queries must have shape [steps, 4, 256]".into());
        };
        if *steps == 0
            || *queries != QUERIES as usize
            || *width != WIDTH as usize
            || features.dtype() != Dtype::F32
        {
            return Err("expected nonempty F32 queries with shape [steps, 4, 256]".into());
        }
        let runner = Runner::new(threads)?;
        let mut graph = Builder::new(&runner, weights);
        let steps = i64::try_from(*steps)?;
        let frames = steps.checked_mul(STRIDE).ok_or("too many query frames")?;
        let queries = graph.input(&[QUERIES * WIDTH, steps], features.data());
        let output = readout_node(&mut graph, queries, steps)?;
        graph.prepare(&runner, output)?;
        Ok(Self {
            runner,
            output,
            frames: frames as usize,
        })
    }

    pub fn compute(&mut self) -> Result<(), &'static str> {
        self.runner.compute()
    }

    pub fn logits(&self) -> Vec<f32> {
        unsafe { read(self.output, self.frames * CLASSES) }
    }
}

pub(crate) fn readout_node(
    graph: &mut Builder<'_>,
    queries: Node,
    steps: i64,
) -> Result<Node, Box<dyn Error>> {
    graph.prefix.clear();
    let ctx = graph.ctx;
    let frames = steps.checked_mul(STRIDE).ok_or("too many query frames")?;
    let queries = unsafe { ggml_reshape_2d(ctx, queries, QUERIES * WIDTH, steps) };
    let merged = graph.linear(queries, "merge", QUERIES * WIDTH, WIDTH)?;
    let upsample = upsample_weights(graph)?;
    let upsample_bias = graph.weight("up.bias", &[WIDTH])?;
    unsafe {
        let projected = ggml_mul_mat(ctx, upsample, merged);
        let up = ggml_add(
            ctx,
            ggml_reshape_2d(ctx, projected, WIDTH, frames),
            upsample_bias,
        );
        let norm = graph.norm(up, "adapter.0", WIDTH)?;
        let hidden = graph.linear(norm, "adapter.1", WIDTH, WIDTH)?;
        let adapter = graph.linear(ggml_gelu_erf(ctx, hidden), "adapter.4", WIDTH, WIDTH)?;
        graph.linear(ggml_add(ctx, up, adapter), "out", WIDTH, CLASSES as i64)
    }
}

fn upsample_weights(graph: &mut Builder<'_>) -> Result<Node, Box<dyn Error>> {
    // Kernel size equals stride, so the transposed convolution has no
    // overlapping frames. Project each step into four consecutive frames.
    // Static transposed-conv shard: the [WIDTH, WIDTH, STRIDE] GGUF bytes
    // are reordered once on cache miss; the GPU upload is then reused.
    let tensor = graph.tensor("up.weight", &[WIDTH, WIDTH, STRIDE])?;
    let name = format!("{}{}up.weight", graph.namespace, graph.prefix);
    let dims = [WIDTH, WIDTH * STRIDE];
    let elem = tensor.dtype().bytes();
    let raw = tensor.data();
    graph.constant_weight(&tensor, &name, &dims, move || {
        Cow::Owned(reorder_upsample_bytes(raw, elem))
    })
}

/// Pure reorder for the static transposed-conv shard: [WIDTH, WIDTH, STRIDE]
/// GGUF bytes into `[WIDTH, WIDTH * STRIDE]` layout. Called only inside the
/// `constant_weight` cache-miss closure; unit-tested below.
fn reorder_upsample_bytes(raw: &[u8], elem: usize) -> Vec<u8> {
    let mut reordered = Vec::with_capacity(raw.len());
    for phase in 0..STRIDE {
        for out_channel in 0..WIDTH {
            for in_channel in 0..WIDTH {
                let element = (in_channel * WIDTH + out_channel) * STRIDE + phase;
                let offset = element as usize * elem;
                reordered.extend_from_slice(&raw[offset..offset + elem]);
            }
        }
    }
    reordered
}

#[cfg(test)]
mod tests {
    use super::{STRIDE, WIDTH, reorder_upsample_bytes};

    #[test]
    fn upsample_reorder_preserves_length_and_spot_checks() {
        let raw: Vec<u8> = (0..(WIDTH * WIDTH * STRIDE) as usize)
            .map(|i| (i % 251) as u8)
            .collect();
        let out = reorder_upsample_bytes(&raw, 1);
        assert_eq!(out.len(), raw.len());
        // (phase 0, out 0, in 0) maps to element 0.
        assert_eq!(out[0], raw[0]);
        // (phase 0, out 0, in 1) maps to element (1*WIDTH+0)*STRIDE+0.
        assert_eq!(out[1], raw[(WIDTH as usize) * (STRIDE as usize)]);
        // Last position maps to the final strided element.
        let last = ((STRIDE - 1) * WIDTH * WIDTH + (WIDTH - 1) * WIDTH + (WIDTH - 1)) as usize;
        assert_eq!(out[out.len() - 1], raw[last]);
    }
}
