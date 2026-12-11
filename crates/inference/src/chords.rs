use crate::weights::Weights;
use crate::{
    ggml::*,
    graph::{Builder, Node, read},
};
use crate::weights::{Dtype, TensorView};
use std::error::Error;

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
    let tensor = graph.tensor("up.weight", &[WIDTH, WIDTH, STRIDE])?;
    let raw = tensor.data();
    let elem = tensor.dtype().bytes();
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
    Ok(graph.input_type(&[WIDTH, WIDTH * STRIDE], reordered, tensor.ggml_dtype()))
}
