use crate::{
    ggml::*,
    graph::{Builder, Node, read},
    weights::Weights,
};
use crate::weights::{Dtype, TensorView};
use std::error::Error;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const WIDTH: i64 = 256;
const HEADS: i64 = 8;
const HEAD: i64 = WIDTH / HEADS;
const ROWS: i64 = 172;
const QUERIES: i64 = 4;

pub fn run(weights: &Weights<'_>, tokens: TensorView<'_>, threads: i32) -> Result<Vec<f32>> {
    let [batch, steps, rows, width] = tokens.shape() else {
        return Err("expected chord tokens with shape [batch, steps, 172, 256]".into());
    };
    if *batch == 0
        || *steps == 0
        || *rows != ROWS as usize
        || *width != WIDTH as usize
        || tokens.dtype() != Dtype::F32
    {
        return Err(
            "expected nonempty F32 chord tokens with shape [batch, steps, 172, 256]".into(),
        );
    }
    let (batch, steps) = (i64::try_from(*batch)?, i64::try_from(*steps)?);
    let mut runner = Runner::new(threads)?;
    let mut graph = Builder::new(&runner, weights);
    let x = graph.input(&[WIDTH, ROWS, steps, batch], tokens.data());
    let output = query_node(&mut graph, x, batch, steps)?;
    graph.prepare(&runner, output)?;
    runner.compute()?;
    Ok(unsafe { read(output, (QUERIES * WIDTH * steps * batch) as usize) })
}

pub(crate) fn query_node(graph: &mut Builder<'_>, mut x: Node, batch: i64, steps: i64) -> Result<Node> {
    let ctx = graph.ctx;
    let row_positions = positions(graph, ROWS, batch * steps);
    let time_positions = positions(graph, steps, batch * ROWS);
    let last_time_positions = positions(graph, steps, batch * QUERIES);
    unsafe {
        for layer in 0..6 {
            graph.prefix = format!("notes.row_layers.{layer}.");
            let row = ggml_reshape_3d(ctx, x, WIDTH, ROWS, batch * steps);
            // The final time block processes each row independently, and
            // the readout only consumes the last four rows.
            let rows = if layer == 5 { QUERIES } else { ROWS };
            let row = block(graph, row, ROWS, batch * steps, row_positions, rows)?;
            let row = ggml_reshape_4d(ctx, row, WIDTH, rows, steps, batch);
            let time = ggml_cont(ctx, ggml_permute(ctx, row, 0, 2, 1, 3));
            let time = ggml_reshape_3d(ctx, time, WIDTH, steps, batch * rows);
            graph.prefix = format!("notes.time_layers.{layer}.");
            let positions = if layer == 5 {
                last_time_positions
            } else {
                time_positions
            };
            let time = block(graph, time, steps, batch * rows, positions, steps)?;
            let time = ggml_reshape_4d(ctx, time, WIDTH, steps, rows, batch);
            x = ggml_cont(ctx, ggml_permute(ctx, time, 0, 2, 1, 3));
        }
        graph.prefix = "notes.".into();
        let queries = ggml_reshape_3d(ctx, x, WIDTH, QUERIES, steps * batch);
        norm(graph, queries, "norm")
    }
}

fn positions(graph: &mut Builder<'_>, length: i64, groups: i64) -> Node {
    // Deliberately dynamic: request-dependent RoPE position ids (length and
    // batch grouping vary per crop), not a model weight. Stays per-graph.
    let data: Vec<_> = (0..length * groups)
        .flat_map(|i| ((i % length) as i32).to_le_bytes())
        .collect();
    graph.input_type(&[length * groups], data, GGML_TYPE_I32)
}

fn norm(graph: &mut Builder<'_>, x: Node, name: &str) -> Result<Node> {
    let gamma = graph.weight(&format!("{name}.gamma"), &[WIDTH])?;
    unsafe {
        Ok(ggml_mul(
            graph.ctx,
            ggml_rms_norm(graph.ctx, x, 1e-6),
            gamma,
        ))
    }
}

fn block(
    graph: &mut Builder<'_>,
    x: Node,
    length: i64,
    groups: i64,
    positions: Node,
    queries: i64,
) -> Result<Node> {
    let ctx = graph.ctx;
    unsafe {
        let x = ggml_reshape_2d(ctx, x, WIDTH, length * groups);
        let h = norm(graph, x, "attention.norm")?;
        let packed = graph.linear(h, "attention.qkv", WIDTH, 3 * WIDTH)?;
        let split = |index: usize| {
            let width_bytes = WIDTH as usize * 4;
            let part = ggml_view_2d(
                ctx,
                packed,
                WIDTH,
                length * groups,
                width_bytes * 3,
                width_bytes * index,
            );
            ggml_reshape_4d(ctx, ggml_cont(ctx, part), HEAD, HEADS, length, groups)
        };
        let layout = |x| ggml_cont(ctx, ggml_permute(ctx, x, 0, 2, 1, 3));
        let rope = |x| {
            // Reset positions for each independent group using the 3D RoPE layout.
            let flat = ggml_reshape_3d(ctx, x, HEAD, HEADS, length * groups);
            let rotated = ggml_rope(ctx, flat, positions, HEAD as i32, 0);
            ggml_reshape_4d(ctx, rotated, HEAD, HEADS, length, groups)
        };
        let q = layout(rope(split(0)));
        let q = if queries == length {
            q
        } else {
            let row = HEAD as usize * size_of::<f32>();
            let view = ggml_view_4d(
                ctx,
                q,
                HEAD,
                queries,
                HEADS,
                groups,
                row,
                row * length as usize,
                row * (length * HEADS) as usize,
                row * (length - queries) as usize,
            );
            ggml_cont(ctx, view)
        };
        let k = layout(rope(split(1)));
        let v = layout(split(2));
        let scale = (HEAD as f32).sqrt().recip();
        let y = if let Some(flash) = graph.flash_attention(q, k, v, scale) {
            flash
        } else {
            // Collapse the two independent batch axes. This gives the older
            // Vulkan matmul kernel a single contiguous batch stride.
            let flat = |a| ggml_reshape_3d(ctx, a, HEAD, length, HEADS * groups);
            let logits = ggml_mul_mat(
                ctx,
                flat(k),
                ggml_reshape_3d(ctx, q, HEAD, queries, HEADS * groups),
            );
            let v = ggml_cont(ctx, ggml_transpose(ctx, flat(v)));
            let probabilities = ggml_soft_max_ext(ctx, logits, std::ptr::null_mut(), scale, 0.0);
            let y = ggml_mul_mat(ctx, v, probabilities);
            let y = ggml_reshape_4d(ctx, y, HEAD, queries, HEADS, groups);
            ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3))
        };
        let select = |x| {
            if queries == length {
                return x;
            }
            let row = WIDTH as usize * size_of::<f32>();
            let view = ggml_view_3d(
                ctx,
                x,
                WIDTH,
                queries,
                groups,
                row,
                row * length as usize,
                row * (length - queries) as usize,
            );
            ggml_reshape_2d(ctx, ggml_cont(ctx, view), WIDTH, queries * groups)
        };
        let x = select(x);
        let h = select(h);
        let gates = ggml_sigmoid(ctx, graph.linear(h, "attention.gates", WIDTH, HEADS)?);
        let gates = ggml_reshape_4d(ctx, gates, 1, HEADS, queries, groups);
        let y = ggml_reshape_2d(ctx, ggml_mul(ctx, y, gates), WIDTH, queries * groups);
        let x = ggml_add(ctx, x, graph.linear(y, "attention.out", WIDTH, WIDTH)?);
        let h = norm(graph, x, "ffn.0")?;
        let y = ggml_gelu_erf(ctx, graph.linear(h, "ffn.1", WIDTH, 4 * WIDTH)?);
        let y = graph.linear(y, "ffn.4", 4 * WIDTH, WIDTH)?;
        Ok(ggml_reshape_3d(
            ctx,
            ggml_add(ctx, x, y),
            WIDTH,
            queries,
            groups,
        ))
    }
}
