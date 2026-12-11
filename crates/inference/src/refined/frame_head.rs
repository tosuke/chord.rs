use crate::{
    ggml::*,
    graph::{Builder, Node, f32_le_bytes, read},
    weights::Weights,
};
use crate::weights::{Dtype, TensorView};
use std::error::Error;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const WIDTH: i64 = 1024;
const LAYERS: i64 = 25;

/// Frame head inside `sheetsage2-refined.gguf`: `namespace` is
/// `beat.`/`melody.`/`harmony.` for the respective head.
pub fn run_namespaced(
    namespace: &str,
    kind: &str,
    weights: &Weights<'_>,
    states: TensorView<'_>,
    threads: i32,
) -> Result<Vec<f32>> {
    let &[25, frames, 1024] = states.shape() else {
        return Err("expected encoder states [25, frames, 1024]".into());
    };
    if frames == 0 || states.dtype() != Dtype::F32 {
        return Err("expected nonempty F32 encoder states".into());
    }
    let (hidden, mixes, heads): (i64, usize, &[(&str, i64)]) = match kind {
        "beat" => (
            384,
            1,
            &[("binary", 5), ("bar", 40), ("unit", 4), ("offset", 2)],
        ),
        "melody" => (384, 1, &[("line", 128)]),
        "harmony" => (768, 3, &[("root", 13), ("bass", 13), ("tones", 12)]),
        _ => return Err("unknown frame head".into()),
    };
    let initial = preprocess(namespace, weights, states, frames, hidden, mixes, threads)?;
    let frames_i = i64::try_from(frames)?;
    let core = if frames > 2250 { 1500 } else { frames };
    let width = hidden as usize;
    let workers = (threads.max(1) as usize / 2)
        .max(1)
        .min(frames.div_ceil(core));
    let threads_per_job = threads / workers as i32;
    let mut output = vec![0.; frames * width];
    let evaluate = |start: usize, dest: &mut [f32]| -> Result<()> {
        let end = start + dest.len() / width;
        let (lo, hi) = if frames > 2250 {
            (start.saturating_sub(375), (start + 1875).min(frames))
        } else {
            (0, frames)
        };
        let x = gru(
            namespace,
            weights,
            &initial[lo * width..hi * width],
            hi - lo,
            hidden,
            0,
            threads_per_job,
        )?;
        let x = gru(namespace, weights, &x, hi - lo, hidden, 1, threads_per_job)?;
        dest.copy_from_slice(&x[(start - lo) * width..(end - lo) * width]);
        Ok(())
    };
    let mut chunks = output.chunks_mut(core * width).enumerate();
    if workers == 1 {
        for (index, dest) in chunks {
            evaluate(index * core, dest)?;
        }
    } else {
        while let Some((index, dest)) = chunks.next() {
            std::thread::scope(|scope| -> Result<()> {
                let tasks: Vec<_> = chunks
                    .by_ref()
                    .take(workers - 1)
                    .map(|(index, dest)| {
                        let evaluate = &evaluate;
                        scope.spawn(move || {
                            evaluate(index * core, dest).map_err(|error| error.to_string())
                        })
                    })
                    .collect();
                evaluate(index * core, dest)?;
                for task in tasks {
                    task.join().map_err(|_| "GRU chunk worker panicked")??;
                }
                Ok(())
            })?;
        }
    }
    let mut runner = Runner::on_device(threads, "CPU")?;
    let mut g = Builder::with_namespace(&runner, weights, namespace);
    let ctx = g.ctx;
    let x = g.input(&[hidden, frames_i], f32_le_bytes(&output));
    let mut y = None;
    for &(name, size) in heads {
        let scores = g.linear(x, name, hidden, size)?;
        y = Some(y.map_or(scores, |prev| unsafe { ggml_concat(ctx, prev, scores, 0) }));
    }
    let y = y.unwrap();
    g.prepare(&runner, y)?;
    runner.compute()?;
    Ok(unsafe {
        read(
            y,
            frames
                * heads
                    .iter()
                    .map(|&(_, width)| width as usize)
                    .sum::<usize>(),
        )
    })
}

struct BorrowedCpuBuffer(ggml_backend_buffer_t);

impl Drop for BorrowedCpuBuffer {
    fn drop(&mut self) {
        unsafe { ggml_backend_buffer_free(self.0) };
    }
}

fn preprocess(
    namespace: &str,
    weights: &Weights<'_>,
    states: TensorView<'_>,
    frames: usize,
    hidden: i64,
    mixes: usize,
    threads: i32,
) -> Result<Vec<f32>> {
    let mut runner = Runner::on_device(threads, "CPU")?;
    let mut g = Builder::with_namespace(&runner, weights, namespace);
    let ctx = g.ctx;
    let frames_i = i64::try_from(frames)?;
    let shape = [WIDTH, frames_i, LAYERS];
    let data = states.data();
    let buffer;
    let source = if data.as_ptr().align_offset(64) == 0 {
        let node = g.input_slot(&shape, GGML_TYPE_F32);
        // The three CPU heads share this immutable storage. The buffer wraps
        // the slice for the duration of this synchronous graph evaluation.
        unsafe {
            let ptr = data.as_ptr().cast_mut().cast();
            buffer = BorrowedCpuBuffer(ggml_backend_cpu_buffer_from_ptr(ptr, data.len()));
            if ggml_backend_tensor_alloc(buffer.0, node, ptr) != GGML_STATUS_SUCCESS {
                return Err("could not wrap the encoder state buffer".into());
            }
        }
        node
    } else {
        g.input(&shape, data)
    };
    let mix_shape = if mixes == 1 {
        vec![LAYERS]
    } else {
        vec![mixes as i64, LAYERS]
    };
    let mix = g.tensor("mix", &mix_shape)?;
    let logits: Vec<_> = mix.as_f32();
    let stride = WIDTH as usize * 4;
    let mut y = None;
    unsafe {
        for group in logits.as_chunks::<{ LAYERS as usize }>().0.iter() {
            let peak = group.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let values: Vec<_> = group.iter().map(|&v| (v - peak).exp()).collect();
            let norm: f32 = values.iter().sum();
            let sum = values
                .into_iter()
                .enumerate()
                .map(|(i, v)| {
                    let row =
                        ggml_view_2d(ctx, source, WIDTH, frames_i, stride, i * stride * frames);
                    ggml_scale(ctx, row, v / norm)
                })
                .reduce(|a, b| ggml_add(ctx, a, b))
                .unwrap();
            let x = g.norm(sum, "norm", WIDTH)?;
            y = Some(y.map_or(x, |prev| ggml_concat(ctx, prev, x, 0)));
        }
        let mut x = ggml_gelu_erf(
            ctx,
            g.linear(y.unwrap(), "inp", WIDTH * mixes as i64, hidden)?,
        );
        for layer in 0..2 {
            let filtered = group_conv(&mut g, x, hidden, frames_i, layer)?;
            x = ggml_add(ctx, x, ggml_gelu_erf(ctx, filtered));
        }
        g.prepare(&runner, x)?;
        runner.compute()?;
        Ok(read(x, frames * hidden as usize))
    }
}

unsafe fn group_conv(
    g: &mut Builder<'_>,
    x: Node,
    width: i64,
    frames: i64,
    layer: usize,
) -> Result<Node> {
    let ctx = g.ctx;
    let w = g.tensor(&format!("convs.{layer}.weight"), &[width, 32, 9])?;
    let b = g.weight(&format!("convs.{layer}.bias"), &[width])?;
    let elem = w.dtype().bytes();
    unsafe {
        let mut groups = None;
        for group in 0..width / 32 {
            let offset = group as usize * 32 * 32 * 9 * elem;
            let kernel = g.input_type(
                &[9, 1, 32, 32],
                &w.data()[offset..offset + 32 * 32 * 9 * elem],
                w.ggml_dtype(),
            );
            let group = ggml_view_2d(
                ctx,
                x,
                32,
                frames,
                width as usize * 4,
                group as usize * 32 * 4,
            );
            let group = ggml_cont(ctx, ggml_transpose(ctx, group));
            let group = ggml_reshape_3d(ctx, group, frames, 1, 32);
            let result = ggml_conv_2d_direct(ctx, kernel, group, 1, 1, 4, 0, 1, 1);
            let result = ggml_cont(
                ctx,
                ggml_transpose(ctx, ggml_reshape_2d(ctx, result, frames, 32)),
            );
            groups = Some(groups.map_or(result, |prev| ggml_concat(ctx, prev, result, 0)));
        }
        Ok(ggml_add(ctx, groups.unwrap(), b))
    }
}

fn gru(
    namespace: &str,
    weights: &Weights<'_>,
    x: &[f32],
    frames: usize,
    width: i64,
    layer: usize,
    threads: i32,
) -> Result<Vec<f32>> {
    let head = GruHead { namespace, weights };
    let units = width / 2;
    let (forward, reverse) = if threads > 1 {
        std::thread::scope(|scope| {
            let forward = scope.spawn(|| {
                gru_direction(&head, x, frames, width, layer, threads / 2, false)
                    .map_err(|error| error.to_string())
            });
            let reverse = gru_direction(&head, x, frames, width, layer, (threads + 1) / 2, true);
            Ok::<_, Box<dyn Error>>((
                forward.join().map_err(|_| "GRU worker panicked")??,
                reverse?,
            ))
        })?
    } else {
        (
            gru_direction(&head, x, frames, width, layer, threads, false)?,
            gru_direction(&head, x, frames, width, layer, threads, true)?,
        )
    };
    let n = units as usize;
    let mut results = Vec::with_capacity(frames * width as usize);
    for (fwd, rev) in forward.chunks_exact(n).zip(reverse.chunks_exact(n)) {
        results.extend_from_slice(fwd);
        results.extend_from_slice(rev);
    }
    Ok(results)
}

/// Shared bundle/namespace for one GRU direction. Groups the graph
/// context so the per-direction call stays within the argument limit
/// while keeping the weight naming (`rnn.*_l{layer}{suffix}`) explicit.
struct GruHead<'a> {
    namespace: &'a str,
    weights: &'a Weights<'a>,
}

fn gru_direction(
    head: &GruHead<'_>,
    x: &[f32],
    frames: usize,
    width: i64,
    layer: usize,
    threads: i32,
    reverse: bool,
) -> Result<Vec<f32>> {
    let units = width / 2;
    let n = units as usize;
    let mut results = vec![0.; frames * n];
    let suffix = if reverse { "_reverse" } else { "" };
    let mut runner = Runner::on_device(threads, "CPU")?;
    let mut g = Builder::with_namespace(&runner, head.weights, head.namespace);
    let input = g.input(&[width, frames as i64], f32_le_bytes(x));
    let ih = g.weight(
        &format!("rnn.weight_ih_l{layer}{suffix}"),
        &[width, 3 * units],
    )?;
    let ib = g.weight(&format!("rnn.bias_ih_l{layer}{suffix}"), &[3 * units])?;
    let ctx = g.ctx;
    let xp = unsafe { ggml_add(ctx, ggml_mul_mat(ctx, ih, input), ib) };
    g.prepare(&runner, xp)?;
    runner.compute()?;
    let xp = unsafe { read(xp, frames * 3 * n) };
    drop(runner);
    let mut runner = Runner::on_device(1, "CPU")?;
    let mut g = Builder::with_namespace(&runner, head.weights, head.namespace);
    let ctx = g.ctx;
    let h = g.input(&[units], vec![0; 4 * n]);
    let frame = g.input(&[3 * units], vec![0; 12 * n]);
    let hh = g.weight(
        &format!("rnn.weight_hh_l{layer}{suffix}"),
        &[units, 3 * units],
    )?;
    let hb = g.weight(&format!("rnn.bias_hh_l{layer}{suffix}"), &[3 * units])?;
    let out = unsafe {
        let hp = ggml_add(ctx, ggml_mul_mat(ctx, hh, h), hb);
        let gate = |x, i: usize| ggml_view_1d(ctx, x, units, i * n * 4);
        let r = ggml_sigmoid(ctx, ggml_add(ctx, gate(frame, 0), gate(hp, 0)));
        let z = ggml_sigmoid(ctx, ggml_add(ctx, gate(frame, 1), gate(hp, 1)));
        let candidate = ggml_tanh(
            ctx,
            ggml_add(ctx, gate(frame, 2), ggml_mul(ctx, r, gate(hp, 2))),
        );
        ggml_add(
            ctx,
            candidate,
            ggml_mul(ctx, z, ggml_sub(ctx, h, candidate)),
        )
    };
    g.prepare(&runner, out)?;
    let mut state = vec![0.0_f32; n];
    for t in 0..frames {
        let t = if reverse { frames - t - 1 } else { t };
        unsafe {
            ggml_backend_tensor_set(h, state.as_ptr().cast(), 0, 4 * n);
            ggml_backend_tensor_set(frame, xp[t * 3 * n..].as_ptr().cast(), 0, 12 * n);
        }
        runner.compute()?;
        unsafe { ggml_backend_tensor_get(out, state.as_mut_ptr().cast(), 0, 4 * n) };
        let offset = t * n;
        results[offset..offset + n].copy_from_slice(&state);
    }
    Ok(results)
}
