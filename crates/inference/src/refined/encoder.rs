use crate::{
    ggml::*,
    graph::{Builder, Node, read},
    weights::Weights,
};
use half::bf16;
use rustfft::{FftPlanner, num_complex::Complex32};
use std::{borrow::Cow, error::Error, fs::File, path::Path};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
pub const RATE: usize = 24_000;
pub const WINDOW: usize = 300 * RATE;
pub const WIDTH: usize = 1024;
const FFT: usize = 2048;
const HOP: usize = 240;
const BINS: usize = FFT / 2 + 1;
const MEL: i64 = 128;
const D: i64 = WIDTH as i64;
const HEADS: i64 = 16;
const HEAD: i64 = D / HEADS;

pub fn load_wav(path: &Path) -> Result<Vec<f32>> {
    Ok(crate::audio::Audio::open(path)?.mono(RATE))
}

pub fn encode_file(
    model: &Path,
    wave: &[f32],
    layers: &[usize],
    threads: i32,
) -> Result<Vec<Vec<f32>>> {
    // The checkpoint is read-only for the lifetime of this invocation.
    let mapping = unsafe { memmap2::Mmap::map(&File::open(model)?)? };
    let weights = Weights::parse(&mapping)?;
    encode_with_weights(&weights, wave, layers, threads)
}

/// Shared encoder entry point for the library path: `weights` borrows a
/// read-only mmap owned by the caller (see `api::Engine`), so combined
/// Genres/Chords/Sections analyses can encode once and reuse all 25 states.
/// Channel layout is preserved by the caller: mono 24 kHz `wave` only.
/// Results are per-layer `[frames, 1024]` row-major F32 vectors.
pub fn encode_with_weights(
    weights: &Weights<'_>,
    wave: &[f32],
    layers: &[usize],
    threads: i32,
) -> Result<Vec<Vec<f32>>> {
    if layers.is_empty() || layers.iter().any(|&layer| layer > 24) || wave.len() < 4 * HOP {
        return Err("expected nonempty audio and encoder layer indices from 0 to 24".into());
    }
    let mut result = vec![Vec::new(); layers.len()];
    for piece in wave.chunks(WINDOW) {
        let keep = piece.len() / (4 * HOP);
        if keep == 0 {
            continue;
        }
        let mut padded = Vec::new();
        let piece = if piece.len() <= FFT / 2 {
            padded.extend_from_slice(piece);
            padded.resize(RATE, 0.0);
            &padded
        } else {
            piece
        };
        let mut states = encode_window(weights, piece, layers, threads)?;
        if wave.len() <= WINDOW {
            for state in &mut states {
                state.truncate(keep * WIDTH);
            }
            return Ok(states);
        }
        for (out, state) in result.iter_mut().zip(states) {
            out.extend_from_slice(&state[..keep * WIDTH]);
        }
    }
    Ok(result)
}

fn encode_window(
    weights: &Weights<'_>,
    wave: &[f32],
    layers: &[usize],
    threads: i32,
) -> Result<Vec<Vec<f32>>> {
    let _progress = crate::progress::begin(crate::progress::Stage::Window);
    let started = std::time::Instant::now();
    let mut runner = Runner::new(threads)?;
    let mut g = Builder::new(&runner, weights);
    let (outputs, frames) = build_window(&mut g, wave, layers, threads)?;
    let build = started.elapsed();
    g.prepare_outputs(&runner, &outputs)?;
    let upload = started.elapsed() - build;
    runner.compute()?;
    let compute = started.elapsed() - build - upload;
    let result = outputs
        .iter()
        .map(|&node| unsafe { read(node, frames as usize * WIDTH) })
        .collect();
    let elapsed = started.elapsed();
    crate::timings::sample("window", frames as usize, 1, elapsed);
    if crate::timings::graph_enabled() {
        eprintln!(
            "encoder graph {:.3}s, load {:.3}s, gpu {:.3}s, read {:.3}s",
            build.as_secs_f64(),
            upload.as_secs_f64(),
            compute.as_secs_f64(),
            (elapsed - build - upload - compute).as_secs_f64()
        );
    }
    Ok(result)
}

pub fn build_window(
    g: &mut Builder<'_>,
    wave: &[f32],
    layers: &[usize],
    threads: i32,
) -> Result<(Vec<Node>, i64)> {
    if layers.is_empty() || layers.iter().any(|&layer| layer > 24) {
        return Err("invalid encoder layers".into());
    }
    let mut frames = (wave.len() / HOP) as i64;
    let mut x = frontend(g, wave, frames, threads)?;
    let mut channels = MEL;
    for (stage, (width, depth)) in [(128, 3), (512, 4), (1024, 5)].into_iter().enumerate() {
        if stage != 0 {
            g.prefix = format!("encoder.stages.{stage}.");
            x = downsample(g, x, channels, width, frames)?;
            frames /= 2;
        }
        for block in 0..depth {
            g.prefix = format!("encoder.stages.{stage}.layers.{block}.");
            x = convnext(g, x, width, frames)?;
        }
        channels = width;
    }
    let mut states = vec![x];
    let last = *layers.iter().max().unwrap();
    if last != 0 {
        let (cos, sin) = rotary(g, frames);
        for layer in 0..last {
            g.prefix = format!("encoder.layers.{layer}.");
            x = conformer(g, x, cos, sin, frames)?;
            states.push(x);
        }
    }
    let outputs = layers.iter().map(|&layer| states[layer]).collect();
    Ok((outputs, frames))
}

fn frontend(g: &mut Builder<'_>, wave: &[f32], frames: i64, threads: i32) -> Result<Node> {
    g.prefix = "encoder.frontend.".into();
    let f32_values = |name, shape: &[i64]| -> Result<Vec<f32>> {
        Ok(g.tensor(name, shape)?.as_f32())
    };
    let window = f32_values("window", &[FFT as i64])?;
    let weights = f32_values("mel_fb", &[BINS as i64, MEL])?;
    let mean = f32_values("mel_mean", &[MEL])?;
    let std = f32_values("mel_std", &[MEL])?;
    let mut filters = vec![Vec::new(); MEL as usize];
    for (bin, row) in weights.as_chunks::<{ MEL as usize }>().0.iter().enumerate() {
        for (mel, &weight) in row.iter().enumerate() {
            if weight != 0.0 {
                filters[mel].push((bin, weight));
            }
        }
    }
    let transform = FftPlanner::new().plan_fft_forward(FFT);
    let fill = |start: usize, output: &mut [u8]| {
        let mut fft = vec![Complex32::default(); FFT];
        let mut scratch = vec![Complex32::default(); transform.get_inplace_scratch_len()];
        let mut spectrum = vec![0.0; BINS];
        for (frame, row) in (start..).zip(output.as_chunks_mut::<{ MEL as usize * 4 }>().0.iter_mut()) {
            let center = (frame * HOP) as isize;
            for (i, (bin, &w)) in fft.iter_mut().zip(&window).enumerate() {
                let sample = center + i as isize - (FFT / 2) as isize;
                let sample = if sample >= wave.len() as isize {
                    2 * (wave.len() as isize - 1) - sample
                } else {
                    sample.abs()
                };
                *bin = Complex32::new(wave[sample as usize] * w, 0.0);
            }
            transform.process_with_scratch(&mut fft, &mut scratch);
            for (power, z) in spectrum.iter_mut().zip(&fft) {
                *power = z.norm_sqr();
            }
            for (mel, filter) in filters.iter().enumerate() {
                let energy: f32 = filter
                    .iter()
                    .map(|&(bin, weight)| spectrum[bin] * weight)
                    .sum();
                let value = (10.0 * energy.max(1e-10).log10() - mean[mel]) / std[mel].max(1e-5);
                row[mel * 4..mel * 4 + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
    };
    let frames_per_job = (frames as usize)
        .div_ceil(threads.clamp(1, 4) as usize)
        .max(256);
    let mut mel_values = vec![0; frames as usize * MEL as usize * 4];
    let mut jobs = mel_values.chunks_mut(frames_per_job * MEL as usize * 4);
    if let Some(first) = jobs.next() {
        std::thread::scope(|scope| {
            for (index, chunk) in jobs.enumerate() {
                let fill = &fill;
                scope.spawn(move || fill((index + 1) * frames_per_job, chunk));
            }
            fill(0, first);
        });
    }
    Ok(g.input(&[MEL, frames], mel_values))
}

// Deliberately dynamic: frontend log-mel values are request audio, and the
// window/mel filter tables stay on the host for the CPU STFT. Rotary
// cos/sin below are request-length trig tables. None are GGUF weights, so
// they stay per-graph inputs and are never constant-cached.

fn downsample(g: &mut Builder<'_>, x: Node, input: i64, output: i64, frames: i64) -> Result<Node> {
    let x = g.norm_eps(x, "down_norm", input, 1e-6)?;
    let source = g.tensor("down_conv.weight", &[output, input, 2])?;
    // Static down-projection shard: the [output, channel, tap] GGUF bytes are
    // reordered once on cache miss; the GPU upload is then reused by the
    // lower lane instead of re-reading per graph.
    let name = format!("{}{}down_conv.weight", g.namespace, g.prefix);
    let dims = [input * 2, output];
    let elem = source.dtype().bytes();
    let raw = source.data();
    let w = g.constant_weight(&source, &name, &dims, move || {
        Cow::Owned(reorder_downsample_bytes(raw, input, output, elem))
    })?;
    let b = g.weight("down_conv.bias", &[output])?;
    let ctx = g.ctx;
    unsafe {
        let stride = input as usize * 8;
        let first = ggml_view_2d(ctx, x, input, frames / 2, stride, 0);
        let second = ggml_view_2d(ctx, x, input, frames / 2, stride, stride / 2);
        Ok(ggml_add(
            ctx,
            ggml_mul_mat(ctx, w, ggml_concat(ctx, first, second, 0)),
            b,
        ))
    }
}

/// Pure reorder for the static down-projection shard: [output, channel,
/// tap] GGUF bytes into `[input * 2, output]` matmul layout. Called only
/// inside the `constant_weight` cache-miss closure; unit-tested below.
fn reorder_downsample_bytes(raw: &[u8], input: i64, output: i64, elem: usize) -> Vec<u8> {
    let mut matrix = Vec::with_capacity(raw.len());
    for out in 0..output {
        for tap in 0..2 {
            for channel in 0..input {
                let offset = ((out * input + channel) * 2 + tap) as usize * elem;
                matrix.extend_from_slice(&raw[offset..offset + elem]);
            }
        }
    }
    matrix
}

fn depthwise(
    g: &mut Builder<'_>,
    x: Node,
    name: &str,
    width: i64,
    frames: i64,
    kernel: i64,
) -> Result<Node> {
    let raw = g.tensor(&format!("{name}.weight"), &[width, 1, kernel])?;
    // Static depthwise kernel: same bytes/layout as GGUF, reinterpreted as
    // [kernel, 1, 1, width] for the direct convolution. No transpose, so the
    // cached closure borrows the source bytes.
    let fullname = format!("{}{}{name}.weight", g.namespace, g.prefix);
    let dims = [kernel, 1, 1, width];
    let bytes = raw.data();
    let w = g.constant_weight(&raw, &fullname, &dims, move || Cow::Borrowed(bytes))?;
    let ctx = g.ctx;
    unsafe {
        let x = ggml_cont(ctx, ggml_transpose(ctx, x));
        let x = ggml_reshape_3d(ctx, x, frames, 1, width);
        let y = ggml_conv_2d_dw_direct(ctx, w, x, 1, 1, (kernel / 2) as i32, 0, 1, 1);
        let y = ggml_reshape_2d(ctx, y, frames, width);
        Ok(ggml_cont(ctx, ggml_transpose(ctx, y)))
    }
}

fn convnext(g: &mut Builder<'_>, x: Node, width: i64, frames: i64) -> Result<Node> {
    let ctx = g.ctx;
    let dw = depthwise(g, x, "depthwise", width, frames, 7)?;
    let bias = g.weight("depthwise.bias", &[width])?;
    let gamma = g.weight("grn_gamma", &[4 * width])?;
    let beta = g.weight("grn_beta", &[4 * width])?;
    unsafe {
        let y = g.norm_eps(ggml_add(ctx, dw, bias), "norm", width, 1e-6)?;
        let y = ggml_gelu_erf(ctx, g.linear(y, "fc1", width, 4 * width)?);
        let time = ggml_cont(ctx, ggml_transpose(ctx, y));
        let magnitude = ggml_sum_rows(ctx, ggml_mul(ctx, time, ggml_l2_norm(ctx, time, 1e-20)));
        let magnitude = ggml_reshape_2d(ctx, magnitude, 4 * width, 1);
        let mean = ggml_scale_bias(
            ctx,
            ggml_sum_rows(ctx, magnitude),
            (4.0 * width as f32).recip(),
            1e-6,
        );
        let normalized = ggml_div(ctx, magnitude, mean);
        let term = ggml_mul(ctx, ggml_mul(ctx, y, normalized), gamma);
        let y = ggml_add(ctx, ggml_add(ctx, term, beta), y);
        Ok(ggml_add(ctx, x, g.linear(y, "fc2", 4 * width, width)?))
    }
}

fn rotary(g: &mut Builder<'_>, frames: i64) -> (Node, Node) {
    let round = |x| bf16::from_f32(x).to_f32();
    let frequency: Vec<_> = (0..HEAD / 2)
        .map(|i| round(10000_f32.powf(2.0 * i as f32 / HEAD as f32).recip()))
        .collect();
    let mut cos = Vec::with_capacity(frames as usize * HEAD as usize * 4);
    let mut sin = Vec::with_capacity(cos.capacity());
    for frame in 0..frames {
        for (channel, &freq) in frequency.iter().cycle().take(HEAD as usize).enumerate() {
            // SheetSage2 was trained with the angles and trig outputs rounded to BF16.
            let angle = round(round(frame as f32) * freq);
            cos.extend(round(angle.cos()).to_le_bytes());
            let sign = if channel < (HEAD / 2) as usize {
                -1.0
            } else {
                1.0
            };
            sin.extend((sign * round(angle.sin())).to_le_bytes());
        }
    }
    (
        g.input(&[HEAD, 1, frames], cos),
        g.input(&[HEAD, 1, frames], sin),
    )
}

fn attention(g: &mut Builder<'_>, x: Node, cos: Node, sin: Node, frames: i64) -> Result<Node> {
    let ctx = g.ctx;
    unsafe {
        let project = |x| ggml_reshape_3d(ctx, x, HEAD, HEADS, frames);
        let permute = |x| ggml_permute(ctx, x, 0, 2, 1, 3);
        let rotate = |x| {
            let half = |offset| {
                ggml_view_3d(
                    ctx,
                    x,
                    HEAD / 2,
                    HEADS,
                    frames,
                    HEAD as usize * 4,
                    D as usize * 4,
                    offset,
                )
            };
            let shifted = ggml_concat(ctx, half(HEAD as usize * 2), half(0), 0);
            ggml_add(ctx, ggml_mul(ctx, x, cos), ggml_mul(ctx, shifted, sin))
        };
        let q = permute(rotate(project(g.linear(x, "attn.q", D, D)?)));
        let k = permute(rotate(project(g.linear(x, "attn.k", D, D)?)));
        let v = permute(project(g.linear(x, "attn.v", D, D)?));
        let y = g.attention(
            q,
            k,
            v,
            crate::graph::AttentionShape {
                width: HEAD,
                heads: HEADS,
                queries: frames,
                scale: (HEAD as f32).sqrt().recip(),
            },
        );
        g.linear(ggml_reshape_2d(ctx, y, D, frames), "attn.out", D, D)
    }
}

fn feed_forward(g: &mut Builder<'_>, x: Node, name: &str) -> Result<Node> {
    let norm = g.norm(x, &format!("{name}_norm"), D)?;
    let hidden = g.linear(norm, &format!("{name}.fc1"), D, 4 * D)?;
    let y = g.linear(
        unsafe { ggml_gelu_erf(g.ctx, hidden) },
        &format!("{name}.fc2"),
        4 * D,
        D,
    )?;
    Ok(unsafe { ggml_add(g.ctx, x, ggml_scale(g.ctx, y, 0.5)) })
}

fn conformer(g: &mut Builder<'_>, x: Node, cos: Node, sin: Node, frames: i64) -> Result<Node> {
    let ctx = g.ctx;
    let x = feed_forward(g, x, "ffn1")?;
    let norm = g.norm(x, "attn_norm", D)?;
    let y = attention(g, norm, cos, sin, frames)?;
    let in_weights = g.tensor("conv.pointwise_in.weight", &[2 * D, D, 1])?;
    let out_weights = g.tensor("conv.pointwise_out.weight", &[D, D, 1])?;
    // Static conformer pointwise projections: same GGUF bytes/layout,
    // reinterpreted as matmul dims. No transpose, so the cached closures
    // borrow the source bytes.
    let in_name = format!("{}{}conv.pointwise_in.weight", g.namespace, g.prefix);
    let out_name = format!("{}{}conv.pointwise_out.weight", g.namespace, g.prefix);
    let in_dims = [D, 2 * D];
    let out_dims = [D, D];
    let in_bytes = in_weights.data();
    let out_bytes = out_weights.data();
    let w_in = g.constant_weight(&in_weights, &in_name, &in_dims, move || {
        Cow::Borrowed(in_bytes)
    })?;
    let w_out = g.constant_weight(&out_weights, &out_name, &out_dims, move || {
        Cow::Borrowed(out_bytes)
    })?;
    unsafe {
        let x = ggml_add(ctx, x, y);
        let norm = g.norm(x, "conv.norm", D)?;
        let y = ggml_mul_mat(ctx, w_in, norm);
        let first = ggml_view_2d(ctx, y, D, frames, 8 * D as usize, 0);
        let gate = ggml_view_2d(ctx, y, D, frames, 8 * D as usize, 4 * D as usize);
        let gated = ggml_mul(ctx, first, ggml_sigmoid(ctx, ggml_cont(ctx, gate)));
        let y = depthwise(g, gated, "conv.depthwise", D, frames, 31)?;
        let y = g.norm(y, "conv.depthwise_norm", D)?;
        let y = ggml_mul_mat(ctx, w_out, ggml_gelu_erf(ctx, y));
        let x = feed_forward(g, ggml_add(ctx, x, y), "ffn2")?;
        g.norm(x, "final_norm", D)
    }
}

#[cfg(test)]
mod tests {
    use super::reorder_downsample_bytes;

    #[test]
    fn downsample_reorder_matches_concatenated_frames() {
        // [output=1, channel=2, tap=2] GGUF bytes into [input*2, output]
        // layout: tap-major outer, channel inner per tap.
        let raw = vec![10u8, 11, 20, 21];
        assert_eq!(reorder_downsample_bytes(&raw, 2, 1, 1), vec![10, 20, 11, 21]);
    }

    #[test]
    fn downsample_reorder_preserves_multibyte_elements() {
        // F16-sized elements stay atomic through the reorder.
        let raw = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(
            reorder_downsample_bytes(&raw, 2, 1, 2),
            vec![1, 2, 5, 6, 3, 4, 7, 8]
        );
    }
}
