use crate::{
    ggml::*,
    graph::{Builder, Node, read, write_input},
    weights::Weights,
};
use rustfft::{FftPlanner, num_complex::Complex32};
use crate::weights::{Dtype, TensorView};
use std::{borrow::Cow, error::Error, f64::consts::PI};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const RATE: usize = 25600;
const HOP: usize = 512;
const BINS: usize = 312;
const HARMONICS: usize = 5;
const CHANNELS: usize = 15;
const PER_OCTAVE: usize = 36;

pub fn features(wave: TensorView<'_>) -> Result<(usize, usize, Vec<f32>)> {
    let &[batch, 2, samples] = wave.shape() else {
        return Err("expected stereo [batch, 2, samples]".into());
    };
    if wave.dtype() != Dtype::F32 || batch == 0 || samples < RATE {
        return Err("expected nonempty FP32 stereo crops of at least one second".into());
    }
    static CQT: std::sync::OnceLock<Cqt> = std::sync::OnceLock::new();
    let cqt = CQT.get_or_init(Cqt::new);
    let frames = samples.div_ceil(HOP);
    let mut all = Vec::with_capacity(batch * CHANNELS * frames * BINS);
    let transform = |channel: &[u8]| {
        let wave = channel
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        cqt.transform(wave, frames)
    };
    for clip in wave.data().chunks_exact(2 * samples * 4) {
        let (left, right) = clip.split_at(samples * 4);
        let mono = left == right;
        let left = transform(left);
        let right = (!mono).then(|| transform(right));
        all.extend(make_features(
            [left.as_slice(), right.as_deref().unwrap_or(&left)],
            frames,
        ));
    }
    Ok((batch, frames, all))
}

struct Cqt {
    octaves: Vec<Octave>,
    bins: usize,
    fir: [f32; 65],
}

struct Octave {
    offset: usize,
    window: Vec<f32>,
    filters: Vec<Vec<Complex32>>,
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
}

fn hann(i: usize, len: usize) -> f32 {
    (0.5 - 0.5 * (2.0 * PI * i as f64 / len as f64).cos()) as f32
}

fn i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    for k in 1..=20 {
        term *= (x / (2.0 * k as f64)).powi(2);
        sum += term;
    }
    sum
}

impl Cqt {
    fn new() -> Self {
        let bins = (PER_OCTAVE as f64 * (RATE as f64 / 55.0).log2() + 1.0).floor() as usize;
        let q = 0.475 / (2_f64.powf(1.0 / PER_OCTAVE as f64) - 1.0);
        let frequency = |index| 27.5 * 2_f64.powf(index as f64 / PER_OCTAVE as f64);
        let mut planner = FftPlanner::new();
        let mut octaves = Vec::new();
        for i in 0..bins.div_ceil(PER_OCTAVE) {
            let high = bins - i * PER_OCTAVE;
            let low = high.saturating_sub(PER_OCTAVE);
            let rate = (RATE >> i) as f64;
            let size = 1 << (q * rate / frequency(low)).log2().ceil() as usize;
            let fft = planner.plan_fft_forward(size);
            let window = (0..size).map(|j| hann(j, size)).collect();
            let filters = (low..high)
                .map(|j| {
                    let f = frequency(j);
                    let length = (q * rate / f).min(size as f64).ceil() as usize;
                    let left = (size - length) / 2;
                    let mut atom = vec![Complex32::default(); size];
                    let mut sum = 0.0;
                    for n in 0..length {
                        let angle = (2.0 * PI * f) as f32 * n as f32 / rate as f32;
                        let w = hann(n, length);
                        atom[left + n] = Complex32::from_polar(w, angle);
                        sum += w;
                    }
                    for z in &mut atom[left..left + length] {
                        *z /= sum;
                    }
                    fft.process(&mut atom);
                    atom.truncate(size / 2 + 1);
                    atom
                })
                .collect();
            octaves.push(Octave {
                offset: low,
                window,
                filters,
                fft,
            });
        }
        let raw: [f64; 65] = std::array::from_fn(|i| {
            let x = (i as f64 - 32.0) / 2.0;
            let sinc = if x == 0.0 {
                1.0
            } else {
                (PI * x).sin() / (PI * x)
            };
            let ratio = (i as f64 - 32.0) / 32.0;
            0.5 * sinc * i0(5.0 * (1.0 - ratio * ratio).sqrt()) / i0(5.0)
        });
        let total: f64 = raw.iter().sum();
        let fir = raw.map(|x| (x / total) as f32);
        Self { octaves, bins, fir }
    }

    fn transform(&self, mut wave: Vec<f32>, frames: usize) -> Vec<Complex32> {
        let mut out = vec![Complex32::default(); frames * self.bins];
        for (oct, filter) in self.octaves.iter().enumerate() {
            let size = filter.window.len();
            let hop = HOP >> oct;
            let mut fft = vec![Complex32::default(); size];
            let mut scratch = vec![Complex32::default(); filter.fft.get_inplace_scratch_len()];
            for (frame, row) in out
                .chunks_exact_mut(self.bins)
                .take((wave.len() / hop + 1).min(frames))
                .enumerate()
            {
                for (i, (bin, &window)) in fft.iter_mut().zip(&filter.window).enumerate() {
                    let index = (frame * hop + i) as isize - (size / 2) as isize;
                    let period = 2 * (wave.len() - 1);
                    let mirrored = index.unsigned_abs() % period;
                    let index = mirrored.min(period - mirrored);
                    *bin = Complex32::new(wave[index] * window, 0.0);
                }
                filter.fft.process_with_scratch(&mut fft, &mut scratch);
                for (dest, kernel) in row[filter.offset..].iter_mut().zip(&filter.filters) {
                    *dest = kernel
                        .iter()
                        .zip(&fft)
                        .fold(Complex32::default(), |sum, (a, b)| sum + a * b);
                }
            }
            if oct + 1 < self.octaves.len() {
                wave = (0..wave.len())
                    .step_by(2)
                    .map(|i| {
                        self.fir
                            .iter()
                            .enumerate()
                            .filter_map(|(j, &k)| {
                                wave.get((i + j).wrapping_sub(32)).map(|&sample| sample * k)
                            })
                            .sum()
                    })
                    .collect();
            }
        }
        out
    }
}

fn normalize(slice: &mut [f32]) {
    let mean = (slice.iter().map(|&v| f64::from(v)).sum::<f64>() / slice.len() as f64) as f32;
    let sigma = (slice
        .iter()
        .map(|&v| f64::from(v - mean).powi(2))
        .sum::<f64>()
        / (slice.len() - 1) as f64)
        .sqrt()
        .max(1e-8) as f32;
    for v in slice {
        *v = (*v - mean) / sigma;
    }
}

fn make_features(stereo: [&[Complex32]; 2], frames: usize) -> Vec<f32> {
    let actual = stereo[0].len() / frames;
    let plane = frames * BINS;
    let mut out = vec![0.; CHANNELS * plane];
    let large = (BINS as f64 + PER_OCTAVE as f64 * 5_f64.log2()).ceil() as usize;
    for (channel, signal) in stereo.iter().enumerate() {
        if channel == 1 && std::ptr::eq(stereo[0], stereo[1]) {
            out.copy_within(..HARMONICS * plane, HARMONICS * plane);
            out.copy_within(10 * plane..11 * plane, 11 * plane);
            continue;
        }
        for (harm, spec) in out[channel * HARMONICS * plane..(channel + 1) * HARMONICS * plane]
            .chunks_exact_mut(plane)
            .enumerate()
        {
            let shift = (PER_OCTAVE as f64 * ((harm + 1) as f64).log2()) as f32;
            for (frame, bins) in spec.as_chunks_mut::<BINS>().0.iter_mut().zip(signal.chunks_exact(actual)) {
                for (i, sample) in frame.iter_mut().enumerate() {
                    let pos = (i as f32 + shift).min((large - 1) as f32);
                    let low = pos as usize;
                    let value = |b| bins.get(b).map_or(0., |v: &Complex32| v.norm());
                    let a = value(low);
                    *sample = a + (pos - low as f32) * (value(low + 1) - a);
                }
            }
        }
        let phase = &mut out[(10 + channel) * plane..(11 + channel) * plane];
        for (t, row) in phase.as_chunks_mut::<BINS>().0.iter_mut().enumerate().skip(1) {
            for (i, val) in row.iter_mut().enumerate() {
                let z = signal[t * actual + i];
                *val = (z * signal[(t - 1) * actual + i].conj()).arg().abs() * z.norm();
            }
        }
    }
    normalize(&mut out[..10 * plane]);
    normalize(&mut out[10 * plane..12 * plane]);
    let mut cross_mean = 0.0_f64;
    let mut amp_mean = 0.0_f64;
    for t in 0..frames {
        for i in 0..BINS {
            let l = stereo[0][t * actual + i];
            let r = stereo[1][t * actual + i];
            cross_mean += f64::from((l * r.conj()).norm());
            amp_mean += f64::from(l.norm() + r.norm());
        }
    }
    let cross_mean = (cross_mean / plane as f64).max(1e-12) as f32;
    let floor = ((amp_mean / plane as f64).max(1e-12) * 0.01) as f32;
    for t in 0..frames {
        for i in 0..BINS {
            let n = t * BINS + i;
            let l = stereo[0][t * actual + i];
            let r = stereo[1][t * actual + i];
            let cross = l * r.conj();
            let energy = cross.norm();
            let weight = (energy / cross_mean).ln_1p().min(4.0) / 4.0;
            let unit = cross / energy.max(1e-12);
            out[12 * plane + n] = unit.im * weight;
            out[13 * plane + n] = unit.re * weight;
            out[14 * plane + n] = if weight > 0.0 {
                ((l.norm() + floor) / (r.norm() + floor))
                    .ln()
                    .clamp(-3., 3.)
                    / 3.
            } else {
                0.
            };
        }
    }
    out
}

pub fn stem(
    weights: &Weights<'_>,
    batch: usize,
    frames: usize,
    spec: &[u8],
    threads: i32,
) -> Result<Vec<f32>> {
    StemGraph::new(weights, batch, frames, threads)?.compute(spec)
}

pub struct StemGraph {
    runner: Runner,
    input: Node,
    output: Node,
    shape: (usize, usize),
}

impl StemGraph {
    pub fn new(weights: &Weights<'_>, batch: usize, frames: usize, threads: i32) -> Result<Self> {
        let runner = Runner::new(threads)?;
        let mut g = Builder::new(&runner, weights);
        let input = g.input_slot(&stem_input_dims(batch, frames), GGML_TYPE_F32);
        let output = stem_layers(&mut g, input)?;
        g.prepare(&runner, output)?;
        Ok(Self {
            runner,
            input,
            output,
            shape: (batch, frames),
        })
    }

    pub fn shape(&self) -> (usize, usize) {
        self.shape
    }

    pub fn compute(&mut self, spec: &[u8]) -> Result<Vec<f32>> {
        let (batch, frames) = self.shape;
        unsafe { write_input(self.input, spec)? };
        self.runner.compute()?;
        Ok(unsafe { read(self.output, batch * 256 * frames.div_ceil(8) * 78) })
    }
}

pub fn stem_input_dims(batch: usize, frames: usize) -> [i64; 4] {
    [BINS as i64, frames as i64, CHANNELS as i64, batch as i64]
}

pub(crate) fn stem_layers(g: &mut Builder<'_>, mut x: Node) -> Result<Node> {
    let ctx = g.ctx;
    g.prefix = "notes.stem.".into();
    let embedding = g.weight("freq_embed", &[BINS as i64, 1, 64, 1])?;
    unsafe {
        x = conv(g, x, "conv1", 15, 64, 7, (1, 1))?;
        x = ggml_gelu_erf(ctx, ggml_add(ctx, x, embedding));
        x = ggml_gelu_erf(ctx, conv(g, x, "conv2", 64, 64, 5, (1, 1))?);
        for (block, ci, co, stride) in [
            (1, 64, 128, (1, 2)),
            (2, 128, 256, (2, 2)),
            (3, 256, 256, (2, 2)),
            (4, 256, 256, (1, 1)),
        ] {
            x = conv(g, x, &format!("block{block}.0"), ci, co, 3, stride)?;
            x = group_norm(g, x, &format!("block{block}.1"), co, 4)?;
            if block != 4 {
                x = ggml_gelu_erf(ctx, x);
            }
        }
        for i in 0..4 {
            g.prefix = format!("notes.stem_extra.{i}.net.");
            let y = ggml_gelu_erf(ctx, group_norm(g, x, "0", 256, 8)?);
            let y = conv(g, y, "2", 256, 256, 3, (1, 1))?;
            let y = ggml_gelu_erf(ctx, group_norm(g, y, "3", 256, 8)?);
            x = ggml_add(ctx, x, conv(g, y, "5", 256, 256, 3, (1, 1))?);
        }
        Ok(x)
    }
}

fn conv(
    g: &mut Builder<'_>,
    x: Node,
    key: &str,
    ci: i64,
    co: i64,
    k: i64,
    stride: (i32, i32),
) -> Result<Node> {
    let w = g.weight(&format!("{key}.weight"), &[k, k, ci, co])?;
    let b = g.weight(&format!("{key}.bias"), &[co])?;
    let b = unsafe { ggml_reshape_3d(g.ctx, b, 1, 1, co) };
    unsafe {
        let padding = (k / 2) as i32;
        let x = if use_im2col() {
            ggml_conv_2d(g.ctx, w, x, stride.0, stride.1, padding, padding, 1, 1)
        } else {
            let direct =
                ggml_conv_2d_direct(g.ctx, w, x, stride.0, stride.1, padding, padding, 1, 1);
            if ggml_backend_supports_op(g.backend().as_ptr(), direct) {
                direct
            } else {
                ggml_conv_2d(g.ctx, w, x, stride.0, stride.1, padding, padding, 1, 1)
            }
        };
        Ok(ggml_add(g.ctx, x, b))
    }
}

pub fn use_im2col() -> bool {
    // im2col+GEMM (cuBLAS/Vulkan matmul) is generally faster than the
    // generic direct convolution shader across backends. Direct remains
    // available via TSUMUGI_CONVOLUTION=direct for fallback/comparison.
    !matches!(
        std::env::var("TSUMUGI_CONVOLUTION").as_deref(),
        Ok("direct")
    )
}

fn group_norm(g: &mut Builder<'_>, x: Node, key: &str, channels: i64, groups: i32) -> Result<Node> {
    let w = g.weight(&format!("{key}.weight"), &[channels])?;
    let b = g.weight(&format!("{key}.bias"), &[channels])?;
    let (w, b) = unsafe {
        (
            ggml_reshape_3d(g.ctx, w, 1, 1, channels),
            ggml_reshape_3d(g.ctx, b, 1, 1, channels),
        )
    };
    unsafe {
        let [width, height, _, batch] = (*x).ne;
        // The bundled Metal group_norm kernel dispatches only n_groups
        // threadgroups and addresses ne[0..3], ignoring the fourth axis.
        // These contiguous stem activations have whole groups per crop.
        // Fold crops into channels without mixing their statistics, then
        // restore the batch axis before the per-channel affine transform.
        let normalized = if batch > 1
            && std::env::var("TSUMUGI_GGML_DEVICE").is_ok_and(|name| name.starts_with("MTL"))
        {
            let total = groups.checked_mul(i32::try_from(batch)?).ok_or("too many groups")?;
            let flat = ggml_reshape_3d(g.ctx, x, width, height, channels * batch);
            let norm = ggml_group_norm(g.ctx, flat, total, 1e-5);
            ggml_reshape_4d(g.ctx, norm, width, height, channels, batch)
        } else {
            ggml_group_norm(g.ctx, x, groups, 1e-5)
        };
        Ok(ggml_add(g.ctx, ggml_mul(g.ctx, normalized, w), b))
    }
}

pub(crate) fn tokens_node<'a>(
    g: &mut Builder<'a>,
    batch: usize,
    steps: usize,
    bands: Node,
    beat: Node,
    key: Node,
) -> Result<Node> {
    g.prefix.clear();
    let ctx = g.ctx;
    let (batch_i, steps_i) = (i64::try_from(batch)?, i64::try_from(steps)?);
    let band_types = g.weight("notes.types", &[256, 2])?;
    let extra_types = g.weight("types", &[256, 3])?;
    let chord = g.weight("chord_token", &[256, 4])?;
    let pitch_data: Vec<_> = (21..109)
        .flat_map(|pitch| {
            let n = pitch as f32;
            let angle = (2.0 * PI) as f32 * n / 12.;
            [n / 128., angle.sin(), angle.cos(), 1.0]
        })
        .flat_map(f32::to_le_bytes)
        .collect();
    // Deliberately dynamic: tiny static pitch convenience table (88x4 F32
    // computed on the host), not a model weight. Kept as a per-graph input
    // so the lower lane only caches real GGUF weights; the 1.4 KiB upload
    // is negligible and request-independent shape keeps CPU fallback trivial.
    let pitch = g.input(&[4, 88], pitch_data);
    let pitch = g.linear(pitch, "notes.pitch_query.mlp.0", 4, 256)?;
    let pitch = g.linear(
        unsafe { ggml_gelu_erf(ctx, pitch) },
        "notes.pitch_query.mlp.2",
        256,
        256,
    )?;
    let key = time_tokens(g, key, batch, steps, 25, "key_in")?;
    let beat = time_tokens(g, beat, batch, steps, 11, "beat_in")?;
    unsafe {
        let type_row = |x, n: usize| ggml_view_2d(ctx, x, 256, 1, 1024, n * 1024);
        let bands = ggml_cont(ctx, ggml_permute(ctx, bands, 1, 2, 0, 3));
        let bands = ggml_add(ctx, bands, type_row(band_types, 0));
        let pitch = ggml_add(ctx, pitch, type_row(band_types, 1));
        let pitch = ggml_repeat_4d(ctx, pitch, 256, 88, steps_i, batch_i);
        let key = ggml_add(ctx, key, type_row(extra_types, 0));
        let beat = ggml_add(ctx, beat, type_row(extra_types, 1));
        let chord = ggml_add(ctx, chord, type_row(extra_types, 2));
        let chord = ggml_repeat_4d(ctx, chord, 256, 4, steps_i, batch_i);
        let main = ggml_concat(ctx, bands, pitch, 1);
        let hints = ggml_concat(ctx, key, beat, 1);
        let output = ggml_concat(ctx, ggml_concat(ctx, main, hints, 1), chord, 1);
        Ok(output)
    }
}

pub fn conditioning_bytes(
    data: TensorView<'_>,
    batch: usize,
    steps: usize,
    features: usize,
) -> Result<Vec<u8>> {
    let &[n, frames, width] = data.shape() else {
        return Err("invalid conditioning shape".into());
    };
    if n != batch || frames == 0 || width != features || data.dtype() != Dtype::F32 {
        return Err("invalid conditioning shape or dtype".into());
    }
    let mut input = vec![0; batch * steps * 4 * features * 4];
    for (dest, source) in input
        .chunks_exact_mut(steps * 4 * features * 4)
        .zip(data.data().chunks(frames * features * 4))
    {
        let size = dest.len().min(source.len());
        dest[..size].copy_from_slice(&source[..size]);
    }
    Ok(input)
}

fn time_tokens(
    g: &mut Builder<'_>,
    x: Node,
    batch: usize,
    steps: usize,
    features: usize,
    name: &str,
) -> Result<Node> {
    let raw = g.tensor(&format!("{name}.weight"), &[256, features as i64, 4])?;
    // Static time-token projection shard: the [256, features, 4] GGUF bytes
    // are reordered once on cache miss; the GPU upload is then reused. The
    // bias stays on the regular `weight` primitive.
    let fullname = format!("{}{}{name}.weight", g.namespace, g.prefix);
    let dims = [(4 * features) as i64, 256];
    let elem = raw.dtype().bytes();
    let bytes = raw.data();
    let w = g.constant_weight(&raw, &fullname, &dims, move || {
        Cow::Owned(reorder_time_tokens_bytes(bytes, features, elem))
    })?;
    let b = g.weight(&format!("{name}.bias"), &[256])?;
    unsafe {
        let x = ggml_add(g.ctx, ggml_mul_mat(g.ctx, w, x), b);
        Ok(ggml_reshape_4d(
            g.ctx,
            x,
            256,
            1,
            steps as i64,
            batch as i64,
        ))
    }
}

/// Pure reorder for the static time-token shard: [256, features, 4] GGUF
/// bytes into `[(4 * features), 256]` matmul layout. Called only inside the
/// `constant_weight` cache-miss closure; unit-tested below.
fn reorder_time_tokens_bytes(bytes: &[u8], features: usize, elem: usize) -> Vec<u8> {
    let mut reordered = Vec::with_capacity(bytes.len());
    for out in 0..256 {
        for tap in 0..4 {
            for feature in 0..features {
                let offset = ((out * features + feature) * 4 + tap) * elem;
                reordered.extend_from_slice(&bytes[offset..offset + elem]);
            }
        }
    }
    reordered
}

#[cfg(test)]
mod tests {
    use super::reorder_time_tokens_bytes;

    #[test]
    fn time_tokens_reorder_matches_tap_major_layout() {
        // [256, features=2, tap=4] with elem=1: out 0 tap 0 covers
        // offsets 0 and 4, tap 1 covers 1 and 5, etc.
        let raw: Vec<u8> = (0..256 * 2 * 4).map(|i| (i % 251) as u8).collect();
        let out = reorder_time_tokens_bytes(&raw, 2, 1);
        assert_eq!(out.len(), raw.len());
        assert_eq!(&out[0..8], &[raw[0], raw[4], raw[1], raw[5], raw[2], raw[6], raw[3], raw[7]]);
    }
}

#[test]
fn group_norm_keeps_crops_independent() -> Result<()> {
    use gguf_rs_lib::{builder::GGUFBuilder, format::MetadataValue};

    let (bytes, _) = GGUFBuilder::new()
        .add_metadata("general.architecture", MetadataValue::String("test".into()))
        .add_metadata("bundle.kind", MetadataValue::String("test".into()))
        .add_f32_tensor("norm.weight", vec![4], vec![1.; 4])?
        .add_f32_tensor("norm.bias", vec![4], vec![0.; 4])?
        .build_to_bytes()?;
    let weights = Weights::parse(&bytes)?;
    let mut runner = Runner::new(1)?;
    let mut graph = Builder::new(&runner, &weights);
    // Two groups of two channels per crop. Each group has its own offset
    // and alternating direction so missing or mixed crops cannot pass.
    let input: Vec<f32> = (0..6)
        .flat_map(|group| {
            let sign = if group % 2 == 0 { 1. } else { -1. };
            (0..64).map(move |i| group as f32 * 10. + if i < 32 { sign } else { -sign })
        })
        .collect();
    let x = graph.input(&[8, 4, 4, 3], crate::graph::f32_le_bytes(&input));
    let output = group_norm(&mut graph, x, "norm", 4, 2)?;
    graph.prepare(&runner, output)?;
    runner.compute()?;
    let values = unsafe { read(output, input.len()) };
    for (i, value) in values.into_iter().enumerate() {
        let expected = input[i] - (i / 64) as f32 * 10.;
        assert!((value - expected).abs() < 1e-4, "element {i}: {value} vs {expected}");
    }
    Ok(())
}
