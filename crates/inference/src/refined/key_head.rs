use crate::{
    ggml::*,
    graph::{Builder, Node, read},
    weights::{Dtype, TensorView, Weights},
};
use safetensors::SafeTensors;
use std::error::Error;
type Result<T> = std::result::Result<T, Box<dyn Error>>;
const WIDTH: i64 = 256;
const HEADS: i64 = 4;
const LOCAL: i64 = 128;
const KEYS: i64 = 108;

/// Owned FP32 key-head conditioning buffers. `run` builds these from a
/// SafeTensors file at the CLI boundary; the inference itself only sees
/// this struct and the crate-internal `TensorView`.
/// Shapes are `[beats, 3, 1024]` (states), `[beats, 4, 13]` (melody),
/// `[beats]` (vocal), `[beats, 38]` (chord), `[beats, 76]` (chord_context),
/// `[beats]` (beat_bar/beat_position) and `[bars]` (bar_beats).
pub struct KeyInputs {
    pub states: Vec<u8>,
    pub melody: Vec<u8>,
    pub vocal: Vec<u8>,
    pub chord: Vec<u8>,
    pub chord_context: Vec<u8>,
    pub beat_bar: Vec<u8>,
    pub beat_position: Vec<u8>,
    pub bar_beats: Vec<u8>,
    pub beats: usize,
    pub bars: usize,
}

impl KeyInputs {
    pub fn from_safetensors(tensors: &SafeTensors<'_>) -> Result<Self> {
        let take = |name: &str| -> Result<Vec<u8>> {
            let view = tensors.tensor(name)?;
            if view.dtype() != safetensors::Dtype::F32 {
                return Err(format!("expected FP32 {name}").into());
            }
            Ok(view.data().to_vec())
        };
        Ok(Self {
            beats: tensors.tensor("states")?.shape()[0],
            bars: tensors.tensor("bar_beats")?.shape()[0],
            states: take("states")?,
            melody: take("melody")?,
            vocal: take("vocal")?,
            chord: take("chord")?,
            chord_context: take("chord_context")?,
            beat_bar: take("beat_bar")?,
            beat_position: take("beat_position")?,
            bar_beats: take("bar_beats")?,
        })
    }
}

/// Key head inside `sheetsage2-refined.gguf` under the `key.` namespace.
pub fn run_weighted_namespaced(
    namespace: &str,
    weights: &Weights<'_>,
    inputs: &KeyInputs,
    threads: i32,
    local_weight: f32,
) -> Result<Vec<f32>> {
    run_weighted_inner(namespace, weights, inputs, threads, local_weight)
}

fn run_weighted_inner(
    namespace: &str,
    weights: &Weights<'_>,
    inputs: &KeyInputs,
    threads: i32,
    local_weight: f32,
) -> Result<Vec<f32>> {
    fn view<'b>(
        data: &'b [u8],
        shape: &[usize],
    ) -> std::result::Result<TensorView<'b>, Box<dyn Error>> {
        TensorView::new(Dtype::F32, shape.to_vec(), data)
    }
    let (t, n) = (inputs.beats, inputs.bars);
    let take = |name: &str, v: TensorView<'_>| -> Result<Vec<f32>> {
        if v.dtype() != Dtype::F32 {
            return Err(format!("expected FP32 {name}").into());
        }
        Ok(float_values(v.data()))
    };
    let beat_bar = take("beat_bar", view(&inputs.beat_bar, &[t])?)?;
    let beat_pos = take("beat_position", view(&inputs.beat_position, &[t])?)?;
    let bar_beats = take("bar_beats", view(&inputs.bar_beats, &[n])?)?;
    let melody = take("melody", view(&inputs.melody, &[t, 4, 13])?)?;
    let vocal = take("vocal", view(&inputs.vocal, &[t])?)?;
    let chord = take("chord", view(&inputs.chord, &[t, 38])?)?;
    let links = take(
        "chord_context",
        view(&inputs.chord_context, &[t, 76])?,
    )?;
    let states = take("states", view(&inputs.states, &[t, 3, 1024])?)?;
    let (t, n) = (beat_bar.len(), bar_beats.len());
    if t == 0
        || n == 0
        || beat_pos.len() != t
        || melody.len() != t * 52
        || vocal.len() != t
        || chord.len() != t * 38
        || links.len() != t * 76
        || states.len() != t * 3 * 1024
    {
        return Err("unexpected key head inputs".into());
    }
    let (t_i, n_i) = (t as i64, n as i64);
    let membership: Vec<_> = (0..n)
        .flat_map(|i| {
            let count = beat_bar.iter().filter(|&&v| v == i as f32).count().max(1) as f32;
            beat_bar
                .iter()
                .map(move |&b| if b == i as f32 { 1. / count } else { 0. })
        })
        .collect();
    let mut runner = Runner::on_device(threads, "CPU")?;
    let mut g = Builder::with_namespace(&runner, weights, namespace);
    let ctx = g.ctx;
    let beat_ids = index(&mut g, &beat_pos, 15);
    let bar_ids = index(&mut g, &bar_beats, 16);
    let member = g.input(&[t_i, n_i], bytes(membership.iter().copied()));
    let mut beat_states = None;
    for group in 0..3 {
        let state = g.input(
            &[1024, t_i],
            bytes(
                states
                    .as_chunks::<{ 3 * 1024 }>()
                    .0
                    .iter()
                    .flat_map(|x| x[group * 1024..(group + 1) * 1024].iter().copied()),
            ),
        );
        let x = g.norm(state, &format!("states.{group}.0"), 1024)?;
        let x = g.linear(x, &format!("states.{group}.1"), 1024, WIDTH)?;
        beat_states = Some(beat_states.map_or(x, |a| unsafe { ggml_add(ctx, a, x) }));
    }
    let mel = g.input(
        &[53, t_i],
        bytes(
            melody
                .as_chunks::<52>()
                .0
                .iter()
                .zip(&vocal)
                .flat_map(|(m, &v)| m.iter().copied().chain([v])),
        ),
    );
    let c = g.input(&[38, t_i], bytes(chord.iter().copied()));
    let mel = g.linear(mel, "melody", 53, WIDTH)?;
    let c = g.linear(c, "chord", 38, WIDTH)?;
    let pos = g.weight("beat_position.weight", &[WIDTH, 16])?;
    let counts = g.weight("bar_beats.weight", &[WIDTH, 17])?;
    let fourier = g.input(
        &[8, n_i],
        bytes((0..n).flat_map(|b| {
            [1., 2., 4., 8.].into_iter().flat_map(move |k| {
                let theta = std::f32::consts::PI * k * b as f32 / n as f32;
                [theta.sin(), theta.cos()]
            })
        })),
    );
    let fourier = g.linear(fourier, "song_position", 8, WIDTH)?;
    let distance = g.tensor("distance", &[4, 4, 129])?.as_f32();
    let outputs = unsafe {
        let input = ggml_add(ctx, ggml_add(ctx, beat_states.unwrap(), mel), c);
        let mut x = ggml_add(ctx, input, ggml_get_rows(ctx, pos, beat_ids));
        for i in 0..2 {
            g.prefix = format!("beat_layers.{i}.");
            x = conv(&mut g, x, WIDTH, t_i, 1, 9)?;
        }
        let mut y = pool(ctx, x, member, 1, n_i, t_i);
        y = ggml_add(
            ctx,
            ggml_add(ctx, y, ggml_get_rows(ctx, counts, bar_ids)),
            fourier,
        );
        for i in 0..4 {
            g.prefix = format!("bar_layers.{i}.");
            let bias = g.input(
                &[n_i, n_i, HEADS],
                bytes((0..HEADS as usize).flat_map(|head| {
                    let lookup = &distance[(i * 4 + head) * 129..][..129];
                    (0..n_i).flat_map(move |row| {
                        (0..n_i).map(move |col| lookup[((col - row).clamp(-64, 64) + 64) as usize])
                    })
                })),
            );
            y = attend(&mut g, y, bias, n_i)?;
        }
        g.prefix.clear();
        y = g.norm(y, "norm", WIDTH)?;
        let whole = g.linear(y, "key", WIDTH, KEYS)?;
        let boundary = g.linear(y, "boundary", WIDTH, 1)?;
        let local_inputs = LocalInputs {
            chord: &chord,
            links: &links,
            melody: &melody,
            vocal: &vocal,
            beat_ids,
            member,
            beats: t_i,
            bars: n_i,
        };
        let local = local(&mut g, &local_inputs)?;
        [whole, boundary, local]
    };
    g.prepare_outputs(&runner, &outputs)?;
    runner.compute()?;
    unsafe {
        let whole = read(outputs[0], n * KEYS as usize);
        let boundary = read(outputs[1], n);
        let local = read(outputs[2], n * KEYS as usize);
        let mut result = Vec::with_capacity(n * 109);
        for bar in 0..n {
            let w = &whole[bar * 108..][..108];
            let local_at = |i: usize| local[(i % 12) * n * 9 + bar * 9 + i / 12];
            let normal = logsumexp(w.iter().copied());
            let local_normal = logsumexp((0..108).map(local_at));
            for (i, &w) in w.iter().enumerate() {
                result.push(w - normal + local_weight * (local_at(i) - local_normal));
            }
            result.push(boundary[bar]);
        }
        Ok(result)
    }
}

fn bytes(data: impl Iterator<Item = f32>) -> Vec<u8> {
    data.flat_map(f32::to_le_bytes).collect()
}
fn float_values(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect()
}
fn index(g: &mut Builder<'_>, data: &[f32], limit: i32) -> Node {
    let values: Vec<_> = data
        .iter()
        .flat_map(|&x| (x as i32).clamp(0, limit).to_le_bytes())
        .collect();
    g.input_type(&[data.len() as i64], values, GGML_TYPE_I32)
}
fn logsumexp(it: impl Iterator<Item = f32> + Clone) -> f32 {
    let peak = it.clone().fold(f32::NEG_INFINITY, f32::max);
    peak + it.map(|v| (v - peak).exp()).sum::<f32>().ln()
}

unsafe fn conv(g: &mut Builder<'_>, x: Node, w: i64, t: i64, b: i64, k: i64) -> Result<Node> {
    let ctx = g.ctx;
    let depth = g.tensor("depth.weight", &[w, 1, k])?;
    let weight = g.input_type(&[k, 1, 1, w], depth.data(), depth.ggml_dtype());
    let bias = g.weight("depth.bias", &[w])?;
    let norm = g.norm(x, "norm", w)?;
    unsafe {
        let z = ggml_cont(ctx, ggml_transpose(ctx, norm));
        let z = ggml_reshape_4d(ctx, z, t, 1, w, b);
        let z = ggml_conv_2d_dw_direct(ctx, weight, z, 1, 1, (k / 2) as i32, 0, 1, 1);
        let z = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_3d(ctx, z, t, w, b)));
        let z = ggml_add(ctx, z, bias);
        let z = g.linear(z, "point", w, w * 2)?;
        let z = g.linear(ggml_gelu_erf(ctx, z), "out", w * 2, w)?;
        Ok(ggml_add(ctx, x, z))
    }
}

unsafe fn pool(ctx: *mut Context, x: Node, member: Node, b: i64, n: i64, t: i64) -> Node {
    unsafe {
        let x = ggml_cont(ctx, ggml_transpose(ctx, x));
        let member = if b == 1 {
            member
        } else {
            ggml_repeat_4d(ctx, member, t, n, b, 1)
        };
        ggml_mul_mat(ctx, x, member)
    }
}

unsafe fn attend(g: &mut Builder<'_>, x: Node, bias: Node, n: i64) -> Result<Node> {
    let ctx = g.ctx;
    unsafe {
        let norm = g.norm(x, "norm1", WIDTH)?;
        let packed = g.linear(norm, "qkv", WIDTH, 3 * WIDTH)?;
        let split = |offset| {
            let m = ggml_view_2d(ctx, packed, WIDTH, n, 3072, offset);
            let m = ggml_reshape_3d(ctx, ggml_cont(ctx, m), 64, 4, n);
            ggml_cont(ctx, ggml_permute(ctx, m, 0, 2, 1, 3))
        };
        let (q, k, v) = (split(0), split(1024), split(2048));
        let scores = ggml_add(ctx, ggml_scale(ctx, ggml_mul_mat(ctx, k, q), 0.125), bias);
        let v = ggml_cont(ctx, ggml_transpose(ctx, v));
        let a = ggml_mul_mat(ctx, v, ggml_soft_max(ctx, scores));
        let a = ggml_cont(ctx, ggml_permute(ctx, a, 0, 2, 1, 3));
        let a = g.linear(ggml_reshape_2d(ctx, a, WIDTH, n), "proj", WIDTH, WIDTH)?;
        let x = ggml_add(ctx, x, a);
        let h = g.norm(x, "norm2", WIDTH)?;
        let h = g.linear(h, "ff.0", WIDTH, 4 * WIDTH)?;
        let h = g.linear(ggml_gelu_erf(ctx, h), "ff.3", 4 * WIDTH, WIDTH)?;
        Ok(ggml_add(ctx, x, h))
    }
}

/// Borrowed per-beat inputs for [`local`]: chord/meloody slices plus the
/// graph nodes and beat/bar counts. Groups the nine previous parameters
/// so the transposed local head stays a two-argument call.
struct LocalInputs<'a> {
    chord: &'a [f32],
    links: &'a [f32],
    melody: &'a [f32],
    vocal: &'a [f32],
    beat_ids: Node,
    member: Node,
    beats: i64,
    bars: i64,
}

fn local(g: &mut Builder<'_>, inputs: &LocalInputs<'_>) -> Result<Node> {
    let ctx = g.ctx;
    let beats = inputs.beats;
    let bars = inputs.bars;
    let mut data = Vec::with_capacity(12 * beats as usize * 599 * 4);
    for tonic in 0..12 {
        for i in 0..beats as usize {
            let current = &inputs.chord[i * 38..][..38];
            let previous = &inputs.links[i * 76..][..38];
            let next = &inputs.links[i * 76 + 38..][..38];
            let rotate = |x: &[f32], base: usize, j: usize| x[base + (tonic + j) % 12];
            for c in [current, previous, next] {
                for (base, flag) in [(0, Some(12)), (13, Some(25)), (26, None)] {
                    data.extend(bytes((0..12).map(|j| rotate(c, base, j))));
                    if let Some(f) = flag {
                        data.extend(c[f].to_le_bytes())
                    }
                }
            }
            for (a, b, base) in [
                (previous, current, 0),
                (current, next, 0),
                (previous, current, 13),
            ] {
                data.extend(bytes((0..12).flat_map(|j| {
                    (0..12).map(move |k| rotate(a, base, j) * rotate(b, base, k))
                })));
            }
            let mel = &inputs.melody[i * 52..][..52];
            for slot in mel.as_chunks::<13>().0 {
                data.extend(bytes((0..12).map(|j| rotate(slot, 0, j))));
            }
            data.extend(bytes(
                mel.as_chunks::<13>().0.iter().map(|slot| slot[12]).chain([inputs.vocal[i]]),
            ));
        }
    }
    g.prefix = "local.".into();
    let input = g.input(&[599, beats, 12], data);
    let pos = g.weight("beat_position.weight", &[LOCAL, 16])?;
    let input = g.linear(input, "input", 599, LOCAL)?;
    unsafe {
        let mut x = ggml_add(ctx, input, ggml_get_rows(ctx, pos, inputs.beat_ids));
        for i in 0..3 {
            g.prefix = format!("local.beat_layers.{i}.");
            x = conv(g, x, LOCAL, beats, 12, 5)?;
        }
        let mut y = pool(ctx, x, inputs.member, 12, bars, beats);
        g.prefix = "local.bar_layers.0.".into();
        y = conv(g, y, LOCAL, bars, 12, 5)?;
        g.prefix = "local.".into();
        let y = g.norm(y, "head.0", LOCAL)?;
        g.linear(y, "head.1", LOCAL, 9)
    }
}
