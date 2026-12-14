use super::{beat_decode::{Bar, BeatGrid, track}, beat_timing::{bar_layout, median_beat_step}, encoder, frame_head, key_head::{self, KeyInputs}};
use crate::{
    numerics::{sigmoid, softmax},
    weights::{
        Dtype, REFINED_BEAT_PREFIX, REFINED_HARMONY_PREFIX, REFINED_KEY_PREFIX,
        REFINED_MELODY_PREFIX, TensorView, Weights,
    },
};
use serde::{Deserialize, Serialize};
use std::{error::Error, fs, path::Path};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const NOTES: [&str; 12] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];
const MODES: [&str; 9] = [
    "major",
    "dorian",
    "phrygian",
    "lydian",
    "mixolydian",
    "minor",
    "locrian",
    "harmonic_minor",
    "phrygian_dominant",
];

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Annotations {
    pub duration: f64,
    pub beats: Vec<f64>,
    pub downbeats: Vec<f64>,
    /// Per-bar denominators/meters from the beat head's `bar_unit`
    /// output (upstream `HeadBeats` `bars`). Defaulted so annotation
    /// files written before `bars` existed still deserialize.
    #[serde(default)]
    pub bars: Vec<Bar>,
    /// Candidate beats-per-bar meters the tracker considered (upstream
    /// `HeadBeats` `meters`).
    #[serde(default)]
    pub meters: Vec<usize>,
    pub keys: Vec<Key>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Key {
    pub start: f64,
    pub end: f64,
    pub key: String,
    pub bars: usize,
}

#[derive(Deserialize)]
struct Config {
    key_tracker: KeyHead,
    mode_counts: Option<Vec<f64>>,
}
#[derive(Deserialize)]
struct KeyHead {
    decoding: Options,
}
#[derive(Deserialize)]
struct Options {
    local_weight: f32,
    boundary_weight: f64,
    mode_tau: f64,
    min_bars: Option<usize>,
}

pub struct Encoded {
    config: Config,
    states: Vec<Vec<f32>>,
    duration: f64,
}

pub fn run(bundle: &Path, wave: &[f32], threads: i32) -> Result<Annotations> {
    encode(bundle, wave, threads)?.infer(bundle, threads)
}

/// Entry point: `sheetsage2-refined.gguf` holds the config, encoder and
/// all heads in one file.
fn bundle_config(path: &Path) -> Result<Config> {
    let file = std::fs::File::open(path)?;
    // SAFETY: the checkpoint is read-only for the duration of this call.
    let map = unsafe { memmap2::Mmap::map(&file)? };
    let weights = Weights::parse(&map)?;
    weights.check_bundle("sheetsage2-refined")?;
    Ok(serde_json::from_str(&weights.bundle_config()?)?)
}

pub fn encode(bundle: &Path, wave: &[f32], threads: i32) -> Result<Encoded> {
    let config = bundle_config(bundle)?;
    let layers: Vec<_> = (0..25).collect();
    let states = encoder::encode_file(bundle, wave, &layers, threads)?;
    Ok(Encoded {
        config,
        states,
        duration: wave.len() as f64 / 24000.,
    })
}

impl Encoded {
    pub fn infer(self, bundle: &Path, threads: i32) -> Result<Annotations> {
        infer_bundle(bundle, self, threads)
    }
}

fn infer_bundle(path: &Path, encoded: Encoded, threads: i32) -> Result<Annotations> {
    let Encoded {
        config,
        states,
        duration,
    } = encoded;
    let file = fs::File::open(path)?;
    // SAFETY: the bundle is read-only for the duration of this call.
    let map = unsafe { memmap2::Mmap::map(&file)? };
    let bundle = Weights::parse(&map)?;
    bundle.check_bundle("sheetsage2-refined")?;
    let heads = [
        ("beat", REFINED_BEAT_PREFIX),
        ("melody", REFINED_MELODY_PREFIX),
        ("harmony", REFINED_HARMONY_PREFIX),
    ];
    let frames = states[0].len() / 1024;
    let mut outputs = [Vec::new(), Vec::new(), Vec::new()];
    for start in (0..frames).step_by(7500) {
        let count = (frames - start).min(7500);
        let bytes_per_layer = count * 1024 * size_of::<f32>();
        let size = states.len() * bytes_per_layer;
        let mut storage = vec![0; size + 63];
        let offset = storage.as_ptr().align_offset(64);
        let packed = &mut storage[offset..offset + size];
        for (state, dest) in states.iter().zip(packed.chunks_exact_mut(bytes_per_layer)) {
            let samples = &state[start * 1024..(start + count) * 1024];
            dest.copy_from_slice(&crate::graph::f32_le_bytes(samples));
        }
        let run = |index: usize, workers: i32| -> Result<Vec<f32>> {
            let (kind, namespace) = heads[index];
            let view = TensorView::new(Dtype::F32, vec![25, count, 1024], packed)?;
            frame_head::run_namespaced(namespace, kind, &bundle, view, workers)
        };
        if threads < 3 {
            for (index, out) in outputs.iter_mut().enumerate() {
                out.extend(run(index, threads)?);
            }
        } else {
            std::thread::scope(|scope| -> Result<()> {
                let workers: Vec<_> = (0..3)
                    .map(|i| {
                        let workers = threads / 3 + if i == 2 { threads % 3 } else { 0 };
                        scope.spawn(move || run(i, workers).map_err(|error| error.to_string()))
                    })
                    .collect();
                for (worker, out) in workers.into_iter().zip(&mut outputs) {
                    out.extend(worker.join().map_err(|_| "frame head worker panicked")??);
                }
                Ok(())
            })?;
        }
    }
    let BeatGrid {
        beats,
        downbeats,
        bars,
        meters,
    } = track(&outputs[0]);
    let keys = if beats.len() < 2 {
        vec![]
    } else {
        let options = &config.key_tracker.decoding;
        let data = key_inputs(&states, &outputs[1], &outputs[2], &beats, &downbeats)?;
        let result = key_head::run_weighted_namespaced(
            REFINED_KEY_PREFIX,
            &bundle,
            &data,
            threads,
            options.local_weight,
        )?;
        decode_keys(
            &result,
            &beats,
            &downbeats,
            duration,
            options,
            config.mode_counts.as_deref(),
        )
    };
    Ok(Annotations {
        duration,
        beats,
        downbeats,
        bars,
        meters,
        keys,
    })
}

/// Run a selected subset of frame heads over already-encoded states.
/// `heads` entries are `(kind, namespace)` with output widths 51 (beat),
/// 128 (melody) and 38 (harmony). Chunking matches `infer_bundle`.
fn run_selected_heads(
    bundle: &Weights<'_>,
    states: &[Vec<f32>],
    threads: i32,
    heads: &[(&str, &str)],
) -> Result<Vec<Vec<f32>>> {
    let frames = states[0].len() / 1024;
    let mut outputs: Vec<Vec<f32>> = heads.iter().map(|_| Vec::new()).collect();
    for start in (0..frames).step_by(7500) {
        let count = (frames - start).min(7500);
        let bytes_per_layer = count * 1024 * size_of::<f32>();
        let size = states.len() * bytes_per_layer;
        let mut storage = vec![0; size + 63];
        let offset = storage.as_ptr().align_offset(64);
        let packed = &mut storage[offset..offset + size];
        for (state, dest) in states.iter().zip(packed.chunks_exact_mut(bytes_per_layer)) {
            let samples = &state[start * 1024..(start + count) * 1024];
            dest.copy_from_slice(&crate::graph::f32_le_bytes(samples));
        }
        let run = |index: usize, workers: i32| -> Result<Vec<f32>> {
            let (kind, namespace) = heads[index];
            let view = TensorView::new(Dtype::F32, vec![25, count, 1024], packed)?;
            frame_head::run_namespaced(namespace, kind, bundle, view, workers)
        };
        if threads < heads.len() as i32 {
            for (index, out) in outputs.iter_mut().enumerate() {
                out.extend(run(index, threads)?);
            }
        } else {
            std::thread::scope(|scope| -> Result<()> {
                let workers: Vec<_> = (0..heads.len())
                    .map(|i| {
                        let workers = threads / heads.len() as i32
                            + if i == heads.len() - 1 {
                                threads % heads.len() as i32
                            } else {
                                0
                            };
                        scope.spawn(move || run(i, workers).map_err(|error| error.to_string()))
                    })
                    .collect();
                for (worker, out) in workers.into_iter().zip(&mut outputs) {
                    out.extend(worker.join().map_err(|_| "frame head worker panicked")??);
                }
                Ok(())
            })?;
        }
    }
    Ok(outputs)
}

/// Validate borrowed encoder states for the shared server pass: refined
/// bundle plus 25 equal `[frames, 1024]` layers.
fn check_shared_states(weights: &Weights<'_>, states: &[Vec<f32>]) -> Result<()> {
    weights.check_bundle("sheetsage2-refined")?;
    if states.len() != 25
        || states
            .iter()
            .any(|s| s.is_empty() || s.len() != states[0].len())
        || !states[0].len().is_multiple_of(1024)
    {
        return Err("shared encoder states must hold 25 equal [frames, 1024] layers".into());
    }
    Ok(())
}

/// One shared beat+melody pass over borrowed encoder states, used by every
/// branch in a request. Returns `(beat_logits, melody_logits)` with 51 and
/// 128 values per encoder frame. Running this once per request (instead of
/// once per branch) is what keeps combined Chords+Sections from doubling
/// the frame-head work; harmony/key stages stay Chords-only below.
pub(crate) fn beat_melody_logits(
    weights: &Weights<'_>,
    states: &[Vec<f32>],
    threads: i32,
) -> Result<BeatMelodyLogits> {
    check_shared_states(weights, states)?;
    let heads = [
        ("beat", REFINED_BEAT_PREFIX),
        ("melody", REFINED_MELODY_PREFIX),
    ];
    let mut outputs = run_selected_heads(weights, states, threads, &heads)?;
    let melody_logits = outputs.pop().expect("melody head output");
    let beat_logits = outputs.pop().expect("beat head output");
    Ok(BeatMelodyLogits {
        beat_logits,
        melody_logits,
    })
}

/// Raw beat + melody head logits over borrowed encoder states.
///
/// Groups the two per-frame logit streams so the shared pass stays a
/// single call per request instead of an anonymous tuple.
#[derive(Debug)]
pub(crate) struct BeatMelodyLogits {
    pub(crate) beat_logits: Vec<f32>,
    pub(crate) melody_logits: Vec<f32>,
}

/// Harmony logits over borrowed encoder states. Chords-only; a failure
/// here fails just the Chords branch, never Sections.
pub fn harmony_logits(
    weights: &Weights<'_>,
    states: &[Vec<f32>],
    threads: i32,
) -> Result<Vec<f32>> {
    check_shared_states(weights, states)?;
    let heads = [("harmony", REFINED_HARMONY_PREFIX)];
    let mut outputs = run_selected_heads(weights, states, threads, &heads)?;
    Ok(outputs.pop().expect("harmony head output"))
}

/// Named key-stage inputs over borrowed shared state. Groups the harmony
/// logits, beat timing and duration so the strict key call stays a
/// two-argument call instead of a positional tuple.
pub struct KeyStageInputs<'a> {
    pub states: &'a [Vec<f32>],
    pub melody: &'a [f32],
    pub harmony: &'a [f32],
    pub beats: &'a [f64],
    pub downbeats: &'a [f64],
    pub duration: f64,
    pub threads: i32,
}

/// Strict key decoding for the Chords branch. Short audio with fewer than two
/// beats yields empty keys by design (no key evidence); any other key-head
/// failure is returned so Chords never silently ships with missing key data.
/// Sections never reads keys, so a key failure there cannot suppress them.
pub fn keys_strict(weights: &Weights<'_>, inputs: &KeyStageInputs<'_>) -> Result<Vec<Key>> {
    weights.check_bundle("sheetsage2-refined")?;
    let config: Config = serde_json::from_str(&weights.bundle_config()?)?;
    if inputs.beats.len() < 2 {
        return Ok(Vec::new());
    }
    let options = &config.key_tracker.decoding;
    let data = key_inputs(
        inputs.states,
        inputs.melody,
        inputs.harmony,
        inputs.beats,
        inputs.downbeats,
    )?;
    let result = key_head::run_weighted_namespaced(
        REFINED_KEY_PREFIX,
        weights,
        &data,
        inputs.threads,
        options.local_weight,
    )?;
    Ok(decode_keys(
        &result,
        inputs.beats,
        inputs.downbeats,
        inputs.duration,
        options,
        config.mode_counts.as_deref(),
    ))
}

fn f32_bytes(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(f32::to_le_bytes).collect()
}
fn round_half(x: f32) -> f32 {
    half::f16::from_f32(x).to_f32()
}

fn bounds(a: f64, b: f64, frames: usize) -> std::ops::Range<usize> {
    let lo = (a * 25. - 0.5).ceil().clamp(0., (frames - 1) as f64) as usize;
    let hi = (b * 25. - 0.5).ceil().clamp(1., frames as f64) as usize;
    lo..hi.max(lo + 1)
}
fn averages(data: &[f32], width: usize, spans: &[std::ops::Range<usize>]) -> Vec<f32> {
    let mut acc = vec![0.0_f64; width];
    let mut prefix = vec![0.0_f32; width];
    for row in data.chunks_exact(width) {
        for (s, &x) in acc.iter_mut().zip(row) {
            *s += f64::from(x);
        }
        prefix.extend(acc.iter().map(|&x| x as f32));
    }
    spans
        .iter()
        .flat_map(|r| {
            (0..width).map(|i| {
                round_half(
                    (prefix[r.end * width + i] - prefix[r.start * width + i]) / r.len() as f32,
                )
            })
        })
        .collect()
}

fn key_inputs(
    states: &[Vec<f32>],
    mel: &[f32],
    chord: &[f32],
    beats: &[f64],
    downs: &[f64],
) -> Result<KeyInputs> {
    let frames = states[0].len() / 1024;
    let t = beats.len();
    let bars = bar_layout(beats, downs);
    let bar = &bars.bar_for_beat;
    let starts = &bars.first_beat_of_bar;
    let n = starts.len();
    let mut edges = beats.to_vec();
    edges.push(beats[t - 1] + median_beat_step(beats));
    let spans: Vec<_> = edges
        .windows(2)
        .map(|x| bounds(x[0], x[1], frames))
        .collect();
    let slots: Vec<_> = edges
        .windows(2)
        .flat_map(|x| {
            (0..4).map(move |i| {
                let step = (x[1] - x[0]) / 4.;
                bounds(x[0] + i as f64 * step, x[0] + (i + 1) as f64 * step, frames)
            })
        })
        .collect();
    let mut groups = Vec::with_capacity(frames * 3 * 1024);
    for f in 0..frames {
        let off = f * 1024;
        for (lo, hi) in [(0, 9), (9, 17), (17, 25)] {
            let mut sum = [0.0; 1024];
            for layer in &states[lo..hi] {
                for (value, &sample) in sum.iter_mut().zip(&layer[off..off + 1024]) {
                    *value += sample;
                }
            }
            groups.extend(
                sum.into_iter()
                    .map(|value| round_half(value / (hi - lo) as f32)),
            );
        }
    }
    let mut notes = Vec::with_capacity(frames * 13);
    let mut sung = Vec::with_capacity(frames);
    for row in mel.as_chunks::<128>().0 {
        let pitch = softmax(&row[..89]);
        let mut classes = [0.; 13];
        classes[12] = pitch[0];
        for key in 0..88 {
            classes[(key + 21) % 12] += pitch[key + 1];
        }
        notes.extend(classes);
        sung.push((1. - pitch[0]) * sigmoid(row[127]));
    }
    let harmony: Vec<_> = chord
        .as_chunks::<38>()
        .0
        .iter()
        .flat_map(|x| {
            softmax(&x[..13])
                .into_iter()
                .chain(softmax(&x[13..26]))
                .chain(x[26..].iter().map(|&v| sigmoid(v)))
        })
        .collect();
    let state = averages(&groups, 3072, &spans);
    let mel = averages(&notes, 13, &slots);
    let vocal = averages(&sung, 1, &spans);
    let chord = averages(&harmony, 38, &spans);
    let mut contexts = vec![0.; t * 76];
    let signatures: Vec<_> = chord
        .as_chunks::<38>()
        .0
        .iter()
        .map(|x| {
            let root = (0..13)
                .rev()
                .max_by(|&a, &b| x[a].total_cmp(&x[b]))
                .unwrap();
            let notes = x[26..]
                .iter()
                .enumerate()
                .fold(0, |acc, (i, &p)| acc | ((p > 0.5) as usize) << i);
            (root, notes)
        })
        .collect();
    let mut i = 0;
    while i < t {
        let mut end = i + 1;
        while end < t && signatures[i] == signatures[end] {
            end += 1;
        }
        for at in i..end {
            if i > 0 {
                contexts[at * 76..at * 76 + 38].copy_from_slice(&chord[(i - 1) * 38..i * 38]);
            }
            if end < t {
                contexts[at * 76 + 38..at * 76 + 76]
                    .copy_from_slice(&chord[end * 38..(end + 1) * 38]);
            }
        }
        i = end;
    }
    let position = (0..t).map(|i| (i - starts[bar[i]]) as f32);
    let mut counts = vec![0.; n];
    for &b in bar {
        counts[b] += 1.;
    }
    Ok(KeyInputs {
        beats: t,
        bars: n,
        states: f32_bytes(state.into_iter()),
        melody: f32_bytes(mel.into_iter()),
        vocal: f32_bytes(vocal.into_iter()),
        chord: f32_bytes(chord.into_iter()),
        chord_context: f32_bytes(contexts.into_iter()),
        beat_bar: f32_bytes(bar.iter().map(|&x| x as f32)),
        beat_position: f32_bytes(position),
        bar_beats: f32_bytes(counts.into_iter()),
    })
}

fn decode_keys(
    logits: &[f32],
    beats: &[f64],
    downs: &[f64],
    duration: f64,
    opt: &Options,
    counts: Option<&[f64]>,
) -> Vec<Key> {
    let first = bar_layout(beats, downs).first_beat_of_bar;
    let n = first.len();
    let mut bias = [0.; 9];
    if let Some(counts) = counts {
        let total: f64 = counts.iter().sum();
        for (x, &v) in bias.iter_mut().zip(counts) {
            *x = -opt.mode_tau * (v / total).ln();
        }
    }
    let mut sum = vec![[0.; 108]; n + 1];
    let mut stayed = vec![0.; n + 1];
    let mut change = vec![0.; n];
    for (i, row) in logits.as_chunks::<109>().0.iter().enumerate() {
        let p = f64::from(sigmoid(row[108])).clamp(1e-6, 1. - 1e-6);
        change[i] = opt.boundary_weight * p.ln();
        stayed[i + 1] = stayed[i] + opt.boundary_weight * (-p).ln_1p();
        for k in 0..108 {
            sum[i + 1][k] = sum[i][k] + f64::from(row[k]) + bias[k / 12];
        }
    }
    let mut best = vec![[f64::NEG_INFINITY; 108]; n + 1];
    let mut prev = vec![[(0, 0); 108]; n + 1];
    let mut top = vec![(0, 1); n + 1];
    for end in 1..=n {
        for start in (0..end).rev() {
            if start > 0 && end < n && end - start < opt.min_bars.unwrap_or(1) {
                continue;
            }
            for k in 0..108 {
                let other = if top[start].0 == k {
                    top[start].1
                } else {
                    top[start].0
                };
                let value = sum[end][k] - sum[start][k] + stayed[end] - stayed[start + 1]
                    + if start == 0 {
                        0.
                    } else {
                        best[start][other] + change[start]
                    };
                if value > best[end][k] {
                    best[end][k] = value;
                    prev[end][k] = (start, other);
                }
            }
        }
        let mut order: Vec<_> = (0..108).collect();
        order.sort_by(|&a, &b| best[end][b].total_cmp(&best[end][a]));
        top[end] = (order[0], order[1]);
    }
    let mut edges: Vec<_> = first.iter().map(|&i| beats[i]).collect();
    edges[0] = 0.;
    edges.push(duration.max(beats[beats.len() - 1]));
    let (mut end, mut key) = (n, top[n].0);
    let mut out = Vec::new();
    while end > 0 {
        let (start, before) = prev[end][key];
        let time = |i: usize| (edges[i] * 10000.).round_ties_even() / 10000.;
        out.push(Key {
            start: time(start),
            end: time(end),
            key: format!("{}:{}", NOTES[key % 12], MODES[key / 12]),
            bars: end - start,
        });
        end = start;
        key = before;
    }
    out.reverse();
    out
}
