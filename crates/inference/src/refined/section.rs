//! Embedded section (phrase) head of SheetSage2-Refined.
//!
//! The unified `sheetsage2-refined.gguf` bundle carries the section-s3 model
//! under the `section.` tensor namespace (including `section.priors.*` F32).
//! The registry lives in `sheetsage2.heads` as
//! `section: {prefix:"section.",source:basename}`; the model config is the
//! upstream JSON string at nested `bundle.safetensors_metadata`
//! (`section.config`); decoding weights come from
//! `bundle.config`'s `section_tracker.decoding`.
//!
//! Upstream reference: `sheetsage2_refined/sections.py` (`SectionModel`,
//! `beat_features`, `model_inputs`, `segments`). Per-beat inputs (encoder
//! states averaged per beat over three layer groups, the melody line folded
//! onto pitch classes per sixteenth, how much of the beat is sung) become one
//! vector per bar and a Transformer over all bars lets a phrase be compared
//! with every other one. Decoding is a semi-Markov Viterbi over bars
//! (`segments`); absent decoding keys default to upstream `segments`
//! (`1.0/1.0/1.0`) while the official v0.5.0 config overrides all three
//! explicitly (`8.0/1.0/0.0`).
//!
//! A missing or malformed section head fails validation at startup.
//!
//! ```text
//! inputs   = SectionInputs { states [layers,frames,1024] F32 layer-major,
//!            layers 25 (full shared encoder), frames 25 Hz frames,
//!            melody_logits [frames,128] raw line-head logits,
//!            beats/downbeats seconds, duration seconds }
//! decoding = SectionCapability::decoding(&refined_weights)? // 8/1/0 on v0.5.0
//! output   = run(&refined_weights, &inputs, decoding, threads)
//!              -> Vec<Section> { start, end (4 decimals), label, bars }
//! ```

use super::beat_timing::{FALLBACK_BEAT_STEP, bar_layout, median_beat_step};
use crate::{
    ggml::*,
    graph::{Builder, Node, f32_le_bytes, read},
    numerics::{sigmoid, softmax_into},
    weights::{REFINED_SECTION_PREFIX, Weights},
};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, error::Error};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Section labels in logit order.
pub const LABELS: [&str; 8] = [
    "silence",
    "intro",
    "verse",
    "pre-chorus",
    "chorus",
    "bridge",
    "interlude",
    "outro",
];

/// Encoder layer groups averaged into the per-beat states (upstream BLOCKS).
const BLOCKS: [(usize, usize); 3] = [(0, 9), (9, 17), (17, 25)];
const STATE: usize = 1024;
const MELODY_KEYS: usize = 88;
const MELODY_CLASSES: usize = 13;
const SIXTEENTHS: usize = 4;
const MAX_BAR_BEATS: usize = 16;
const LONGEST: usize = 64;
const FRAME_RATE: f64 = 25.0;

fn round_half(x: f32) -> f32 {
    half::f16::from_f32(x).to_f32()
}

/// Decoding weights (`segments`' weights, upstream
/// `section_tracker.decoding`). Absent keys default to upstream `segments`
/// (`1.0` each); the v0.5.0 bundle overrides all three to `8.0/1.0/0.0`.
/// Unknown fields are ignored; wrong types or non-finite values are rejected
/// by the capability loader (never silently replaced).
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
pub struct Decoding {
    #[serde(default = "one")]
    pub boundary_weight: f64,
    #[serde(default = "one")]
    pub length_weight: f64,
    #[serde(default = "one")]
    pub transition_weight: f64,
}

fn one() -> f64 {
    1.0
}

impl Default for Decoding {
    fn default() -> Self {
        Self {
            boundary_weight: 1.0,
            length_weight: 1.0,
            transition_weight: 1.0,
        }
    }
}

/// Section model config from nested `bundle.safetensors_metadata`
/// (`section.config` upstream JSON string). All fields are required; a
/// declared section with missing or out-of-range hyperparameters fails
/// startup instead of falling back to silent defaults.
#[derive(Clone, Debug, Deserialize)]
struct ModelConfig {
    width: i64,
    heads: i64,
    beat_layers: usize,
    bar_layers: usize,
    relative: i64,
    similarity: bool,
    melody: bool,
}

impl ModelConfig {
    fn validate(&self) -> Result<()> {
        if self.width <= 0 || self.width > 1024 {
            return Err(format!("invalid refined section config width {}", self.width).into());
        }
        if self.heads <= 0 || self.width % self.heads != 0 {
            return Err(
                format!("invalid refined section config heads {} for width {}", self.heads, self.width)
                    .into(),
            );
        }
        if self.beat_layers > 8 {
            return Err(format!(
                "invalid refined section config beat_layers {}",
                self.beat_layers
            )
            .into());
        }
        if self.bar_layers == 0 || self.bar_layers > 12 {
            return Err(format!(
                "invalid refined section config bar_layers {}",
                self.bar_layers
            )
            .into());
        }
        if self.relative < 0 || self.relative > 128 {
            return Err(format!(
                "invalid refined section config relative {}",
                self.relative
            )
            .into());
        }
        Ok(())
    }
}

/// Log priors counted on the training songs (upstream `Priors`).
pub struct Priors {
    first: Vec<f64>,
    transition: Vec<f64>,
    length: Vec<f64>,
    last: Vec<f64>,
}

/// Single namespaced lookup for every `section.*` tensor. All direct
/// `Weights::tensor` accesses in this module go through here so the
/// `section.` prefix cannot drift from `Builder::with_namespace` graphs.
/// `logical` is the `Weights::tensor` shape (reverse of GGUF dims, matching
/// `Builder::weight`/`tensor` callers): linear `[in, out]` GGUF dims are
/// queried as `[out, in]` here.
fn section_tensor<'a>(
    weights: &'a Weights<'a>,
    suffix: &str,
    logical: &[i64],
) -> std::result::Result<crate::weights::TensorView<'a>, Box<dyn Error>> {
    let name = format!("{REFINED_SECTION_PREFIX}{suffix}");
    weights
        .tensor(&name, logical)
        .map_err(|e| format!("tensor {name}: {e}").into())
}

impl Priors {
    fn from_weights(weights: &Weights<'_>) -> Result<Self> {
        let take = |suffix: &str, shape: &[i64]| -> Result<Vec<f64>> {
            let name = format!("{REFINED_SECTION_PREFIX}{suffix}");
            let view = section_tensor(weights, suffix, shape).map_err(|e| {
                format!("invalid refined section model: missing or malformed tensor {name}: {e}")
            })?;
            // Priors must stay F32 on the wire.
            if view.dtype() != crate::weights::Dtype::F32 {
                return Err(format!("invalid refined section model: tensor {name} must be F32").into());
            }
            let values: Vec<f64> = view.as_f32().into_iter().map(f64::from).collect();
            if values.iter().any(|v| v.is_nan() || *v == f64::INFINITY) {
                return Err(format!("invalid refined section model: tensor {name} has NaN or +inf").into());
            }
            Ok(values)
        };
        let first = take("priors.first", &[8])?;
        let transition = take("priors.transition", &[8, 8])?;
        let length = take("priors.length", &[8, 65])?;
        let last = take("priors.last", &[8])?;
        // Length index 0 is unused upstream (stays -inf); other entries must
        // be finite log-probs. First/transition/last must be finite.
        for (name, values) in [
            ("priors.first", &first),
            ("priors.transition", &transition),
            ("priors.last", &last),
        ] {
            if values.iter().any(|v| !v.is_finite()) {
                return Err(format!("invalid refined section model: section.{name} must be finite").into());
            }
        }
        for (label, row) in length.as_chunks::<65>().0.iter().enumerate() {
            if row[0] != f64::NEG_INFINITY {
                return Err(format!(
                    "invalid refined section model: section.priors.length[{label}][0] must be -inf (unused)"
                )
                .into());
            }
            if row[1..].iter().any(|v| !v.is_finite()) {
                return Err(format!(
                    "invalid refined section model: section.priors.length[{label}][1..] must be finite"
                )
                .into());
            }
        }
        Ok(Self {
            first,
            transition,
            length,
            last,
        })
    }
}

/// Validated embedded-section capability for a unified refined bundle.
///
/// Startup validation checks the tensors required by the configured graphs.
#[derive(Clone, Debug)]
pub struct SectionCapability {
    decoding: Decoding,
    config: ModelConfig,
    source: String,
}

impl SectionCapability {
    /// Validate the section registry, decoding parameters and model tensors.
    pub fn load(weights: &Weights<'_>) -> Result<Self> {
        let heads_text = weights.bundle_heads().ok_or("missing sheetsage2.heads")?;
        let heads: BTreeMap<String, HeadEntry> =
            serde_json::from_str(&heads_text).map_err(|e| {
                format!("invalid refined bundle sheetsage2.heads: {e}")
            })?;
        for name in ["beat", "melody", "harmony", "key"] {
            if !heads.contains_key(name) {
                return Err(format!("missing sheetsage2.heads {name}").into());
            }
        }
        let entry = heads.get("section").ok_or("missing sheetsage2.heads section")?;
        if entry.prefix != REFINED_SECTION_PREFIX {
            return Err(format!(
                "invalid refined section head: sheetsage2.heads section.prefix is {:?} (want {:?})",
                entry.prefix, REFINED_SECTION_PREFIX
            )
            .into());
        }
        if entry.source.is_empty() || entry.source.contains('/') || entry.source.contains('\\') {
            return Err(format!(
                "invalid refined section head: sheetsage2.heads section.source is {:?} (want basename)",
                entry.source
            )
            .into());
        }
        let config = section_model_config(weights)?;
        config.validate().map_err(|e| {
            format!("invalid refined section model ({}): {e}", entry.source)
        })?;
        let decoding = section_decoding(weights).map_err(|e| {
            format!("invalid refined section decoding ({}): {e}", entry.source)
        })?;
        // Priors plus practical tensor-shape checks fail startup here so a
        // corrupt declared head never reaches per-request inference.
        let _priors = Priors::from_weights(weights).map_err(|e| {
            format!("invalid refined section model ({}): {e}", entry.source)
        })?;
        validate_section_weights(weights, &config).map_err(|e| {
            format!("invalid refined section model ({}): {e}", entry.source)
        })?;
        Ok(Self { decoding, config, source: entry.source.clone() })
    }

    pub fn decoding(&self) -> Decoding {
        self.decoding
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    pub fn config_width(&self) -> usize {
        self.config.width as usize
    }
}

/// One registry entry in `sheetsage2.heads`.
#[derive(Debug, Deserialize)]
struct HeadEntry {
    prefix: String,
    source: String,
}

/// Upstream model config from nested `bundle.safetensors_metadata`
/// (`section.config` JSON string verbatim).
fn section_model_config(weights: &Weights<'_>) -> Result<ModelConfig> {
    let text = weights.bundle_safetensors_metadata().ok_or(
        "invalid refined section model: bundle is missing bundle.safetensors_metadata section.config",
    )?;
    let outer: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("invalid bundle.safetensors_metadata: {e}"))?;
    let config_text = outer
        .get("section")
        .and_then(|v| v.get("config"))
        .and_then(|v| v.as_str())
        .ok_or("invalid refined section model: bundle.safetensors_metadata is missing section.config")?;
    let config: ModelConfig = serde_json::from_str(config_text)
        .map_err(|e| format!("invalid refined section model section.config: {e}"))?;
    Ok(config)
}

/// Decoding weights from `bundle.config`'s `section_tracker.decoding`.
/// Missing object or missing keys fall back to upstream `segments` defaults
/// (`1.0` each); present values must be finite numbers.
fn section_decoding(weights: &Weights<'_>) -> Result<Decoding> {
    let text = weights.bundle_config().map_err(|e| format!("invalid refined bundle.config: {e}"))?;
    let config: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("invalid refined bundle.config: {e}"))?;
    let decoding_value = config
        .get("section_tracker")
        .and_then(|v| v.get("decoding"));
    let Some(decoding_value) = decoding_value else {
        return Ok(Decoding::default());
    };
    if !decoding_value.is_object() {
        return Err("section_tracker.decoding must be an object".into());
    }
    let decoding: Decoding = serde_json::from_value(decoding_value.clone())
        .map_err(|e| format!("malformed section_tracker.decoding: {e}"))?;
    for (name, value) in [
        ("boundary_weight", decoding.boundary_weight),
        ("length_weight", decoding.length_weight),
        ("transition_weight", decoding.transition_weight),
    ] {
        if !value.is_finite() {
            return Err(format!("section_tracker.decoding.{name} must be finite").into());
        }
    }
    Ok(decoding)
}

/// Startup validation for a declared section head. Checks every tensor the
/// inference graphs actually read for the configured flags, so a truncated
/// bundle fails here and not mid-song. `melody.*` is required iff
/// `config.melody`; `similar` iff `config.similarity`; `phrase.*` is present
/// upstream but unused by decoding and is not required. Failures carry the
/// declaring `section.source` context at the `SectionCapability::load` call
/// site.
fn validate_section_weights(weights: &Weights<'_>, config: &ModelConfig) -> Result<()> {
    let width = config.width;
    let heads = config.heads;
    let check = |suffix: &str, shape: &[i64]| -> Result<()> {
        section_tensor(weights, suffix, shape).map(|_| ()).map_err(|e| {
            format!("tensor {suffix}: {e}").into()
        })
    };
    check("priors.first", &[8])?;
    check("priors.transition", &[8, 8])?;
    check("priors.length", &[8, 65])?;
    check("priors.last", &[8])?;
    for group in 0..3 {
        check(&format!("states.{group}.0.weight"), &[1024])?;
        check(&format!("states.{group}.0.bias"), &[1024])?;
        check(&format!("states.{group}.1.weight"), &[width, 1024])?;
        check(&format!("states.{group}.1.bias"), &[width])?;
    }
    if config.melody {
        check("melody.weight", &[width, 53])?;
        check("melody.bias", &[width])?;
    }
    check("beat_position.weight", &[MAX_BAR_BEATS as i64, width])?;
    for layer in 0..config.beat_layers {
        check(&format!("beat_layers.{layer}.depth.weight"), &[width, 1, 9])?;
        check(&format!("beat_layers.{layer}.depth.bias"), &[width])?;
        check(&format!("beat_layers.{layer}.norm.weight"), &[width])?;
        check(&format!("beat_layers.{layer}.norm.bias"), &[width])?;
        check(&format!("beat_layers.{layer}.point.weight"), &[2 * width, width])?;
        check(&format!("beat_layers.{layer}.point.bias"), &[2 * width])?;
        check(&format!("beat_layers.{layer}.out.weight"), &[width, 2 * width])?;
        check(&format!("beat_layers.{layer}.out.bias"), &[width])?;
    }
    check("bar_beats.weight", &[MAX_BAR_BEATS as i64 + 1, width])?;
    check("song_position.weight", &[width, 8])?;
    check("song_position.bias", &[width])?;
    for layer in 0..config.bar_layers {
        check(&format!("bar_layers.{layer}.norm1.weight"), &[width])?;
        check(&format!("bar_layers.{layer}.norm1.bias"), &[width])?;
        check(&format!("bar_layers.{layer}.norm2.weight"), &[width])?;
        check(&format!("bar_layers.{layer}.norm2.bias"), &[width])?;
        check(&format!("bar_layers.{layer}.qkv.weight"), &[3 * width, width])?;
        check(&format!("bar_layers.{layer}.qkv.bias"), &[3 * width])?;
        check(&format!("bar_layers.{layer}.proj.weight"), &[width, width])?;
        check(&format!("bar_layers.{layer}.proj.bias"), &[width])?;
        check(&format!("bar_layers.{layer}.ff.0.weight"), &[4 * width, width])?;
        check(&format!("bar_layers.{layer}.ff.0.bias"), &[4 * width])?;
        check(&format!("bar_layers.{layer}.ff.3.weight"), &[width, 4 * width])?;
        check(&format!("bar_layers.{layer}.ff.3.bias"), &[width])?;
    }
    check("norm.weight", &[width])?;
    check("norm.bias", &[width])?;
    check("label.weight", &[8, width])?;
    check("label.bias", &[8])?;
    check("boundary.weight", &[1, width])?;
    check("boundary.bias", &[1])?;
    check(
        "distance",
        &[config.bar_layers as i64, heads, 2 * config.relative + 1],
    )?;
    if config.similarity {
        check("similar", &[config.bar_layers as i64, heads, 2])?;
    }
    Ok(())
}

/// Simple decoder inputs from the shared encoder, the melody line head and
/// the beat tracker (see the module docs for shapes).
pub struct SectionInputs {
    /// Layer-major encoder states `[layers, frames, 1024]` F32.
    pub states: Vec<f32>,
    /// 25 (full encoder) or 3 (pre-pooled low/mid/high groups).
    pub layers: usize,
    pub frames: usize,
    /// Raw line-head logits `[frames, 128]` F32.
    pub melody_logits: Vec<f32>,
    /// Tracked beat/downbeat times in seconds.
    pub beats: Vec<f64>,
    pub downbeats: Vec<f64>,
    pub duration: f64,
}

/// One decoded phrase: it starts on a bar of the tracked grid and the last
/// one ends with the song.
#[derive(Clone, Debug, Serialize)]
pub struct Section {
    pub start: f64,
    pub end: f64,
    pub label: String,
    pub bars: usize,
}

/// Decodes sections with startup-validated decoding weights.
pub fn run(
    weights: &Weights<'_>,
    inputs: &SectionInputs,
    decoding: Decoding,
    threads: i32,
) -> Result<Vec<Section>> {
    weights.check_bundle("sheetsage2-refined")?;
    if inputs.beats.len() < 2 {
        return Ok(Vec::new());
    }
    let frames = inputs.frames;
    if frames == 0
        || (inputs.layers != 25 && inputs.layers != 3)
        || inputs.states.len() != inputs.layers * frames * STATE
        || inputs.melody_logits.len() != frames * 128
        || inputs.beats.windows(2).any(|w| {
        w[0].partial_cmp(&w[1]).is_none_or(|ord| ord != std::cmp::Ordering::Less)
    })
    {
        return Err("unexpected section inputs".into());
    }
    let config = section_model_config(weights)?;
    config.validate()?;
    let priors = Priors::from_weights(weights)?;
    let width = config.width as usize;

    // Per-beat features (upstream `beat_features`).
    let SectionBeatFeatures {
        states: beat_states,
        melody: beat_melody,
        vocal: beat_vocal,
    } = beat_features(inputs)?;
    let beats = inputs.beats.len();
    let bars_layout = bar_layout(&inputs.beats, &inputs.downbeats);
    let beat_bar = &bars_layout.bar_for_beat;
    let starts = &bars_layout.first_beat_of_bar;
    let bars = starts.len();
    if bars == 0 {
        return Ok(Vec::new());
    }
    let mut beat_position = vec![0.0f32; beats];
    for (i, &bar) in beat_bar.iter().enumerate() {
        beat_position[i] = (i - starts[bar]) as f32;
    }
    let mut bar_beats = vec![0.0f32; bars];
    for &bar in beat_bar {
        bar_beats[bar] += 1.0;
    }
    let bar_melody = bar_melody(&beat_melody, beat_bar, bars);

    // One vector per beat, then one per bar (upstream `encode` up to pooling).
    let beat_vectors = beat_encode(weights, &config, &beat_states, &beat_melody, &beat_vocal, &beat_position, threads)?;
    let mut pooled = vec![0.0f32; bars * width];
    let mut counts = vec![0usize; bars];
    for (beat, &bar) in beat_bar.iter().enumerate() {
        counts[bar] += 1;
        for c in 0..width {
            pooled[bar * width + c] += beat_vectors[beat * width + c];
        }
    }
    for (bar, &count) in counts.iter().enumerate() {
        let norm = (count.max(1) as f32).recip();
        for c in 0..width {
            pooled[bar * width + c] *= norm;
        }
    }

    let BarScores {
        label_logp,
        boundary_p,
    } = bar_encode(
        weights,
        &config,
        &pooled,
        &bar_melody,
        &bar_beats,
        bars,
        threads,
    )?;
    let phrases = segments(&label_logp, &boundary_p, &priors, decoding, bars);
    let mut edges: Vec<f64> = starts.iter().map(|&i| inputs.beats[i]).collect();
    edges.push(inputs.duration.max(*inputs.beats.last().unwrap()));
    Ok(phrases
        .into_iter()
        .map(|(start, end, label)| {
            let round = |v: f64| (v * 10000.0).round_ties_even() / 10000.0;
            Section {
                start: round(edges[start]),
                end: round(edges[end]),
                label: LABELS[label].to_string(),
                bars: end - start,
            }
        })
        .collect())
}

/// Per-beat features (upstream `beat_features`): states `[beats, 3, 1024]`,
/// melody `[beats, 4, 13]` and vocal `[beats]`. Pooled values are rounded
/// through F16 like the training features.
struct SectionBeatFeatures {
    states: Vec<f32>,
    melody: Vec<f32>,
    vocal: Vec<f32>,
}

fn beat_features(inputs: &SectionInputs) -> Result<SectionBeatFeatures> {
    let frames = inputs.frames;
    let beats = inputs.beats.len();
    // Per-frame layer groups, F16-rounded like `HeadSections.frames`.
    let mut groups = vec![0.0f32; frames * 3 * STATE];
    for f in 0..frames {
        for (g, &(lo, hi)) in BLOCKS.iter().enumerate() {
            for c in 0..STATE {
                let value = if inputs.layers == 25 {
                    let mut sum = 0.0f32;
                    for layer in lo..hi {
                        sum += inputs.states[layer * frames * STATE + f * STATE + c];
                    }
                    sum / (hi - lo) as f32
                } else {
                    inputs.states[g * frames * STATE + f * STATE + c]
                };
                groups[(f * 3 + g) * STATE + c] = round_half(value);
            }
        }
    }
    // Melody pitch classes + sung share per frame.
    let mut classes = vec![0.0f32; frames * MELODY_CLASSES];
    let mut sung = vec![0.0f32; frames];
    for f in 0..frames {
        let row = &inputs.melody_logits[f * 128..][..89];
        let mut pitch = [0.0f32; 89];
        softmax_into(row, &mut pitch);
        let rest = pitch[0];
        classes[f * MELODY_CLASSES + 12] = rest;
        for key in 0..MELODY_KEYS {
            classes[f * MELODY_CLASSES + (key + 21) % 12] += pitch[key + 1];
        }
        let vocal = sigmoid(inputs.melody_logits[f * 128 + 127]);
        sung[f] = (1.0 - rest) * vocal;
    }
    // Beat spans: a frame belongs to a beat if its centre lies in it.
    let spans = beat_spans(&inputs.beats, frames);
    let mut states = vec![0.0f32; beats * 3 * STATE];
    for (b, span) in spans.iter().enumerate() {
        for g in 0..3 {
            for c in 0..STATE {
                let mut sum = 0.0f64;
                for f in span.clone() {
                    sum += f64::from(groups[(f * 3 + g) * STATE + c]);
                }
                states[(b * 3 + g) * STATE + c] = round_half((sum / span.len() as f64) as f32);
            }
        }
    }
    // Sixteenth slots of the pitch classes.
    let raw_step = median_beat_step(&inputs.beats);
    let step = if raw_step > 0.0 {
        raw_step
    } else {
        FALLBACK_BEAT_STEP
    };
    let mut melody = vec![0.0f32; beats * SIXTEENTHS * MELODY_CLASSES];
    for b in 0..beats {
        let start = inputs.beats[b];
        let slot_step = if b + 1 < beats {
            inputs.beats[b + 1] - start
        } else {
            step
        } / SIXTEENTHS as f64;
        for s in 0..SIXTEENTHS {
            let lo = ((start + s as f64 * slot_step) * FRAME_RATE - 0.5)
                .ceil()
                .clamp(0.0, (frames - 1) as f64) as usize;
            let hi = ((start + (s + 1) as f64 * slot_step) * FRAME_RATE - 0.5)
                .ceil()
                .clamp(1.0, frames as f64) as usize;
            let hi = hi.max(lo + 1);
            for c in 0..MELODY_CLASSES {
                let mut sum = 0.0f64;
                for f in lo..hi {
                    sum += f64::from(classes[f * MELODY_CLASSES + c]);
                }
                melody[(b * SIXTEENTHS + s) * MELODY_CLASSES + c] =
                    round_half((sum / (hi - lo) as f64) as f32);
            }
        }
    }
    let mut vocal = vec![0.0f32; beats];
    for (b, span) in spans.iter().enumerate() {
        let mut sum = 0.0f64;
        for f in span.clone() {
            sum += f64::from(sung[f]);
        }
        vocal[b] = round_half((sum / span.len() as f64) as f32);
    }
    Ok(SectionBeatFeatures {
        states,
        melody,
        vocal,
    })
}

fn beat_spans(beats: &[f64], frames: usize) -> Vec<std::ops::Range<usize>> {
    let raw_step = median_beat_step(beats);
    let step = if raw_step > 0.0 {
        raw_step
    } else {
        FALLBACK_BEAT_STEP
    };
    let mut edges = beats.to_vec();
    edges.push(beats[beats.len() - 1] + step);
    edges
        .windows(2)
        .map(|w| {
            let lo = (w[0] * FRAME_RATE - 0.5).ceil().clamp(0.0, (frames - 1) as f64) as usize;
            let hi = (w[1] * FRAME_RATE - 0.5).ceil().clamp(1.0, frames as f64) as usize;
            lo..hi.max(lo + 1)
        })
        .collect()
}

/// Per bar, the 12 pitch classes of the sixteenths of its first four beats
/// (upstream `bar_melody`), flattened `[bars, 192]`.
fn bar_melody(melody: &[f32], beat_bar: &[usize], bars: usize) -> Vec<f32> {
    let beats = beat_bar.len();
    let mut out = vec![0.0f32; bars * 4 * SIXTEENTHS * 12];
    let first: Vec<usize> = (0..bars)
        .map(|bar| beat_bar.partition_point(|&b| b < bar))
        .collect();
    for bar in 0..bars {
        for k in 0..4 {
            let beat = first[bar] + k;
            if beat < beats && beat_bar[beat.min(beats - 1)] == bar {
                let src = &melody[beat * SIXTEENTHS * MELODY_CLASSES..][..SIXTEENTHS * MELODY_CLASSES];
                let dst = &mut out[(bar * 4 + k) * SIXTEENTHS * 12..][..SIXTEENTHS * 12];
                for s in 0..SIXTEENTHS {
                    dst[s * 12..][..12].copy_from_slice(&src[s * MELODY_CLASSES..][..12]);
                }
            }
        }
    }
    out
}

fn bytes_of(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(f32::to_le_bytes).collect()
}

fn index_of(values: &[f32], limit: i32) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&x| (x as i32).clamp(0, limit).to_le_bytes())
        .collect()
}

/// Beat vectors `[256, beats]` (upstream `SectionModel.beat_inputs` plus the
/// beat position and `beat_layers`).
fn beat_encode(
    weights: &Weights<'_>,
    config: &ModelConfig,
    states: &[f32],
    melody: &[f32],
    vocal: &[f32],
    beat_position: &[f32],
    threads: i32,
) -> Result<Vec<f32>> {
    let beats = vocal.len();
    let width = config.width;
    let t = beats as i64;
    let mut runner = Runner::on_device(threads, "CPU")?;
    let mut g = Builder::with_namespace(&runner, weights, REFINED_SECTION_PREFIX);
    let ctx = g.ctx;
    let mut sum: Option<Node> = None;
    for group in 0..3 {
        let state = g.input(
            &[STATE as i64, t],
            bytes_of(
                states
                    .as_chunks::<{ 3 * STATE }>()
                    .0
                    .iter()
                    .flat_map(|x| x[group * STATE..(group + 1) * STATE].iter().copied()),
            ),
        );
        let x = g.norm(state, &format!("states.{group}.0"), STATE as i64)?;
        let x = g.linear(x, &format!("states.{group}.1"), STATE as i64, width)?;
        sum = Some(sum.map_or(x, |prev| unsafe { ggml_add(ctx, prev, x) }));
    }
    if config.melody {
        let mel = g.input(
            &[53, t],
            bytes_of(
                melody
                    .as_chunks::<{ SIXTEENTHS * MELODY_CLASSES }>()
                    .0
                    .iter()
                    .zip(vocal)
                    .flat_map(|(m, &v)| m.iter().copied().chain([v])),
            ),
        );
        let mel = g.linear(mel, "melody", 53, width)?;
        sum = Some(unsafe { ggml_add(ctx, sum.unwrap(), mel) });
    }
    let pos = g.weight("beat_position.weight", &[width, MAX_BAR_BEATS as i64])?;
    let ids = g.input_type(&[t], index_of(beat_position, MAX_BAR_BEATS as i32 - 1), GGML_TYPE_I32);
    let mut x = unsafe { ggml_add(ctx, sum.unwrap(), ggml_get_rows(ctx, pos, ids)) };
    for i in 0..config.beat_layers {
        g.prefix = format!("beat_layers.{i}.");
        x = unsafe { conv(&mut g, x, width, t)? };
    }
    g.prefix.clear();
    g.prepare(&runner, x)?;
    runner.compute()?;
    Ok(unsafe { read(x, beats * width as usize) })
}

/// Per-bar label log-probabilities `[bars, 8]` and boundary probabilities
/// `[bars]` (upstream `SectionModel.forward` from the pooled bars).
struct BarScores {
    label_logp: Vec<f32>,
    boundary_p: Vec<f32>,
}

fn bar_encode(
    weights: &Weights<'_>,
    config: &ModelConfig,
    pooled: &[f32],
    bar_melody: &[f32],
    bar_beats: &[f32],
    bars: usize,
    threads: i32,
) -> Result<BarScores> {
    let width = config.width;
    let heads = config.heads;
    let n = bars as i64;
    let count = bars as f32;
    let fourier: Vec<f32> = (0..bars)
        .flat_map(|b| {
            [1.0, 2.0, 4.0, 8.0].into_iter().flat_map(move |k| {
                let theta = std::f32::consts::PI * k * b as f32 / count;
                [theta.sin(), theta.cos()]
            })
        })
        .collect();
    let bias = attention_bias(weights, config, pooled, bar_melody, bars)?;
    let mut runner = Runner::on_device(threads, "CPU")?;
    let mut g = Builder::with_namespace(&runner, weights, REFINED_SECTION_PREFIX);
    let ctx = g.ctx;
    let pooled_node = g.input(&[width, n], f32_le_bytes(pooled));
    let counts = g.weight("bar_beats.weight", &[width, MAX_BAR_BEATS as i64 + 1])?;
    let bar_ids = g.input_type(&[n], index_of(bar_beats, MAX_BAR_BEATS as i32), GGML_TYPE_I32);
    let song = g.input(&[8, n], f32_le_bytes(&fourier));
    let song = g.linear(song, "song_position", 8, width)?;
    let mut y = unsafe {
        ggml_add(
            ctx,
            ggml_add(ctx, pooled_node, ggml_get_rows(ctx, counts, bar_ids)),
            song,
        )
    };
    for i in 0..config.bar_layers {
        g.prefix = format!("bar_layers.{i}.");
        let layer_bias = g.input(
            &[n, n, heads],
            bytes_of(bias[i * (heads as usize * bars * bars)..][..heads as usize * bars * bars].iter().copied()),
        );
        y = unsafe { attend(&mut g, y, layer_bias, n, width, heads)? };
    }
    g.prefix.clear();
    let y = g.norm(y, "norm", width)?;
    let label = g.linear(y, "label", width, LABELS.len() as i64)?;
    let boundary = g.linear(y, "boundary", width, 1)?;
    g.prepare_outputs(&runner, &[label, boundary])?;
    runner.compute()?;
    let (label, boundary) = unsafe { (read(label, bars * LABELS.len()), read(boundary, bars)) };
    let mut logp = vec![0.0f32; bars * LABELS.len()];
    for (bar, row) in label.as_chunks::<{ LABELS.len() }>().0.iter().enumerate() {
        let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = row.iter().map(|&v| (v - peak).exp()).sum();
        for (c, &v) in row.iter().enumerate() {
            logp[bar * LABELS.len() + c] = (v - peak) - sum.ln();
        }
    }
    let boundary_p: Vec<f32> = boundary.into_iter().map(sigmoid).collect();
    Ok(BarScores {
        label_logp: logp,
        boundary_p,
    })
}

/// Per-layer attention bias `[bar_layers, heads, bars, bars]`: the relative
/// distance table plus the melody/state similarity term (upstream
/// `SectionModel.encode`).
fn attention_bias(
    weights: &Weights<'_>,
    config: &ModelConfig,
    pooled: &[f32],
    bar_melody: &[f32],
    bars: usize,
) -> Result<Vec<f32>> {
    let width = config.width as usize;
    let heads = config.heads as usize;
    let relative = config.relative;
    let distance = section_tensor(
        weights,
        "distance",
        &[config.bar_layers as i64, config.heads, 2 * relative + 1],
    )?
    .as_f32();
    let similar = if config.similarity {
        section_tensor(
            weights,
            "similar",
            &[config.bar_layers as i64, config.heads, 2],
        )?
        .as_f32()
    } else {
        vec![]
    };
    let cosine = |rows: &[f32], dim: usize| -> Vec<f32> {
        let norms: Vec<f32> = rows
            .chunks_exact(dim)
            .map(|r| r.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12))
            .collect();
        let mut out = vec![0.0f32; bars * bars];
        for i in 0..bars {
            for j in 0..bars {
                let dot: f32 = rows[i * dim..][..dim]
                    .iter()
                    .zip(&rows[j * dim..][..dim])
                    .map(|(&a, &b)| a * b)
                    .sum();
                out[i * bars + j] = dot / (norms[i] * norms[j]);
            }
        }
        out
    };
    let melody_sim = cosine(bar_melody, 4 * SIXTEENTHS * 12);
    let state_rows: Vec<f32> = (0..bars)
        .flat_map(|b| pooled[b * width..][..width].iter().copied())
        .collect();
    let state_sim = cosine(&state_rows, width);
    let mut bias = vec![0.0f32; config.bar_layers * heads * bars * bars];
    for layer in 0..config.bar_layers {
        for head in 0..heads {
            let table = &distance[(layer * heads + head) * (2 * relative + 1) as usize..]
                [..(2 * relative + 1) as usize];
            let coeffs = if config.similarity {
                Some(&similar[(layer * heads + head) * 2..][..2])
            } else {
                None
            };
            // GGML bias layout is [bars(key), bars(query), heads]: dim0
            // (contiguous) is the key, dim1 the query.
            for query in 0..bars {
                for key in 0..bars {
                    let mut value = table[((key as i64 - query as i64).clamp(-relative, relative)
                        + relative) as usize];
                    if let Some(coeffs) = coeffs {
                        value += coeffs[0] * melody_sim[query * bars + key]
                            + coeffs[1] * state_sim[query * bars + key];
                    }
                    bias[((layer * heads + head) * bars + query) * bars + key] = value;
                }
            }
        }
    }
    Ok(bias)
}

unsafe fn conv(g: &mut Builder<'_>, x: Node, width: i64, frames: i64) -> Result<Node> {
    let ctx = g.ctx;
    let depth = g.tensor("depth.weight", &[width, 1, 9])?;
    let weight = g.input_type(&[9, 1, 1, width], depth.data(), depth.ggml_dtype());
    let bias = g.weight("depth.bias", &[width])?;
    let norm = g.norm(x, "norm", width)?;
    unsafe {
        let z = ggml_cont(ctx, ggml_transpose(ctx, norm));
        let z = ggml_reshape_4d(ctx, z, frames, 1, width, 1);
        let z = ggml_conv_2d_dw_direct(ctx, weight, z, 1, 1, 4, 0, 1, 1);
        let z = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_3d(ctx, z, frames, width, 1)));
        let z = ggml_add(ctx, z, bias);
        let z = g.linear(z, "point", width, width * 2)?;
        let z = g.linear(ggml_gelu_erf(ctx, z), "out", width * 2, width)?;
        Ok(ggml_add(ctx, x, z))
    }
}

unsafe fn attend(
    g: &mut Builder<'_>,
    x: Node,
    bias: Node,
    frames: i64,
    width: i64,
    heads: i64,
) -> Result<Node> {
    let ctx = g.ctx;
    unsafe {
        let norm = g.norm(x, "norm1", width)?;
        let packed = g.linear(norm, "qkv", width, 3 * width)?;
        let split = |offset: usize| {
            let m = ggml_view_2d(ctx, packed, width, frames, 12 * width as usize, offset);
            let m = ggml_reshape_3d(ctx, ggml_cont(ctx, m), width / heads, heads, frames);
            ggml_cont(ctx, ggml_permute(ctx, m, 0, 2, 1, 3))
        };
        let (q, k, v) = (split(0), split(4 * width as usize), split(8 * width as usize));
        let scores = ggml_add(
            ctx,
            ggml_scale(ctx, ggml_mul_mat(ctx, k, q), 0.125),
            bias,
        );
        let v = ggml_cont(ctx, ggml_transpose(ctx, v));
        let a = ggml_mul_mat(ctx, v, ggml_soft_max(ctx, scores));
        let a = ggml_cont(ctx, ggml_permute(ctx, a, 0, 2, 1, 3));
        let a = g.linear(ggml_reshape_2d(ctx, a, width, frames), "proj", width, width)?;
        let x = ggml_add(ctx, x, a);
        let h = g.norm(x, "norm2", width)?;
        let h = g.linear(h, "ff.0", width, 4 * width)?;
        let h = g.linear(ggml_gelu_erf(ctx, h), "ff.3", 4 * width, width)?;
        Ok(ggml_add(ctx, x, h))
    }
}

/// The likeliest phrases `(first bar, end bar, label)` (upstream `segments`:
/// semi-Markov Viterbi over the per-bar label log-probabilities and boundary
/// probabilities with the length/transition priors).
fn segments(
    label_logp: &[f32],
    boundary_p: &[f32],
    priors: &Priors,
    decoding: Decoding,
    bars: usize,
) -> Vec<(usize, usize, usize)> {
    let n = LABELS.len();
    let p: Vec<f64> = boundary_p
        .iter()
        .map(|&v| f64::from(v).clamp(1e-6, 1.0 - 1e-6))
        .collect();
    let mut start_score: Vec<f64> = p.iter().map(|&v| decoding.boundary_weight * v.ln()).collect();
    let inside: Vec<f64> = p
        .iter()
        .map(|&v| decoding.boundary_weight * (-v).ln_1p())
        .collect();
    start_score[0] = 0.0;
    let mut cum_label = vec![0.0f64; (bars + 1) * n];
    for b in 0..bars {
        for c in 0..n {
            cum_label[(b + 1) * n + c] =
                cum_label[b * n + c] + f64::from(label_logp[b * n + c]);
        }
    }
    let mut cum_inside = vec![0.0f64; bars + 1];
    for b in 0..bars {
        cum_inside[b + 1] = cum_inside[b] + inside[b];
    }
    let mut best = vec![f64::NEG_INFINITY; (bars + 1) * n];
    let mut back_len = vec![0usize; (bars + 1) * n];
    let mut back_prev = vec![0usize; (bars + 1) * n];
    for end in 1..=bars {
        for length in 1..=LONGEST.min(end) {
            let start = end - length;
            for label in 0..n {
                let score = cum_label[end * n + label] - cum_label[start * n + label]
                    + start_score[start]
                    + cum_inside[end]
                    - cum_inside[start + 1]
                    + decoding.length_weight * priors.length[label * (LONGEST + 1) + length];
                let (total, previous) = if start == 0 {
                    (
                        score + decoding.transition_weight * priors.first[label],
                        usize::MAX,
                    )
                } else {
                    let mut top = f64::NEG_INFINITY;
                    let mut arg = 0;
                    for prev in 0..n {
                        let value = best[start * n + prev]
                            + decoding.transition_weight
                                * priors.transition[prev * n + label];
                        if value > top {
                            top = value;
                            arg = prev;
                        }
                    }
                    (score + top, arg)
                };
                if total > best[end * n + label] {
                    best[end * n + label] = total;
                    back_len[end * n + label] = length;
                    back_prev[end * n + label] = previous;
                }
            }
        }
    }
    let mut label = (0..n)
        .max_by(|&a, &b| {
            (best[bars * n + a] + decoding.transition_weight * priors.last[a])
                .total_cmp(&(best[bars * n + b] + decoding.transition_weight * priors.last[b]))
        })
        .unwrap();
    let mut out = Vec::new();
    let mut end = bars;
    while end > 0 {
        let length = back_len[end * n + label];
        let previous = back_prev[end * n + label];
        out.push((end - length, end, label));
        end -= length;
        label = previous;
    }
    out.reverse();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_bar_takes_label_argmax() {
        let priors = Priors {
            first: vec![0.0; 8],
            transition: vec![0.0; 64],
            length: vec![0.0; 8 * 65],
            last: vec![0.0; 8],
        };
        let mut logp = vec![-10.0; 8];
        logp[4] = 0.0;
        let out = segments(
            &logp,
            &[0.5],
            &priors,
            Decoding {
                boundary_weight: 1.0,
                length_weight: 0.0,
                transition_weight: 0.0,
            },
            1,
        );
        assert_eq!(out, vec![(0, 1, 4)]);
    }

    #[test]
    fn boundaries_split_phrases() {
        let priors = Priors {
            first: vec![0.0; 8],
            transition: vec![0.0; 64],
            length: vec![0.0; 8 * 65],
            last: vec![0.0; 8],
        };
        // Two bars strongly label 2, two bars strongly label 4, with a hard
        // boundary on bar 2; the Viterbi must split there.
        let mut logp = vec![0.0; 4 * 8];
        for b in 0..2 {
            for c in 0..8 {
                logp[b * 8 + c] = if c == 2 { 0.0 } else { -10.0 };
            }
        }
        for b in 2..4 {
            for c in 0..8 {
                logp[b * 8 + c] = if c == 4 { 0.0 } else { -10.0 };
            }
        }
        let out = segments(
            &logp,
            &[0.99, 0.01, 0.99, 0.01],
            &priors,
            Decoding {
                boundary_weight: 1.0,
                length_weight: 0.0,
                transition_weight: 0.0,
            },
            4,
        );
        assert_eq!(out, vec![(0, 2, 2), (2, 4, 4)]);
    }

    #[test]
    fn decoding_defaults_match_upstream_segments() {
        // Upstream `segments(boundary_weight=1.0, length_weight=1.0,
        // transition_weight=1.0)`; the official v0.5.0 bundle.config
        // overrides all three explicitly to 8.0/1.0/0.0.
        let decoding = Decoding::default();
        assert_eq!(decoding.boundary_weight, 1.0);
        assert_eq!(decoding.length_weight, 1.0);
        assert_eq!(decoding.transition_weight, 1.0);
    }

    #[test]
    fn decoding_partial_keys_use_upstream_defaults() {
        let decoding: Decoding =
            serde_json::from_str(r#"{"boundary_weight": 8.0}"#).expect("partial decoding");
        assert_eq!(decoding.boundary_weight, 8.0);
        assert_eq!(decoding.length_weight, 1.0);
        assert_eq!(decoding.transition_weight, 1.0);
    }

    #[test]
    fn model_config_rejects_bad_hyperparameters() {
        let bad = ModelConfig {
            width: 0,
            heads: 4,
            beat_layers: 2,
            bar_layers: 4,
            relative: 64,
            similarity: true,
            melody: true,
        };
        assert!(bad.validate().is_err());
        let bad = ModelConfig {
            width: 10,
            heads: 4,
            beat_layers: 2,
            bar_layers: 4,
            relative: 64,
            similarity: true,
            melody: true,
        };
        assert!(bad.validate().is_err());
    }

    fn build_refined(
        heads: Option<serde_json::Value>,
        bundle_config: &str,
        safetensors_metadata: Option<&str>,
        tensors: Vec<(&str, Vec<u64>, Vec<f32>)>,
    ) -> Vec<u8> {
        use gguf_rs_lib::builder::GGUFBuilder;
        use gguf_rs_lib::format::MetadataValue;
        let mut builder = GGUFBuilder::new()
            .add_metadata("general.architecture", MetadataValue::String("sheetsage2".into()))
            .add_metadata(
                crate::weights::KEY_BUNDLE,
                MetadataValue::String("sheetsage2-refined".into()),
            )
            .add_metadata(
                crate::weights::KEY_FORMAT,
                MetadataValue::U32(crate::weights::BUNDLE_FORMAT_VERSION),
            )
            .add_metadata(crate::weights::KEY_CONFIG, MetadataValue::String(bundle_config.into()));
        if let Some(heads) = heads {
            builder = builder.add_metadata(
                crate::weights::KEY_HEADS,
                MetadataValue::String(heads.to_string()),
            );
        }
        if let Some(metadata) = safetensors_metadata {
            builder = builder.add_metadata(
                crate::weights::KEY_METADATA,
                MetadataValue::String(metadata.into()),
            );
        }
        for (name, dims, values) in tensors {
            builder = builder.add_f32_tensor(name, dims, values).expect("tensor");
        }
        let (bytes, _) = builder.build_to_bytes().expect("build");
        bytes
    }

    fn tiny_section_tensors(width: i64) -> Vec<(&'static str, Vec<u64>, Vec<f32>)> {
        // Full shape-plausible section tensors for a tiny config
        // (width 8, heads 2, beat_layers 1, bar_layers 1, relative 1).
        // GGUF dims are as stored (reverse of the logical `Weights::tensor`
        // shape); values are finite except upstream priors.length index 0.
        // Leaked strings are avoided by using owned names below via `to_string`
        // in the caller; this helper only covers the static-suffix cases.
        // For dynamic layer names the end-to-end test builds its own vec.
        let mut length = vec![0.0f32; 8 * 65];
        for label in 0..8 {
            length[label * 65] = f32::NEG_INFINITY;
            for v in length[label * 65 + 1..label * 65 + 65].iter_mut() {
                *v = -1.0;
            }
        }
        let w = width as usize;
        let mut out = vec![
            ("section.priors.first", vec![8], vec![-1.0; 8]),
            ("section.priors.transition", vec![8, 8], vec![-1.0; 64]),
            ("section.priors.length", vec![65, 8], length),
            ("section.priors.last", vec![8], vec![-1.0; 8]),
            ("section.label.weight", vec![width as u64, 8], vec![0.0; w * 8]),
            ("section.label.bias", vec![8], vec![0.0; 8]),
            ("section.boundary.weight", vec![width as u64, 1], vec![0.0; w]),
            ("section.boundary.bias", vec![1], vec![0.0; 1]),
            (
                "section.beat_position.weight",
                vec![width as u64, 16],
                vec![0.0; w * 16],
            ),
            (
                "section.bar_beats.weight",
                vec![width as u64, 17],
                vec![0.0; w * 17],
            ),
            ("section.distance", vec![3, 2, 1], vec![0.0; 6]),
            ("section.similar", vec![2, 2, 1], vec![0.0; 4]),
            ("section.melody.weight", vec![53, width as u64], vec![0.0; 53 * w]),
            ("section.melody.bias", vec![width as u64], vec![0.0; w]),
            ("section.norm.weight", vec![width as u64], vec![1.0; w]),
            ("section.norm.bias", vec![width as u64], vec![0.0; w]),
            (
                "section.song_position.weight",
                vec![8, width as u64],
                vec![0.0; 8 * w],
            ),
            ("section.song_position.bias", vec![width as u64], vec![0.0; w]),
        ];
        for group in 0..3 {
            let g0w = format!("section.states.{group}.0.weight");
            let g0b = format!("section.states.{group}.0.bias");
            let g1w = format!("section.states.{group}.1.weight");
            let g1b = format!("section.states.{group}.1.bias");
            // Static leak is acceptable only in tests; names are few.
            let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
            out.push((leak(g0w), vec![1024], vec![1.0; 1024]));
            out.push((leak(g0b), vec![1024], vec![0.0; 1024]));
            out.push((leak(g1w), vec![1024, width as u64], vec![0.0; 1024 * w]));
            out.push((leak(g1b), vec![width as u64], vec![0.0; w]));
        }
        for layer in 0..1 {
            let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
            out.push((
                leak(format!("section.beat_layers.{layer}.depth.weight")),
                vec![9, 1, width as u64],
                vec![0.0; 9 * w],
            ));
            out.push((
                leak(format!("section.beat_layers.{layer}.depth.bias")),
                vec![width as u64],
                vec![0.0; w],
            ));
            out.push((
                leak(format!("section.beat_layers.{layer}.norm.weight")),
                vec![width as u64],
                vec![1.0; w],
            ));
            out.push((
                leak(format!("section.beat_layers.{layer}.norm.bias")),
                vec![width as u64],
                vec![0.0; w],
            ));
            out.push((
                leak(format!("section.beat_layers.{layer}.point.weight")),
                vec![width as u64, (2 * width) as u64],
                vec![0.0; w * 2 * w],
            ));
            out.push((
                leak(format!("section.beat_layers.{layer}.point.bias")),
                vec![(2 * width) as u64],
                vec![0.0; 2 * w],
            ));
            out.push((
                leak(format!("section.beat_layers.{layer}.out.weight")),
                vec![(2 * width) as u64, width as u64],
                vec![0.0; 2 * w * w],
            ));
            out.push((
                leak(format!("section.beat_layers.{layer}.out.bias")),
                vec![width as u64],
                vec![0.0; w],
            ));
        }
        for layer in 0..1 {
            let leak = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
            for name in ["norm1", "norm2"] {
                out.push((
                    leak(format!("section.bar_layers.{layer}.{name}.weight")),
                    vec![width as u64],
                    vec![1.0; w],
                ));
                out.push((
                    leak(format!("section.bar_layers.{layer}.{name}.bias")),
                    vec![width as u64],
                    vec![0.0; w],
                ));
            }
            out.push((
                leak(format!("section.bar_layers.{layer}.qkv.weight")),
                vec![width as u64, (3 * width) as u64],
                vec![0.0; w * 3 * w],
            ));
            out.push((
                leak(format!("section.bar_layers.{layer}.qkv.bias")),
                vec![(3 * width) as u64],
                vec![0.0; 3 * w],
            ));
            out.push((
                leak(format!("section.bar_layers.{layer}.proj.weight")),
                vec![width as u64, width as u64],
                vec![0.0; w * w],
            ));
            out.push((
                leak(format!("section.bar_layers.{layer}.proj.bias")),
                vec![width as u64],
                vec![0.0; w],
            ));
            out.push((
                leak(format!("section.bar_layers.{layer}.ff.0.weight")),
                vec![width as u64, (4 * width) as u64],
                vec![0.0; w * 4 * w],
            ));
            out.push((
                leak(format!("section.bar_layers.{layer}.ff.0.bias")),
                vec![(4 * width) as u64],
                vec![0.0; 4 * w],
            ));
            out.push((
                leak(format!("section.bar_layers.{layer}.ff.3.weight")),
                vec![(4 * width) as u64, width as u64],
                vec![0.0; 4 * w * w],
            ));
            out.push((
                leak(format!("section.bar_layers.{layer}.ff.3.bias")),
                vec![width as u64],
                vec![0.0; w],
            ));
        }
        out
    }

    fn head_registry() -> serde_json::Value {
        let mut heads = serde_json::json!({});
        for name in ["beat", "melody", "harmony", "key", "section"] {
            heads[name] = serde_json::json!({
                "prefix": format!("{name}."),
                "source": format!("{name}.safetensors"),
            });
        }
        heads
    }

    #[test]
    fn capability_rejects_missing_heads_or_section_entry() {
        let bytes = build_refined(None, "{}", None, vec![]);
        let weights = crate::weights::Weights::parse(&bytes).expect("parse");
        assert!(SectionCapability::load(&weights).is_err());
        for name in ["beat", "melody", "harmony", "key", "section"] {
            let mut heads = head_registry();
            heads.as_object_mut().unwrap().remove(name);
            let bytes = build_refined(Some(heads), "{}", None, vec![]);
            let weights = crate::weights::Weights::parse(&bytes).expect("parse");
            let err = SectionCapability::load(&weights).expect_err("missing head");
            assert!(err.to_string().contains(&format!("sheetsage2.heads {name}")));
        }
    }

    #[test]
    fn capability_rejects_bad_prefix_and_source() {
        let mut heads = head_registry();
        heads["section"]["prefix"] = serde_json::json!("wrong.");
        let bytes = build_refined(Some(heads), "{}", None, vec![]);
        let weights = crate::weights::Weights::parse(&bytes).expect("parse");
        let err = SectionCapability::load(&weights).expect_err("bad prefix");
        assert!(err.to_string().contains("prefix"));
        let mut heads = head_registry();
        heads["section"]["source"] = serde_json::json!("dir/section.safetensors");
        let bytes = build_refined(Some(heads), "{}", None, vec![]);
        let weights = crate::weights::Weights::parse(&bytes).expect("parse");
        let err = SectionCapability::load(&weights).expect_err("bad source");
        assert!(err.to_string().contains("source"));
    }

    #[test]
    fn capability_rejects_missing_section_config() {
        let heads = head_registry();
        let bytes = build_refined(Some(heads), "{}", None, vec![]);
        let weights = crate::weights::Weights::parse(&bytes).expect("parse");
        let err = SectionCapability::load(&weights).expect_err("missing config");
        assert!(err.to_string().contains("section.config"));
    }

    #[test]
    fn capability_rejects_malformed_decoding() {
        let heads = head_registry();
        let section_config =
            r#"{"width": 8, "heads": 2, "beat_layers": 1, "bar_layers": 1, "relative": 1, "similarity": true, "melody": true}"#;
        let metadata = serde_json::json!({"section": {"config": section_config}}).to_string();
        // Wrong type for a decoding weight must be reported, not silently replaced.
        let bundle_config = r#"{"section_tracker": {"decoding": {"boundary_weight": "loud"}}}"#;
        let leaked: Vec<(&str, Vec<u64>, Vec<f32>)> = tiny_section_tensors(8);
        let bytes = build_refined(Some(heads), bundle_config, Some(&metadata), leaked);
        let weights = crate::weights::Weights::parse(&bytes).expect("parse");
        let err = SectionCapability::load(&weights).expect_err("bad decoding");
        assert!(err.to_string().contains("decoding"));
    }

    #[test]
    fn capability_rejects_missing_tensors() {
        let heads = head_registry();
        let section_config =
            r#"{"width": 8, "heads": 2, "beat_layers": 1, "bar_layers": 1, "relative": 1, "similarity": true, "melody": true}"#;
        let metadata = serde_json::json!({"section": {"config": section_config}}).to_string();
        let bundle_config = r#"{"section_tracker": {"decoding": {}}}"#;
        let bytes = build_refined(Some(heads), bundle_config, Some(&metadata), vec![]);
        let weights = crate::weights::Weights::parse(&bytes).expect("parse");
        let err = SectionCapability::load(&weights).expect_err("missing tensors");
        assert!(err.to_string().contains("priors.first"));
    }

    #[test]
    fn capability_conditional_tensors_follow_flags() {
        // `melody=false` must not require `melody.*`; `similarity=false`
        // must not require `similar`.
        let heads = head_registry();
        let section_config =
            r#"{"width": 8, "heads": 2, "beat_layers": 1, "bar_layers": 1, "relative": 1, "similarity": false, "melody": false}"#;
        let metadata = serde_json::json!({"section": {"config": section_config}}).to_string();
        let bundle_config = r#"{"section_tracker": {"decoding": {}}}"#;
        let mut tensors = tiny_section_tensors(8);
        tensors.retain(|(name, _, _)| {
            *name != "section.melody.weight"
                && *name != "section.melody.bias"
                && *name != "section.similar"
        });
        let bytes = build_refined(Some(heads), bundle_config, Some(&metadata), tensors);
        let weights = crate::weights::Weights::parse(&bytes).expect("parse");
        SectionCapability::load(&weights).expect("load");
    }

    #[test]
    fn tiny_section_end_to_end_runs_through_namespaced_graph() {
        // Regression for the unprefixed `distance`/`similar` lookup: builds
        // a complete tiny namespaced bundle, validates startup, then runs
        // real inference through beat/bar graphs including `attention_bias`.
        let heads = head_registry();
        let section_config =
            r#"{"width": 8, "heads": 2, "beat_layers": 1, "bar_layers": 1, "relative": 1, "similarity": true, "melody": true}"#;
        let metadata = serde_json::json!({"section": {"config": section_config}}).to_string();
        let bundle_config = r#"{"section_tracker": {"decoding": {"boundary_weight": 8.0, "length_weight": 1.0, "transition_weight": 0.0}}}"#;
        let tensors = tiny_section_tensors(8);
        let bytes = build_refined(Some(heads), bundle_config, Some(&metadata), tensors);
        let weights = crate::weights::Weights::parse(&bytes).expect("parse");
        let capability = SectionCapability::load(&weights).expect("startup validation");
        let frames = 50usize;
        let inputs = SectionInputs {
            states: vec![0.0; 3 * frames * STATE],
            layers: 3,
            frames,
            melody_logits: vec![0.0; frames * 128],
            beats: vec![0.0, 0.5, 1.0, 1.5],
            downbeats: vec![0.0, 1.0],
            duration: 2.0,
        };
        let sections = run(&weights, &inputs, capability.decoding(), 1).expect("run");
        assert!(!sections.is_empty());
        assert!(sections.iter().all(|s| s.end > s.start));
    }
}
