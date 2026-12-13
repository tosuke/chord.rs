use crate::refined::encoder;
use crate::weights::{Dtype, TensorView};
use crate::weights::Weights;
use crate::{
    ggml::*,
    graph::{Builder, Node, f32_le_bytes},
};
use serde::Deserialize;
use std::{borrow::Cow, error::Error, fs::File, mem::size_of, path::Path};

const WIDTH: i64 = 1024;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Deserialize, serde::Serialize, Clone, Debug)]
pub struct Genre {
    pub id: u32,
    pub name: String,
}

#[derive(Deserialize, Clone, Debug)]
pub struct Config {
    pub layers: Vec<usize>,
    pub d: i64,
    pub heads: i64,
    pub members: usize,
    pub genres: Vec<Genre>,
}

pub struct GenreGraph {
    runner: Runner,
    output: Node,
    genre_count: usize,
}

fn build_heads(
    graph: &mut Builder<'_>,
    cfg: &Config,
    layers: &[Node],
    seconds: i64,
    count: i64,
) -> Result<Node> {
    if cfg.d != 256 || cfg.heads != 4 || cfg.members != 6 || layers.len() != 4 || count != 137 {
        return Err("unsupported Tsumugi-Genres model architecture".into());
    }
    let mut sum = None;
    for member in 0..cfg.members {
        graph.prefix = format!("member{member}.");
        let score = graph.head(cfg, layers, seconds, count)?;
        // SAFETY: All member outputs have the same shape and graph context.
        sum = Some(sum.map_or(score, |prev| unsafe { ggml_add(graph.ctx, prev, score) }));
    }
    let output = unsafe { ggml_scale(graph.ctx, sum.unwrap(), 1.0 / cfg.members as f32) };
    Ok(output)
}

impl GenreGraph {
    pub fn from_window(
        config: &Config,
        weights: &Weights<'_>,
        encoder: &Path,
        wave: &[f32],
        threads: i32,
    ) -> Result<Self> {
        let map = unsafe { memmap2::Mmap::map(&File::open(encoder)?)? };
        let encoder_weights = Weights::parse(&map)?;
        let runner = Runner::new(threads)?;
        let mut g = Builder::new(&runner, &encoder_weights);
        let (states, frames) = encoder::build_window(&mut g, wave, &config.layers, threads)?;
        let seconds = (frames + 24) / 25;
        let padding = (seconds * 25 - frames) as i32;
        let mut scale = vec![1.0_f32; seconds as usize];
        scale[seconds as usize - 1] = 25.0 / (25 - padding) as f32;
        let scale = g.input(&[1, seconds], f32_le_bytes(&scale));
        let layers: Vec<_> = states
            .into_iter()
            .map(|x| unsafe {
                let x = if padding == 0 {
                    x
                } else {
                    ggml_pad(g.ctx, x, 0, padding, 0, 0)
                };
                let x = ggml_pool_2d(g.ctx, x, GGML_OP_POOL_AVG, 1, 25, 1, 25, 0.0, 0.0);
                let x = ggml_mul(g.ctx, x, scale);
                let x = ggml_cast(g.ctx, x, GGML_TYPE_F16);
                ggml_cast(g.ctx, x, GGML_TYPE_F32)
            })
            .collect();
        g.set_weights(weights);
        let result = build_heads(&mut g, config, &layers, seconds, config.genres.len() as i64)?;
        g.prepare(&runner, result)?;
        Ok(Self {
            runner,
            output: result,
            genre_count: config.genres.len(),
        })
    }

    pub fn new(
        cfg: &Config,
        weights: &Weights<'_>,
        features: TensorView<'_>,
        threads: i32,
    ) -> Result<Self> {
        // This is the architecture of the published 0.2.0 checkpoint.
        if cfg.d != 256
            || cfg.heads != 4
            || cfg.members != 6
            || cfg.layers.len() != 4
            || cfg.genres.len() != 137
        {
            return Err("unsupported Tsumugi-Genres model architecture".into());
        }
        let [layers, seconds, width] = features.shape() else {
            return Err("features must have shape [layers, seconds, 1024]".into());
        };
        if *layers != cfg.layers.len()
            || *seconds == 0
            || *width != WIDTH as usize
            || features.dtype() != Dtype::F32
        {
            return Err("expected nonempty F32 features with shape [4, seconds, 1024]".into());
        }
        let runner = Runner::new(threads)?;
        let mut graph = Builder::new(&runner, weights);
        let seconds = i64::try_from(*seconds)?;
        let count = i64::try_from(cfg.genres.len())?;
        let x = graph.input(&[WIDTH, seconds, *layers as i64], features.data());
        let row_bytes = WIDTH as usize * size_of::<f32>();
        // SAFETY: Each layer is a contiguous [seconds, width] subspan of x.
        let layers: Vec<Node> = (0..*layers)
            .map(|layer| unsafe {
                ggml_view_2d(
                    graph.ctx,
                    x,
                    WIDTH,
                    seconds,
                    row_bytes,
                    row_bytes * seconds as usize * layer,
                )
            })
            .collect();

        let output = build_heads(&mut graph, cfg, &layers, seconds, count)?;
        graph.prepare(&runner, output)?;
        Ok(Self {
            runner,
            output,
            genre_count: count as usize,
        })
    }

    pub fn compute(&mut self) -> Result<()> {
        self.runner.compute()?;
        Ok(())
    }

    pub fn scores(&self) -> Vec<f32> {
        unsafe { crate::graph::read(self.output, self.genre_count) }
    }
}

impl Builder<'_> {
    fn project(
        &mut self,
        x: Node,
        index: usize,
        width: i64,
        heads: i64,
        length: i64,
    ) -> Result<Node> {
        let packed = self.tensor("attn.in_proj_weight", &[3 * width, width])?;
        let bias_view = self.tensor("attn.in_proj_bias", &[3 * width])?;
        // Static split-projection shards: each q/k/v slice borrows its byte
        // range from the packed GGUF tensor. The explicit `#index` part keeps
        // the three shards distinct under the same source identity; no
        // transpose, so the cached closures borrow without allocating.
        let weight_name = format!(
            "{}{}attn.in_proj_weight#{index}",
            self.namespace, self.prefix
        );
        let bias_name = format!(
            "{}{}attn.in_proj_bias#{index}",
            self.namespace, self.prefix
        );
        let w_elem = packed.dtype().bytes();
        let b_elem = bias_view.dtype().bytes();
        let packed_w = packed.data();
        let packed_b = bias_view.data();
        let w_range = proj_shard_range(index, (width * width) as usize, w_elem);
        let b_range = proj_shard_range(index, width as usize, b_elem);
        let w_dims = [width, width];
        let b_dims = [width];
        let w = self.constant_weight(&packed, &weight_name, &w_dims, move || {
            Cow::Borrowed(&packed_w[w_range])
        })?;
        let b = self.constant_weight(&bias_view, &bias_name, &b_dims, move || {
            Cow::Borrowed(&packed_b[b_range])
        })?;
        unsafe {
            let p = ggml_add(self.ctx, ggml_mul_mat(self.ctx, w, x), b);
            let heads = ggml_reshape_3d(self.ctx, p, width / heads, heads, length);
            Ok(ggml_permute(self.ctx, heads, 0, 2, 1, 3))
        }
    }

    fn head(&mut self, cfg: &Config, layers: &[Node], seconds: i64, count: i64) -> Result<Node> {
        let ctx = self.ctx;
        let d = cfg.d;
        let logits: Vec<f32> = self.tensor("mix", &[layers.len() as i64])?.as_f32();
        let weights = crate::numerics::softmax(&logits);
        // SAFETY: Nodes are same-context and all per-layer features have identical dimensions.
        unsafe {
            let mixed = layers
                .iter()
                .zip(weights)
                .map(|(&layer, weight)| ggml_scale(ctx, layer, weight))
                .reduce(|a, b| ggml_add(ctx, a, b))
                .unwrap();
            let normalized = self.norm(mixed, "inp.0", WIDTH)?;
            let h = self.linear(normalized, "inp.1", WIDTH, d)?;
            let queries = self.weight_f32("queries", &[d, count])?;
            let q = self.project(queries, 0, d, cfg.heads, count)?;
            let k = self.project(h, 1, d, cfg.heads, seconds)?;
            let v = self.project(h, 2, d, cfg.heads, seconds)?;
            let scale = ((d / cfg.heads) as f32).sqrt().recip();
            let a = self.attention(
                q,
                k,
                v,
                crate::graph::AttentionShape {
                    width: d / cfg.heads,
                    heads: cfg.heads,
                    queries: count,
                    scale,
                },
            );
            let a = ggml_reshape_2d(ctx, a, d, count);
            let a = self.linear(a, "attn.out_proj", d, d)?;
            let e = self.norm(ggml_add(ctx, queries, a), "norm1", d)?;
            let hidden = self.linear(e, "ffn.0", d, 2 * d)?;
            let ffn = self.linear(ggml_gelu_erf(ctx, hidden), "ffn.3", 2 * d, d)?;
            let e = self.norm(ggml_add(ctx, e, ffn), "norm2", d)?;
            let cls = self.weight_f32("cls_weight", &[d, count])?;
            let bias = self.weight("cls_bias", &[count])?;
            let sums = ggml_sum_rows(ctx, ggml_mul(ctx, e, cls));
            let sums = ggml_reshape_2d(ctx, sums, count, 1);
            Ok(ggml_sigmoid(ctx, ggml_add(ctx, sums, bias)))
        }
    }
}

/// Reusable library helpers for the server path. All pooling matches the
/// CLI `genres-wav` numerics (per-channel mean with FP16 rounding), so
/// whole-song and per-segment scores agree with the published head.
/// `states` are the encoder subset in `config.layers` order, each
/// `[frames, 1024]` row-major F32.
///
/// The section integrator scores each segment by calling
/// [`scores_for_range`] with literal section boundaries; the returned 137
/// scores preserve the upstream label order and no heuristic segmentation
/// is performed here.
///
/// Mean-pool encoder frames in `[start_frame, end_frame)` per layer.
/// Returns `[layers, 1024]` row-major F32 with the CLI FP16 rounding.
/// Takes borrowed layer slices so the server can score a subset of one
/// shared encoder pass without cloning whole layers.
pub fn pooled_features_for_range(
    states: &[&[f32]],
    start_frame: usize,
    end_frame: usize,
) -> Result<Vec<f32>> {
    if states.is_empty() {
        return Err("expected nonempty genre states".into());
    }
    let frames = states[0].len() / encoder::WIDTH;
    if start_frame >= end_frame || end_frame > frames {
        return Err("invalid genre segment frame range".into());
    }
    if states.iter().any(|s| s.len() != states[0].len()) {
        return Err("mismatched genre state lengths".into());
    }
    let mut out = Vec::with_capacity(states.len() * encoder::WIDTH);
    for layer in states {
        for channel in 0..encoder::WIDTH {
            let mut sum = 0.0_f32;
            for frame in start_frame..end_frame {
                sum += layer[frame * encoder::WIDTH + channel];
            }
            let mean = sum / (end_frame - start_frame) as f32;
            out.push(half::f16::from_f32(mean).to_f32());
        }
    }
    Ok(out)
}

/// Whole-song per-second features matching `genres-wav`.
/// Returns `(seconds, bytes)` where bytes are LE F32 with shape
/// `[layers, seconds, 1024]` in layer-major order. Borrowed slices: see
/// [`pooled_features_for_range`].
pub fn per_second_feature_bytes(states: &[&[f32]]) -> Result<(usize, Vec<u8>)> {
    if states.is_empty() {
        return Err("expected nonempty genre states".into());
    }
    let frames = states[0].len() / encoder::WIDTH;
    if states.iter().any(|s| s.len() != states[0].len()) {
        return Err("mismatched genre state lengths".into());
    }
    // 25 encoder fps pooled to 1 feature per second.
    let seconds = frames.div_ceil(25);
    let mut data = Vec::with_capacity(states.len() * seconds * encoder::WIDTH * 4);
    for layer in states {
        for second in layer.chunks(25 * encoder::WIDTH) {
            let frames = second.len() / encoder::WIDTH;
            for channel in 0..encoder::WIDTH {
                let sum: f32 = second
                    .as_chunks::<{ encoder::WIDTH }>()
                    .0
                    .iter()
                    .map(|row| row[channel])
                    .sum();
                let mean = half::f16::from_f32(sum / frames as f32).to_f32();
                data.extend(mean.to_le_bytes());
            }
        }
    }
    Ok((seconds, data))
}

/// Score whole-song states; returns all genre probabilities in upstream
/// label order.
pub fn scores_from_states(
    config: &Config,
    weights: &Weights<'_>,
    states: &[&[f32]],
    threads: i32,
) -> Result<Vec<f32>> {
    let (seconds, data) = per_second_feature_bytes(states)?;
    let features = TensorView::new(
        Dtype::F32,
        vec![states.len(), seconds, encoder::WIDTH],
        &data,
    )?;
    scores_from_features(config, weights, features, threads)
}

/// Score one encoder frame range as a single segment (`seconds = 1`).
/// Used by the section integrator to reuse shared encoder features while
/// retaining literal section boundaries and all 137 scores.
pub fn scores_for_range(
    config: &Config,
    weights: &Weights<'_>,
    states: &[&[f32]],
    start_frame: usize,
    end_frame: usize,
    threads: i32,
) -> Result<Vec<f32>> {
    let pooled = pooled_features_for_range(states, start_frame, end_frame)?;
    let bytes: Vec<u8> = pooled.iter().flat_map(|v| v.to_le_bytes()).collect();
    let features = TensorView::new(Dtype::F32, vec![states.len(), 1, encoder::WIDTH], &bytes)?;
    scores_from_features(config, weights, features, threads)
}

/// Pure byte-range helper for the static q/k/v split shards: shard `index`
/// covers `count` elements of `elem` bytes each. Called to build the
/// `constant_weight` cache-miss borrow; unit-tested below.
fn proj_shard_range(index: usize, count: usize, elem: usize) -> std::ops::Range<usize> {
    index * count * elem..(index + 1) * count * elem
}

/// Score pre-pooled `[layers, seconds, 1024]` F32 features.
pub fn scores_from_features(
    config: &Config,
    weights: &Weights<'_>,
    features: TensorView<'_>,
    threads: i32,
) -> Result<Vec<f32>> {
    let mut graph = GenreGraph::new(config, weights, features, threads)?;
    graph.compute()?;
    Ok(graph.scores())
}

#[cfg(test)]
mod tests {
    use super::proj_shard_range;

    #[test]
    fn proj_shards_partition_without_overlap() {
        // Three q/k/v shards of `count` F32 elements each tile the packed
        // tensor exactly; the explicit `#index` cache names match these ranges.
        let count = 4usize;
        let ranges: Vec<_> = (0..3).map(|i| proj_shard_range(i, count, 4)).collect();
        assert_eq!(ranges, vec![0..16, 16..32, 32..48]);
        assert_eq!(ranges[0].start, 0);
        assert_eq!(ranges[2].end, 3 * count * 4);
    }
}
