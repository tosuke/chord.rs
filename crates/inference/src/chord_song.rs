use crate::{
    audio::Audio,
    chord_decode::{Decoder, key_notes},
    chord_front, chord_stack,
    chords::{CLASSES, readout_node},
    ggml::{GGML_TYPE_F32, Runner},
    graph::{Builder, Node, f32_le_bytes, read, write_input},
    refined::annotations::{self, Annotations},
    weights::{Dtype, TensorView, Weights},
};
use std::{error::Error, fs, path::Path};
type Result<T> = std::result::Result<T, Box<dyn Error>>;
const RATE: usize = 25600;
const HOP: usize = 1024;
const WINDOW: usize = 750;
const CORE: usize = 500;

/// Distribution entry point: `tsumugi-chords.gguf` holds the config, decoder
/// and weights; `sheetsage2-refined.gguf` holds the config, encoder and all
/// heads. `wave` is stereo 25.6 kHz channel layout preserved by the caller
/// (`Audio::stereo(25600)`); the shared SheetSage encoder always uses mono
/// 24 kHz separately.
pub fn run(chords: &Path, refined: &Path, path: &Path, threads: i32) -> Result<()> {
    let file = fs::File::open(chords)?;
    // SAFETY: the bundle is read-only for the duration of this call.
    let map = unsafe { memmap2::Mmap::map(&file)? };
    let weights = Weights::parse(&map)?;
    weights.check_bundle("tsumugi-chords")?;
    let decoder = Decoder::from_bundle(&weights)?;
    run_with(&weights, &decoder, refined, path, threads)
}

fn run_with(
    weights: &Weights<'_>,
    decoder: &Decoder,
    refined: &Path,
    path: &Path,
    threads: i32,
) -> Result<()> {
    let started = std::time::Instant::now();
    let profiling = std::env::var_os("TSUMUGI_TIMINGS").is_some();
    let audio = Audio::open(path)?;
    let (info, values, refined_elapsed) = std::thread::scope(|scope| -> Result<_> {
        let (send, recv) = std::sync::mpsc::sync_channel(2);
        let audio_ref = &audio;
        let worker = scope.spawn(move || -> std::result::Result<(), String> {
            let wave = audio_ref.stereo(RATE);
            produce(wave, crop_batch_size(), |batch| {
                send.send(batch).map_err(|_| "HCQT receiver closed".into())
            })
            .map_err(|err| err.to_string())
        });
        let result = (|| -> Result<_> {
            let mono = audio.mono(24000);
            let encoded = annotations::encode(refined, &mono, threads)?;
            let mut logits = Vec::new();
            let mut graph = None;
            let (info, refined_elapsed) = if std::env::var("TSUMUGI_GGML_DEVICE")
                .is_ok_and(|d| d != "CPU")
            {
                let weights_ref = &weights;
                let stems = scope.spawn(move || -> std::result::Result<Vec<CropBatch>, String> {
                    let mut graph = None::<chord_front::StemGraph>;
                    recv.into_iter()
                        .map(|mut batch| {
                            let shape = (batch.windows.len(), batch.frames);
                            if graph.as_ref().is_none_or(|g| g.shape() != shape) {
                                drop(graph.take());
                                graph = Some(
                                    chord_front::StemGraph::new(
                                        weights_ref,
                                        shape.0,
                                        shape.1,
                                        threads,
                                    )
                                    .map_err(|err| err.to_string())?,
                                );
                            }
                            let stem = graph
                                .as_mut()
                                .unwrap()
                                .compute(&f32_le_bytes(&batch.spec))
                                .map_err(|err| err.to_string())?;
                            batch.spec = stem;
                            Ok(batch)
                        })
                        .collect()
                });
                let info = encoded.infer(refined, threads);
                let heads_ready = started.elapsed();
                let stems = stems.join().map_err(|_| "GPU CNN worker panicked")??;
                let info = info?;
                let time = started.elapsed();
                if profiling {
                    eprintln!(
                        "refined heads ready {:.3}s, joined CNN after {:.3}s",
                        heads_ready.as_secs_f64(),
                        (time - heads_ready).as_secs_f64(),
                    );
                }
                for batch in stems {
                    append(
                        weights,
                        batch,
                        &info,
                        threads,
                        &mut logits,
                        true,
                        &mut graph,
                    )?;
                }
                (info, time)
            } else {
                let info = encoded.infer(refined, threads)?;
                let time = started.elapsed();
                for batch in recv {
                    append(
                        weights,
                        batch,
                        &info,
                        threads,
                        &mut logits,
                        false,
                        &mut graph,
                    )?;
                }
                (info, time)
            };
            Ok((info, logits, refined_elapsed))
        })();
        let status = worker.join().map_err(|_| "HCQT worker panicked")?;
        let result = result?;
        status?;
        Ok(result)
    })?;
    let neural_elapsed = started.elapsed() - refined_elapsed;
    let decoded = decoder.run(&values, &info)?;
    if profiling {
        eprintln!(
            "refined {:.3}s, chord network {:.3}s, decode {:.3}s",
            refined_elapsed.as_secs_f64(),
            neural_elapsed.as_secs_f64(),
            (started.elapsed() - refined_elapsed - neural_elapsed).as_secs_f64()
        );
    }
    let result = serde_json::json!({"audio":path,"duration":info.duration,"beats":info.beats,
        "downbeats":info.downbeats,"keys":info.keys,"chords":decoded});
    println!("{result}");
    Ok(())
}

struct CropBatch {
    windows: Vec<(usize, usize, usize)>,
    frames: usize,
    spec: Vec<f32>,
}

pub fn logits(
    weights: &Weights<'_>,
    wave: [Vec<f32>; 2],
    info: &Annotations,
    threads: i32,
) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    let mut graph = None;
    produce(wave, crop_batch_size(), |batch| {
        append(weights, batch, info, threads, &mut out, false, &mut graph)
    })?;
    Ok(out)
}

fn crop_batch_size() -> usize {
    // The im2col path materializes a large workspace, so keep one crop in
    // each graph on this path and on CUDA.
    if chord_front::use_im2col()
        || std::env::var("TSUMUGI_GGML_DEVICE").is_ok_and(|name| name.starts_with("CUDA"))
    {
        1
    } else {
        3
    }
}

fn produce(
    mut wave: [Vec<f32>; 2],
    batch_size: usize,
    mut send: impl FnMut(CropBatch) -> Result<()>,
) -> Result<()> {
    let frames = wave[0].len() / HOP;
    for channel in &mut wave {
        channel.resize(channel.len().max(WINDOW * HOP), 0.);
    }
    let crops: Vec<_> = (0..frames)
        .step_by(CORE)
        .map(|a| {
            (
                a.saturating_sub(125).min(frames.saturating_sub(WINDOW)),
                a,
                (a + CORE).min(frames),
            )
        })
        .collect();
    for group in crops.chunks(batch_size) {
        let samples = WINDOW * HOP;
        let raw = f32_data(group.iter().flat_map(|&(lo, _, _)| {
            wave.iter()
                .flat_map(move |channel| channel[lo * HOP..lo * HOP + samples].iter().copied())
        }));
        let wave_view = TensorView::new(Dtype::F32, vec![group.len(), 2, samples], &raw)?;
        let (_, frames, spec) = chord_front::features(wave_view)?;
        send(CropBatch {
            windows: group.to_vec(),
            frames,
            spec,
        })?;
    }
    Ok(())
}

fn append(
    weights: &Weights<'_>,
    batch: CropBatch,
    info: &Annotations,
    threads: i32,
    out: &mut Vec<f32>,
    stem: bool,
    graph: &mut Option<ChordGraph>,
) -> Result<()> {
    let n = batch.windows.len();
    let beat = f32_data(
        batch
            .windows
            .iter()
            .flat_map(|&(lo, _, _)| beat_features(info, lo)),
    );
    let key = f32_data(
        batch
            .windows
            .iter()
            .flat_map(|&(lo, _, _)| key_features(info, lo)),
    );
    let beat = TensorView::new(Dtype::F32, vec![n, WINDOW, 11], &beat)?;
    let key = TensorView::new(Dtype::F32, vec![n, WINDOW, 25], &key)?;
    let shape = (n, batch.frames);
    if graph.as_ref().is_none_or(|g| g.shape != shape) {
        drop(graph.take());
        *graph = Some(ChordGraph::new(weights, n, batch.frames, threads, stem)?);
    }
    let crop = graph.as_mut().unwrap().compute(&batch.spec, beat, key)?;
    let stride = crop.len() / n;
    for (i, &(lo, a, b)) in batch.windows.iter().enumerate() {
        out.extend_from_slice(
            &crop[i * stride + (a - lo) * CLASSES..i * stride + (b - lo) * CLASSES],
        );
    }
    Ok(())
}

pub fn evaluate(
    weights: &Weights<'_>,
    wave: TensorView<'_>,
    beat: TensorView<'_>,
    key: TensorView<'_>,
    threads: i32,
) -> Result<Vec<f32>> {
    let (batch, frames, spec) = chord_front::features(wave)?;
    ChordGraph::new(weights, batch, frames, threads, false)?.compute(&spec, beat, key)
}

/// Library result path (no CLI subprocess): run the chord network over
/// stereo 25.6 kHz `wave` with already-decoded `info`, then decode with the
/// bundled decoder. Used by `api::Engine` after shared annotation inference.
pub fn infer_chords(
    weights: &Weights<'_>,
    info: &Annotations,
    wave: [Vec<f32>; 2],
    threads: i32,
) -> Result<Vec<crate::chord_decode::Chord>> {
    weights.check_bundle("tsumugi-chords")?;
    let values = logits(weights, wave, info, threads)?;
    decode_logits(weights, &values, info)
}

/// Library result path with a startup-validated decoder: same network as
/// [`infer_chords`], but the embedded decoder JSON is parsed once at
/// engine load instead of once per request.
pub fn infer_chords_with_decoder(
    decoder: &Decoder,
    weights: &Weights<'_>,
    info: &Annotations,
    wave: [Vec<f32>; 2],
    threads: i32,
) -> Result<Vec<crate::chord_decode::Chord>> {
    let values = logits(weights, wave, info, threads)?;
    decode_with_decoder(decoder, &values, info)
}

/// Decode raw chord logits with the decoder embedded in `weights`.
pub fn decode_logits(
    weights: &Weights<'_>,
    values: &[f32],
    info: &Annotations,
) -> Result<Vec<crate::chord_decode::Chord>> {
    let decoder = Decoder::from_bundle(weights)?;
    decode_with_decoder(&decoder, values, info)
}

/// Decode raw chord logits with a startup-validated decoder, avoiding a
/// per-request decoder reparse in the hot path.
pub fn decode_with_decoder(
    decoder: &Decoder,
    values: &[f32],
    info: &Annotations,
) -> Result<Vec<crate::chord_decode::Chord>> {
    decoder.run(values, info)
}

struct ChordGraph {
    runner: Runner,
    input: Node,
    beat: Node,
    key: Node,
    output: Node,
    shape: (usize, usize),
}

impl ChordGraph {
    fn new(
        weights: &Weights<'_>,
        batch: usize,
        frames: usize,
        threads: i32,
        stem: bool,
    ) -> Result<Self> {
        let runner = Runner::new(threads)?;
        let mut g = Builder::new(&runner, weights);
        let steps = frames.div_ceil(8);
        let shape = if stem {
            [78, steps as i64, 256, batch as i64]
        } else {
            chord_front::stem_input_dims(batch, frames)
        };
        let dtype = GGML_TYPE_F32;
        // Deliberately dynamic: all three slots hold request crops
        // (HCQT/stem bands, beat/key conditioning). No static transformed
        // weight lives in this constructor; stem/time/upsample shards are
        // constant-cached at their own callsites (`chord_front`, `chords`).
        let input = g.input_slot(&shape, dtype);
        let bands = if stem {
            input
        } else {
            chord_front::stem_layers(&mut g, input)?
        };
        let rows = (batch * steps) as i64;
        let beat = g.input_slot(&[44, rows], dtype);
        let key = g.input_slot(&[100, rows], dtype);
        let tokens = chord_front::tokens_node(&mut g, batch, steps, bands, beat, key)?;
        let queries = chord_stack::query_node(&mut g, tokens, batch as i64, steps as i64)?;
        let output = readout_node(&mut g, queries, rows)?;
        g.prepare(&runner, output)?;
        Ok(Self {
            runner,
            input,
            beat,
            key,
            output,
            shape: (batch, frames),
        })
    }

    fn compute(
        &mut self,
        input: &[f32],
        beat: TensorView<'_>,
        key: TensorView<'_>,
    ) -> Result<Vec<f32>> {
        let (batch, frames) = self.shape;
        let steps = frames.div_ceil(8);
        let beat = chord_front::conditioning_bytes(beat, batch, steps, 11)?;
        let key = chord_front::conditioning_bytes(key, batch, steps, 25)?;
        unsafe {
            write_input(self.input, &f32_le_bytes(input))?;
            write_input(self.beat, &beat)?;
            write_input(self.key, &key)?;
        }
        self.runner.compute()?;
        Ok(unsafe { read(self.output, batch * steps * 4 * CLASSES) })
    }
}

fn f32_data(input: impl Iterator<Item = f32>) -> Vec<u8> {
    input.flat_map(f32::to_le_bytes).collect()
}

fn beat_features(info: &Annotations, offset: usize) -> Vec<f32> {
    let mut values = vec![0.; WINDOW * 11];
    if info.beats.len() < 2 {
        return values;
    }
    let start = offset as f64 / 25.;
    for (col, marks) in [&info.beats, &info.downbeats].into_iter().enumerate() {
        for &mark in marks {
            let i = ((mark - start) * 25.).floor() as isize;
            if i >= 0 && (i as usize) < WINDOW {
                values[i as usize * 11 + col] = 1.;
            }
        }
        for (i, row) in values.as_chunks_mut::<11>().0.iter_mut().enumerate() {
            let t = start + (i as f64 + 0.5) / 25.;
            let index = marks.partition_point(|&m| m <= t);
            let previous = if index > 0 { t - marks[index - 1] } else { 8. };
            let next = marks.get(index).map_or(8., |m| m - t);
            if index > 0 && index < marks.len() {
                let phase = previous / (previous + next) * 2. * std::f64::consts::PI;
                row[2 + 2 * col] = phase.sin() as f32;
                row[3 + 2 * col] = phase.cos() as f32;
            }
            row[6 + 2 * col] = (previous.clamp(0., 8.).ln_1p() / 9_f64.ln()) as f32;
            row[7 + 2 * col] = (next.clamp(0., 8.).ln_1p() / 9_f64.ln()) as f32;
            row[10] = 1.;
        }
    }
    values
}

fn key_features(info: &Annotations, offset: usize) -> Vec<f32> {
    let mut values = vec![0.; WINDOW * 25];
    for k in &info.keys {
        let (root, parent) = key_notes(&k.key);
        let index = match k.key.split_once(':').map(|(_, m)| m) {
            Some("minor") => root + 12,
            Some("phrygian_dominant") => root,
            _ => parent,
        };
        for (i, row) in values.as_chunks_mut::<25>().0.iter_mut().enumerate() {
            let t = offset as f64 / 25. + (i as f64 + 0.5) / 25.;
            if k.start <= t && t < k.end {
                row[index] = 1.;
                row[24] = 1.;
            }
        }
    }
    values
}
