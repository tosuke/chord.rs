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
    let profiling = crate::timings::enabled();
    let batch_size = crop_batch_size()?;
    let audio = Audio::open(path)?;
    let (info, values, refined_elapsed) = std::thread::scope(|scope| -> Result<_> {
        let (send, recv) = std::sync::mpsc::sync_channel(2);
        let audio_ref = &audio;
        let worker = scope.spawn(move || -> std::result::Result<(), String> {
            let wave = audio_ref.stereo(RATE);
            produce(wave, batch_size, |batch| {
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
        "downbeats":info.downbeats,"bars":info.bars,"meters":info.meters,
        "keys":info.keys,"chords":decoded});
    println!("{result}");
    Ok(())
}

struct CropBatch {
    windows: Vec<(usize, usize, usize)>,
    frames: usize,
    spec: Vec<f32>,
}

type ProducerResult = std::result::Result<(), String>;

fn spawn_producer(
    produce: impl FnOnce() -> ProducerResult + Send + 'static,
) -> std::result::Result<std::thread::JoinHandle<ProducerResult>, String> {
    std::thread::Builder::new()
        .name("chord-crop-producer".into())
        .spawn(produce)
        .map_err(|error| format!("failed to start chord crop producer: {error}"))
}

/// Produces HCQT crops on a bounded CPU worker; GGML stays on the caller.
pub(crate) struct PrefetchedCrops {
    receiver: Option<std::sync::mpsc::Receiver<CropBatch>>,
    producer: Option<std::result::Result<std::thread::JoinHandle<ProducerResult>, String>>,
    prepared: std::collections::VecDeque<CropBatch>,
}

impl PrefetchedCrops {
    pub(crate) fn start(wave: [Vec<f32>; 2]) -> Self {
        let (send, receiver) = std::sync::mpsc::sync_channel(2);
        let producer = crop_batch_size()
            .map_err(|error| error.to_string())
            .and_then(|batch_size| {
                spawn_producer(move || {
                    produce(wave, batch_size, |batch| {
                        send.send(batch)
                            .map_err(|_| -> Box<dyn Error> { "chord batch receiver closed".into() })
                    })
                    .map_err(|error| error.to_string())
                })
            });
        Self {
            receiver: Some(receiver),
            producer: Some(producer),
            prepared: std::collections::VecDeque::new(),
        }
    }

    /// Prepare the first stem batch and, if CPU heads are still running, one
    /// more batch already available in the bounded producer queue.
    pub(crate) fn prepare_stems(
        &mut self,
        weights: &Weights<'_>,
        threads: i32,
        heads_ready: impl Fn() -> bool,
    ) -> Result<usize> {
        let mut stem_graph = None;
        let prepared = self.prepare_batches(heads_ready, |batch| {
            stem_batch(weights, threads, batch, &mut stem_graph)
        });
        drop(stem_graph);
        prepared
    }

    pub(crate) fn logits(
        mut self,
        weights: &Weights<'_>,
        info: &Annotations,
        threads: i32,
    ) -> Result<Vec<f32>> {
        let gpu = !self.prepared.is_empty()
            || std::env::var("TSUMUGI_GGML_DEVICE").is_ok_and(|device| device != "CPU");
        let mut out = Vec::new();
        let mut graph = None;
        let mut stem_graph = None;
        while let Some((mut batch, already_stemmed)) = self.next_logits_batch()? {
            if gpu && !already_stemmed {
                stem_batch(weights, threads, &mut batch, &mut stem_graph)?;
            }
            append(weights, batch, info, threads, &mut out, gpu, &mut graph)?;
        }
        Ok(out)
    }

    fn prepare_batches(
        &mut self,
        heads_ready: impl Fn() -> bool,
        mut prepare: impl FnMut(&mut CropBatch) -> Result<()>,
    ) -> Result<usize> {
        let mut count = 0;
        if self.prepared.is_empty() {
            if let Some(mut batch) = self.next_batch()? {
                prepare(&mut batch)?;
                self.prepared.push_back(batch);
                count += 1;
            }
        }
        if self.prepared.len() == 1 && !heads_ready() {
            if let Some(mut batch) = self.try_next_batch()? {
                prepare(&mut batch)?;
                self.prepared.push_back(batch);
                count += 1;
            }
        }
        Ok(count)
    }

    fn next_logits_batch(&mut self) -> Result<Option<(CropBatch, bool)>> {
        if let Some(batch) = self.prepared.pop_front() {
            return Ok(Some((batch, true)));
        }
        self.next_batch()
            .map(|batch| batch.map(|batch| (batch, false)))
    }

    fn next_batch(&mut self) -> Result<Option<CropBatch>> {
        let started = std::time::Instant::now();
        let received = self
            .receiver
            .as_ref()
            .ok_or("chord crop receiver unavailable")?
            .recv();
        match received {
            Ok(batch) => {
                crate::timings::sample("crop_wait", 0, 0, started.elapsed());
                Ok(Some(batch))
            }
            Err(_) => {
                self.join_producer()?;
                Ok(None)
            }
        }
    }

    fn try_next_batch(&mut self) -> Result<Option<CropBatch>> {
        let received = self
            .receiver
            .as_ref()
            .ok_or("chord crop receiver unavailable")?
            .try_recv();
        match received {
            Ok(batch) => Ok(Some(batch)),
            Err(std::sync::mpsc::TryRecvError::Empty) => Ok(None),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.join_producer()?;
                Ok(None)
            }
        }
    }

    fn join_producer(&mut self) -> Result<()> {
        match self.producer.take() {
            Some(Ok(producer)) => match producer.join() {
                Ok(Ok(())) => Ok(()),
                Ok(Err(message)) => Err(message.into()),
                Err(_) => Err("CQT producer panicked".into()),
            },
            Some(Err(message)) => Err(message.into()),
            None => Ok(()),
        }
    }
}

impl Drop for PrefetchedCrops {
    fn drop(&mut self) {
        // An early return can leave the producer blocked on a full queue.
        drop(self.receiver.take());
        if let Some(Ok(producer)) = self.producer.take() {
            let _ = producer.join();
        }
    }
}

pub fn logits(
    weights: &Weights<'_>,
    wave: [Vec<f32>; 2],
    info: &Annotations,
    threads: i32,
) -> Result<Vec<f32>> {
    PrefetchedCrops::start(wave).logits(weights, info, threads)
}

fn stem_batch(
    weights: &Weights<'_>,
    threads: i32,
    batch: &mut CropBatch,
    graph: &mut Option<chord_front::StemGraph>,
) -> Result<()> {
    let _progress = crate::progress::begin(crate::progress::Stage::Stem);
    let started = std::time::Instant::now();
    let shape = (batch.windows.len(), batch.frames);
    if graph
        .as_ref()
        .is_none_or(|current| current.shape() != shape)
    {
        drop(graph.take());
        *graph = Some(chord_front::StemGraph::new(
            weights, shape.0, shape.1, threads,
        )?);
    }
    let stem = graph
        .as_mut()
        .expect("stem graph")
        .compute(&f32_le_bytes(&batch.spec))?;
    crate::timings::sample(
        "stem",
        batch.frames,
        batch.windows.len(),
        started.elapsed(),
    );
    batch.spec = stem;
    Ok(())
}

fn crop_batch_size() -> Result<usize> {
    if let Some(value) = std::env::var_os("TSUMUGI_CHORD_BATCH_SIZE") {
        return parse_crop_batch_size(&value.to_string_lossy());
    }

    // The im2col path materializes a large workspace, so keep one crop in
    // each graph on this path and on CUDA.
    if chord_front::use_im2col()
        || std::env::var("TSUMUGI_GGML_DEVICE").is_ok_and(|name| name.starts_with("CUDA"))
    {
        Ok(1)
    } else {
        Ok(3)
    }
}

fn parse_crop_batch_size(value: &str) -> Result<usize> {
    value
        .parse::<std::num::NonZeroUsize>()
        .map(|size| size.get())
        .map_err(|_| "TSUMUGI_CHORD_BATCH_SIZE must be a positive integer".into())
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
    let _progress = stem.then(|| crate::progress::begin(crate::progress::Stage::Stack));
    let started = std::time::Instant::now();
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
    crate::timings::sample(
        if stem { "stack" } else { "fused" },
        batch.frames,
        batch.windows.len(),
        started.elapsed(),
    );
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

#[cfg(test)]
fn test_prefetched(
    produce: impl FnOnce(std::sync::mpsc::SyncSender<CropBatch>) -> ProducerResult + Send + 'static,
) -> PrefetchedCrops {
    let (send, receiver) = std::sync::mpsc::sync_channel(2);
    PrefetchedCrops {
        receiver: Some(receiver),
        producer: Some(spawn_producer(move || produce(send))),
        prepared: std::collections::VecDeque::new(),
    }
}

#[cfg(test)]
fn test_batch(id: usize) -> CropBatch {
    CropBatch {
        windows: vec![(id, 0, 0)],
        frames: id,
        spec: vec![id as f32],
    }
}

#[test]
fn chord_batch_size_override() {
    assert_eq!(parse_crop_batch_size("4").unwrap(), 4);
    for value in ["", "0", "-1", "1.5", "abc"] {
        assert!(parse_crop_batch_size(value).is_err());
    }
}

#[test]
fn producer_errors_are_returned_after_queued_batches() {
    let mut crops = test_prefetched(|send| {
        send.send(test_batch(1))
            .map_err(|_| "receiver closed".to_owned())?;
        Err("synthetic crop failure".to_owned())
    });
    assert!(crops.next_batch().unwrap().is_some());
    let error = match crops.next_batch() {
        Ok(_) => panic!("expected producer failure"),
        Err(error) => error,
    };
    assert_eq!(error.to_string(), "synthetic crop failure");
}

#[test]
fn producer_panics_are_returned_to_the_chord_consumer() {
    let mut crops = test_prefetched(|_| panic!("synthetic crop panic"));
    let error = match crops.next_batch() {
        Ok(_) => panic!("expected producer panic"),
        Err(error) => error,
    };
    assert_eq!(error.to_string(), "CQT producer panicked");
}

#[test]
fn drop_disconnects_before_joining_a_blocked_producer() {
    use std::time::Duration;

    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let dropper = std::thread::spawn(move || {
        let (full_tx, full_rx) = std::sync::mpsc::channel();
        let crops = test_prefetched(move |send| {
            for id in 1..=2 {
                send.send(test_batch(id))
                    .map_err(|_| "receiver closed".to_owned())?;
            }
            full_tx.send(()).unwrap();
            assert!(send.send(test_batch(3)).is_err());
            done_tx.send(()).unwrap();
            Ok(())
        });
        full_rx.recv().unwrap();
        drop(crops);
    });

    // Check that disconnect unblocks the sender before waiting on the join.
    done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    dropper.join().unwrap();
}

#[test]
fn prefetched_crops_is_send() {
    fn assert_send<T: Send>() {}
    assert_send::<PrefetchedCrops>();
}

#[test]
fn preparation_respects_readiness_bound_and_order() {
    use std::cell::Cell;
    use std::time::Duration;

    for heads_ready in [true, false] {
        let (queued_send, queued_receive) = std::sync::mpsc::channel();
        let mut crops = test_prefetched(move |send| {
            send.send(test_batch(1))
                .map_err(|_| "receiver closed".to_owned())?;
            send.send(test_batch(2))
                .map_err(|_| "receiver closed".to_owned())?;
            queued_send.send(()).unwrap();
            send.send(test_batch(3))
                .map_err(|_| "receiver closed".to_owned())?;
            Ok(())
        });
        queued_receive.recv_timeout(Duration::from_secs(2)).unwrap();

        let readiness_checks = Cell::new(0);
        let count = crops
            .prepare_batches(
                || {
                    readiness_checks.set(readiness_checks.get() + 1);
                    heads_ready
                },
                |batch| {
                    batch.spec.push(99.);
                    Ok(())
                },
            )
            .unwrap();
        let expected_prepared = if heads_ready { 1 } else { 2 };
        assert_eq!(count, expected_prepared);
        assert_eq!(readiness_checks.get(), 1);

        let mut observed = Vec::new();
        while let Some((batch, already_stemmed)) = crops.next_logits_batch().unwrap() {
            observed.push((batch.windows[0].0, already_stemmed, batch.spec.len()));
        }
        assert_eq!(
            observed,
            vec![
                (1, true, 2),
                (2, !heads_ready, if heads_ready { 1 } else { 2 }),
                (3, false, 1),
            ]
        );
    }
}

#[test]
fn preparation_does_not_wait_for_an_unavailable_second_batch() {
    use std::time::Duration;

    let (first_send, first_receive) = std::sync::mpsc::channel();
    let (release_send, release_receive) = std::sync::mpsc::channel();
    let mut crops = test_prefetched(move |send| {
        send.send(test_batch(1))
            .map_err(|_| "receiver closed".to_owned())?;
        first_send.send(()).unwrap();
        release_receive
            .recv_timeout(Duration::from_secs(5))
            .map_err(|_| "test producer released".to_owned())?;
        send.send(test_batch(2))
            .map_err(|_| "receiver closed".to_owned())?;
        Ok(())
    });
    first_receive.recv_timeout(Duration::from_secs(2)).unwrap();

    let count = crops.prepare_batches(|| false, |_| Ok(())).unwrap();
    assert_eq!(count, 1);
    release_send.send(()).unwrap();
    let mut observed = Vec::new();
    while let Some((batch, already_stemmed)) = crops.next_logits_batch().unwrap() {
        observed.push((batch.windows[0].0, already_stemmed));
    }
    assert_eq!(observed, vec![(1, true), (2, false)]);
}
