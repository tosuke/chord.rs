//! Server library contract for `crates/server`.
//!
//! All inference lives here so the HTTP layer stays thin: the binary shares
//! one encoder pass across analyses and returns independent successful
//! branches with per-analysis errors.
//!
//! Channel layout is preserved by the caller: mono 24 kHz feeds the shared
//! SheetSage encoder while Chords uses its own stereo 25.6 kHz frontend.
//! Only supplied models are used; nothing here shells out to a CLI.
//!
//! The unified `sheetsage2-refined.gguf` bundle carries the encoder plus the
//! beat/melody/harmony/key heads and the embedded section head
//! (`section.*`). Beat/downbeat times plus raw 128/frame melody logits come
//! from the shared refined encoding (no Chords or key/harmony required),
//! phrase boundaries/labels are kept literally with no merging of repeated
//! labels, and each preserved interval is scored with the shared genres head
//! (all 137 scores).

use crate::{
    audio::Audio,
    chord_decode, chord_song, genres,
    refined::{
        annotations::{self, Annotations},
        beat_decode, encoder,
        section::{self, SectionCapability},
    },
    weights::{Index, Weights},
    worker::InferenceWorker,
    timings::Timings,
};
use std::{collections::BTreeMap, error::Error, path::PathBuf, sync::Arc, time::Instant};
use crate::ggml::resident::ResidentStats;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

mod wire;

/// Schema version recorded in every [`Report`].
pub const SCHEMA_VERSION: u32 = 2;

/// Stable analysis names used as [`Report`] map keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Analysis {
    Genres,
    Chords,
    SectionGenres,
}

impl Analysis {
    /// Stable wire name for results/errors maps.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Genres => "genres",
            Self::Chords => "chords",
            Self::SectionGenres => "section_genres",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        match name {
            "genres" => Some(Self::Genres),
            "chords" => Some(Self::Chords),
            "section_genres" => Some(Self::SectionGenres),
            _ => None,
        }
    }
}

/// Model bundle paths. The unified `sheetsage2-refined.gguf` bundle carries
/// the encoder and the beat, melody, harmony, key and section heads.
#[derive(Debug, Clone)]
pub struct ModelPaths {
    pub refined: PathBuf,
    pub genres: PathBuf,
    pub chords: PathBuf,
}

/// Loaded inference engine.
///
/// Bundles are mmap'd read-only for the engine lifetime and each header is
/// parsed exactly once here into an owned [`Index`]; requests only borrow
/// those directories with the still-mapped bytes, never re-parse. The
/// genres config, chords decoder and embedded section capability are parsed
/// here too, so a corrupt asset fails fast at load. All stored state is
/// read-only, and `Mmap` plus `Index` are `Send + Sync`, so the engine
/// shares freely across HTTP worker threads with no manual impls.
/// GPU stages run on one dedicated thread owning the resident runtime.
/// The weight cache survives across stages and requests. [`Engine::prepare`] stays GGML-free
/// and callable concurrently from any thread.
///
/// Field order is load-bearing: `worker` (owning the resident runtime)
/// drops before the mappings that back cache keys. `shared` holds every
/// bundle and parsed payload behind one `Arc` so inference jobs moved to
/// the dedicated thread own a `'static` reference without borrowing
/// `&self` across threads; there is no back-reference from the worker to
/// the engine, so no ownership cycle.
pub struct Engine {
    worker: InferenceWorker,
    gpu: bool,
    shared: std::sync::Arc<EngineShared>,
}

/// Immutable bundle mappings, once-parsed directories and validated
/// payloads shared by all requests. Never touches the worker; safe to use
/// from any thread concurrently with in-flight inference.
struct EngineShared {
    threads: i32,
    refined: memmap2::Mmap,
    genres: memmap2::Mmap,
    chords: memmap2::Mmap,
    refined_index: Index,
    genres_index: Index,
    chords_index: Index,
    genres_config: genres::Config,
    chords_decoder: chord_decode::Decoder,
    section: SectionCapability,
    provenance: BTreeMap<String, String>,
}

/// Serializable analysis report with independent per-analysis branches.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Report {
    pub schema_version: u32,
    pub duration_seconds: f64,
    pub provenance: BTreeMap<String, String>,
    /// Shared catalog in model order: every genre `scores[i]` belongs to `genre_tags[i]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub genre_tags: Vec<genres::Genre>,
    pub results: BTreeMap<String, serde_json::Value>,
    pub errors: BTreeMap<String, String>,
}

/// Owned CPU-prepared waveforms for one request.
///
/// Built once via [`Engine::prepare`] or [`Preparer::prepare`] so the server
/// can drop the raw [`Audio`] as soon as preparation returns: every
/// downstream stage borrows or takes ownership of these resampled buffers
/// and never touches the original interleaved PCM. No GGML work and no log-mel or HCQT state is
/// stored here, only the CPU resampling both branches need (mono 24 kHz
/// for the shared encoder, stereo 25.6 kHz for Chords when requested).
///
/// `None` means the selection needs no such buffer. It can also cross a trusted same-binary pipe
/// through [`PreparedAnalysis::write_to`] and [`PreparedAnalysis::read_from`];
/// the fields stay private so callers treat it as opaque.
///
/// All stored buffers are owned `Vec`s, so the value is `Send` and crosses
/// `spawn_blocking` boundaries with the engine (see `engine_is_send_sync`
/// and `prepared_is_send` tests).
pub struct PreparedAnalysis {
    want_genres: bool,
    want_chords: bool,
    want_sections: bool,
    duration_seconds: f64,
    mono_24k: Option<Vec<f32>>,
    stereo_25k6: Option<[Vec<f32>; 2]>,
}

/// Stateless CPU-only request preparer.
#[derive(Clone, Copy, Debug)]
pub struct Preparer;

impl Preparer {
    /// Decode-independent preparation: resample only the lanes needed by
    /// this request and preserve the original duration for the report.
    pub fn prepare(&self, audio: &Audio, requested: &[Analysis]) -> PreparedAnalysis {
        let duration_seconds = audio.duration_seconds();
        let want_genres = requested.contains(&Analysis::Genres);
        let want_chords = requested.contains(&Analysis::Chords);
        let want_sections = requested.contains(&Analysis::SectionGenres);

        if !needs_encode(want_genres, want_chords, want_sections) {
            return PreparedAnalysis {
                want_genres,
                want_chords,
                want_sections,
                duration_seconds,
                mono_24k: None,
                stereo_25k6: None,
            };
        }

        let mono_24k = Some(audio.mono(encoder::RATE));
        let stereo_25k6 = want_chords.then(|| audio.stereo(25600));
        PreparedAnalysis {
            want_genres,
            want_chords,
            want_sections,
            duration_seconds,
            mono_24k,
            stereo_25k6,
        }
    }
}

impl Engine {
    /// Load and validate bundles. Mmaps are read-only for the engine
    /// lifetime and each header is parsed exactly once here into an owned
    /// [`Index`]; requests only borrow those directories with the
    /// still-mapped bytes. The genres config, chords decoder and embedded
    /// section capability are parsed here so corrupt assets fail fast
    /// instead of at first request (or, worse, per request in the hot
    /// path). The resident [`crate::ggml::InferenceRuntime`] is
    /// constructed on the dedicated inference thread (startup handshake),
    /// validating the configured device (`CPU` included) the same way
    /// per-graph runners do.
    pub fn load(paths: ModelPaths, threads: i32) -> std::result::Result<Self, Box<dyn Error>> {
        if threads < 1 {
            return Err("threads must be positive".into());
        }
        // SAFETY: bundles are treated as read-only for the engine lifetime.
        let refined = unsafe { memmap2::Mmap::map(&std::fs::File::open(&paths.refined)?)? };
        let genres_map = unsafe { memmap2::Mmap::map(&std::fs::File::open(&paths.genres)?)? };
        let chords_map = unsafe { memmap2::Mmap::map(&std::fs::File::open(&paths.chords)?)? };

        // Once-parsed immutable directories: every request borrows these
        // with the mappings above, never re-parses the headers.
        let refined_index = Index::parse(&refined)?;
        let genres_index = Index::parse(&genres_map)?;
        let chords_index = Index::parse(&chords_map)?;

        let refined_weights = Weights::from_index(&refined_index, &refined);
        refined_weights.check_bundle("sheetsage2-refined")?;
        let _: serde_json::Value = serde_json::from_str(&refined_weights.bundle_config()?)
            .map_err(|e| format!("invalid sheetsage2-refined bundle.config: {e}"))?;

        let genres_weights = Weights::from_index(&genres_index, &genres_map);
        genres_weights.check_bundle("tsumugi-genres")?;
        let genres_config: genres::Config = serde_json::from_str(&genres_weights.bundle_config()?)
            .map_err(|e| format!("invalid tsumugi-genres bundle.config: {e}"))?;
        if genres_config.genres.len() != 137
            || genres_config.layers.len() != 4
            || genres_config.layers.iter().any(|&l| l > 24)
        {
            return Err("unsupported Tsumugi-Genres model architecture".into());
        }

        let chords_weights = Weights::from_index(&chords_index, &chords_map);
        chords_weights.check_bundle("tsumugi-chords")?;
        // Parsed once here; requests reuse it via `decode_with_decoder`.
        let chords_decoder = chord_decode::Decoder::from_bundle(&chords_weights)?;

        let section = SectionCapability::load(&refined_weights)?;

        let mut provenance = BTreeMap::new();
        collect_provenance(&mut provenance, "refined", &refined_weights);
        collect_provenance(&mut provenance, "genres", &genres_weights);
        collect_provenance(&mut provenance, "chords", &chords_weights);
                provenance.insert(
            "refined_section_source".into(),
            section.source().to_string(),
        );
        let decoding = section.decoding();
        provenance.insert(
            "refined_section_boundary_weight".into(),
            decoding.boundary_weight.to_string(),
        );
        provenance.insert(
            "refined_section_length_weight".into(),
            decoding.length_weight.to_string(),
        );
        provenance.insert(
            "refined_section_transition_weight".into(),
            decoding.transition_weight.to_string(),
        );

        // Resident runtime on its dedicated thread; validates the device
        // normally so an unavailable backend fails load, not first request.
        let worker = InferenceWorker::spawn(threads)?;

        let gpu = worker.run(|runtime| runtime.device() != "CPU")?;
        Ok(Self {
            worker,
            gpu,
            shared: std::sync::Arc::new(EngineShared {
                threads,
                refined,
                genres: genres_map,
                chords: chords_map,
                refined_index,
                genres_index,
                chords_index,
                genres_config,
                chords_decoder,
                section,
                provenance,
            }),
        })
    }

    /// Run the requested analyses, sharing one encoder pass and at most one
    /// beat+melody pass across the selection. Each analysis gets an
    /// independent branch: successes land in `results`, failures in
    /// `errors`. Genres-only never runs beat/melody; a shared beat/melody
    /// failure never suppresses independent whole-song Genres; harmony/key
    /// failures fail only Chords (except intentional no-beat short audio)
    /// and never suppress Sections. Section boundaries/labels are kept
    /// literally with all 137 genre scores per preserved interval.
    ///
    /// Compatibility path: CPU preparation and GGML inference are staged
    /// via [`Engine::prepare`] + [`Engine::analyze_prepared`], so this
    /// method delegates to preserve exact outputs (see the equivalence
    /// test).
    pub fn analyze(&self, audio: &Audio, requested: &[Analysis]) -> Report {
        let prepared = self.prepare(audio, requested);
        self.analyze_prepared(prepared)
    }

    /// CPU-ahead preparation: delegates to the copyable [`Preparer`],
    /// resampling once per needed lane without GGML work.
    pub fn prepare(&self, audio: &Audio, requested: &[Analysis]) -> PreparedAnalysis {
        Preparer.prepare(audio, requested)
    }

    /// Maximum useful concurrent HTTP inference submissions. GPU jobs still
    /// run one at a time. A second song can use the worker during CPU waits.
    pub fn inference_slots(&self) -> usize {
        if self.gpu { 2 } else { 1 }
    }

    /// The caller coordinates up to two resident jobs. Only host data crosses the
    /// boundary, and neither CPU join occupies the GPU worker.
    pub fn analyze_prepared(&self, prepared: PreparedAnalysis) -> Report {
        let fallback = WorkerFallback {
            want_genres: prepared.want_genres,
            want_chords: prepared.want_chords,
            want_sections: prepared.want_sections,
            duration_seconds: prepared.duration_seconds,
            provenance: self.shared.provenance.clone(),
        };
        let mut trace = Trace::new();
        let report = self
            .pipeline(prepared, &mut trace)
            .unwrap_or_else(|message| fallback.report(message));
        trace.finish(&report);
        report
    }

    fn pipeline(&self, prepared: PreparedAnalysis, trace: &mut Trace) -> StageResult<Report> {
        let mut report = Report {
            schema_version: SCHEMA_VERSION,
            duration_seconds: prepared.duration_seconds,
            provenance: self.shared.provenance.clone(),
            genre_tags: Vec::new(),
            results: BTreeMap::new(),
            errors: BTreeMap::new(),
        };
        let chords = prepared.want_chords;
        let genres = prepared.want_genres;
        let sections = prepared.want_sections;
        if !needs_encode(genres, chords, sections) {
            return Ok(report);
        }

        let first = self.stage(trace, "front", move |shared, gpu, timings| {
            shared.front(prepared, sections, gpu, timings)
        })?;
        let front = match first {
            Ok(front) => front,
            Err(message) => {
                if genres {
                    report.record(Analysis::Genres, Err(message.clone()));
                }
                report.fail_heads(chords, sections, message);
                return Ok(report);
            }
        };
        if let Some(scores) = front.genres {
            report.record(Analysis::Genres, scores);
        }
        let last = match front.next {
            None => Ok((None, None)),
            Some(Next::Finished(result)) => result,
            Some(Next::Waiting(pending)) => {
                let Pending {
                    states,
                    heads: task,
                    crops,
                } = *pending;
                let wait = Instant::now();
                let heads = task.join();
                trace.timings.stage("wait_heads", wait.elapsed());
                heads.and_then(|heads| {
                    self.stage(trace, "back", move |shared, gpu, timings| {
                        shared.back(states, crops, heads, gpu, timings)
                    })
                })
            }
        };
        match last {
            Ok((decode, intervals)) => {
                if let Some(result) = intervals {
                    report.record(Analysis::SectionGenres, result);
                }
                if let Some(task) = decode {
                    let wait = Instant::now();
                    report.record(Analysis::Chords, task.and_then(CpuTask::join));
                    trace.timings.stage("wait_decode", wait.elapsed());
                }
            }
            Err(message) => report.fail_heads(chords, sections, message),
        }
        report.genre_tags =
            genre_tags_for_results(&report.results, &self.shared.genres_config.genres);
        Ok(report)
    }

    fn stage<T: Send + 'static>(
        &self,
        trace: &mut Trace,
        name: &'static str,
        work: impl FnOnce(Arc<EngineShared>, bool, &Timings) -> T + Send + 'static,
    ) -> StageResult<T> {
        let shared = Arc::clone(&self.shared);
        let timings = trace.timings.clone();
        let submitted = Instant::now();
        let (value, stats) = self.worker.run(move |runtime| {
            let start = Instant::now();
            let before = runtime.stats();
            timings.stage("queue", start.duration_since(submitted));
            let value = timings.scope(|| {
                runtime.run(|| work(shared, runtime.device() != "CPU", &timings))
            });
            let mut stats = runtime.stats();
            // Subtract inside this job, excluding other songs between stages.
            stats.hits -= before.hits;
            stats.misses -= before.misses;
            stats.upload_bytes -= before.upload_bytes;
            timings.stage(name, start.elapsed());
            (value, (stats, runtime.device().to_owned()))
        })?;
        trace.add(stats);
        Ok(value)
    }
}

type StageResult<T> = std::result::Result<T, String>;
type Branch = StageResult<serde_json::Value>;
type Decode = StageResult<CpuTask<serde_json::Value>>;

impl Report {
    fn record(&mut self, analysis: Analysis, result: Branch) {
        let name = analysis.as_str().to_owned();
        match result {
            Ok(value) => {
                self.results.insert(name, value);
            }
            Err(message) => {
                self.errors.insert(name, message);
            }
        }
    }

    fn fail_heads(&mut self, chords: bool, sections: bool, message: String) {
        if chords {
            self.record(Analysis::Chords, Err(message.clone()));
        }
        if sections {
            self.record(Analysis::SectionGenres, Err(message));
        }
    }
}

struct Front {
    genres: Option<Branch>,
    next: Option<Next>,
}

type Back = (Option<Decode>, Option<Branch>);

enum Next {
    // Boxed: `Pending` carries the shared states/beat results and dwarfs
    // the `Finished` payload.
    Waiting(Box<Pending>),
    Finished(StageResult<Back>),
}

struct Pending {
    // Chords-only requests release encoder states as soon as the CPU finishes.
    states: Option<Arc<Vec<Vec<f32>>>>,
    heads: CpuTask<SharedBeats>,
    crops: Option<StageResult<ChordCrops>>,
}

impl EngineShared {
    fn front(
        self: Arc<Self>,
        prepared: PreparedAnalysis,
        sections: bool,
        gpu: bool,
        timings: &Timings,
    ) -> StageResult<Front> {
        let PreparedAnalysis {
            want_genres,
            want_chords,
            duration_seconds,
            mono_24k,
            stereo_25k6,
            ..
        } = prepared;
        let mono = mono_24k.ok_or("missing prepared mono waveform")?;
        let duration = duration_seconds.max(1.0 / encoder::RATE as f64);
        let layers = plan_encode_layers(
            want_genres,
            want_chords,
            sections,
            &self.genres_config.layers,
        );
        let crops = want_chords.then(|| -> StageResult<ChordCrops> {
            let wave = stereo_25k6.ok_or_else(|| "missing prepared stereo waveform".to_owned())?;
            Ok(if gpu {
                ChordCrops::Prefetched(Box::new(chord_song::PrefetchedCrops::start(wave)))
            } else {
                ChordCrops::Stereo(wave)
            })
        });
        let start = Instant::now();
        let weights = Weights::from_index(&self.refined_index, &self.refined);
        let states = Arc::new(
            encoder::encode_with_weights(&weights, &mono, &layers, self.threads)
                .map_err(|e| e.to_string())?,
        );
        drop(mono);
        timings.stage("encoder", start.elapsed());

        let heads = (want_chords || sections).then(|| {
            let model = Arc::clone(&self);
            let states = Arc::clone(&states);
            let need_keys = matches!(crops, Some(Ok(_)));
            CpuTask::start(gpu, "heads", timings, move || {
                let weights = Weights::from_index(&model.refined_index, &model.refined);
                chord_cpu_heads(&weights, &states, duration, model.threads, need_keys)
            })
        });
        let genres = want_genres.then(|| {
            let start = Instant::now();
            let subset = if want_chords || sections {
                self.genre_layers(&states)
            } else {
                states.iter().map(Vec::as_slice).collect()
            };
            let weights = Weights::from_index(&self.genres_index, &self.genres);
            let scores = genre_scores(&self.genres_config, &weights, &subset, self.threads)
                .map_err(|e| e.to_string());
            timings.stage("genres", start.elapsed());
            scores
        });
        let next = heads.map(|heads| {
            let crops = crops.map(|result| {
                let mut crops = result?;
                if let ChordCrops::Prefetched(stream) = &mut crops {
                    let weights = Weights::from_index(&self.chords_index, &self.chords);
                    let start = Instant::now();
                    stream
                        .prepare_stems(&weights, self.threads, || heads.ready())
                        .map_err(|e| e.to_string())?;
                    timings.stage("prefetch", start.elapsed());
                }
                Ok(crops)
            });
            let states = sections.then_some(states);
            // If the CPU has already finished, keep using this execution backend.
            // In particular, a short song should not queue behind a long encoder.
            if heads.ready() {
                Next::Finished(
                    heads
                        .join()
                        .map(|heads| self.back(states, crops, heads, gpu, timings)),
                )
            } else {
                Next::Waiting(Box::new(Pending {
                    states,
                    heads,
                    crops,
                }))
            }
        });
        Ok(Front { genres, next })
    }

    fn genre_layers<'a>(&self, states: &'a [Vec<f32>]) -> Vec<&'a [f32]> {
        self.genres_config
            .layers
            .iter()
            .map(|&layer| states[layer].as_slice())
            .collect()
    }

    fn back(
        self: Arc<Self>,
        states: Option<Arc<Vec<Vec<f32>>>>,
        crops: Option<StageResult<ChordCrops>>,
        heads: SharedBeats,
        gpu: bool,
        timings: &Timings,
    ) -> Back {
        let decode = crops.map(|crops| {
            let crops = crops?;
            let info = heads.chords.expect("chord heads requested")?;
            let weights = Weights::from_index(&self.chords_index, &self.chords);
            let start = Instant::now();
            let values = match crops {
                ChordCrops::Stereo(stereo) => {
                    chord_song::logits(&weights, stereo, &info, self.threads)
                }
                ChordCrops::Prefetched(stream) => stream.logits(&weights, &info, self.threads),
            }
            .map_err(|e| e.to_string())?;
            timings.stage("chord_logits", start.elapsed());
            let model = Arc::clone(&self);
            Ok(CpuTask::start(gpu, "decode", timings, move || {
                let chords = chord_song::decode_with_decoder(&model.chords_decoder, &values, &info)
                    .map_err(|e| e.to_string())?;
                Ok(serde_json::json!({
                    "duration": info.duration, "beats": info.beats, "downbeats": info.downbeats,
                    "bars": info.bars, "meters": info.meters,
                    "keys": info.keys, "chords": chords,
                }))
            }))
        });
        let intervals = states.map(|states| {
            let start = Instant::now();
            let refined = Weights::from_index(&self.refined_index, &self.refined);
            let genres = Weights::from_index(&self.genres_index, &self.genres);
            let result = self
                .sections_stage(
                    &refined,
                    &genres,
                    &self.genre_layers(&states),
                    &states,
                    &SectionBeats {
                        beats: &heads.beats,
                        downbeats: &heads.downbeats,
                        bars: &heads.bars,
                        meters: &heads.meters,
                        melody: heads.melody,
                        duration: heads.duration,
                    },
                    &self.section,
                )
                .map_err(|e| e.to_string());
            timings.stage("sections", start.elapsed());
            result
        });
        (decode, intervals)
    }

    /// Embedded-section phrases plus per-section genre scores, all on
    /// borrowed state. Beat/downbeat times and raw 128/frame melody logits
    /// come from the shared pass (no Chords or key/harmony required); each
    /// decoded interval keeps its literal boundaries/labels (repeated labels
    /// are not merged) with all 137 genre scores from the shared head.
    fn sections_stage(
        &self,
        refined_weights: &Weights<'_>,
        genres_weights: &Weights<'_>,
        genre_subset: &[&[f32]],
        all_states: &[Vec<f32>],
        beats: &SectionBeats,
        capability: &SectionCapability,
    ) -> Result<serde_json::Value> {
        let frames = all_states[0].len() / encoder::WIDTH;
        if all_states.len() != 25 || frames == 0 {
            return Err("invalid shared encoder states for sections".into());
        }
        // Pool 25 layers to 3 groups with upstream F16 rounding without
        // ever materialising the 25-layer flat copy; only this compact
        // section input is flattened layer-major `[3, frames, 1024]`.
        let pooled3 = pool_layer_groups(all_states, frames);
        let mut flat = Vec::with_capacity(3 * frames * encoder::WIDTH);
        for group in &pooled3 {
            flat.extend_from_slice(group);
        }
        let inputs = section::SectionInputs {
            states: flat,
            layers: 3,
            frames,
            melody_logits: beats.melody.clone(),
            beats: beats.beats.to_vec(),
            downbeats: beats.downbeats.to_vec(),
            duration: beats.duration,
        };
        let sections = section::run(
            refined_weights,
            &inputs,
            capability.decoding(),
            self.threads,
        )?;
        // Score each preserved interval with the shared genres head.
        let mut out = Vec::with_capacity(sections.len());
        for section in &sections {
            let (lo, hi) = section_frame_range(section.start, section.end, frames);
            let scores = genres::scores_for_range(
                &self.genres_config,
                genres_weights,
                genre_subset,
                lo,
                hi,
                self.threads,
            )?;
            out.push(section_genres_json(
                section,
                &scores,
                self.genres_config.genres.len(),
            )?);
        }
        Ok(serde_json::json!({
            "duration": beats.duration,
            "beats": beats.beats,
            "downbeats": beats.downbeats,
            "bars": beats.bars,
            "meters": beats.meters,
            "sections": out,
        }))
    }
}

/// Requested-branch selection before any heavy work.
///
/// Whether the remaining selection needs any encoder work.
///
/// `Engine::prepare` uses this boolean directly so CPU prep never allocates
/// a layer list merely to test for emptiness; [`plan_encode_layers`]
/// agrees (`is_empty` iff this returns false).
pub(crate) fn needs_encode(want_genres: bool, want_chords: bool, want_sections: bool) -> bool {
    want_genres || want_chords || want_sections
}

/// Chords and sections need all 25 layers; genres alone use a subset.
pub(crate) fn plan_encode_layers(
    want_genres: bool,
    want_chords: bool,
    want_sections: bool,
    genre_layers: &[usize],
) -> Vec<usize> {
    if !want_genres && !want_chords && !want_sections {
        return Vec::new();
    }
    if want_chords || want_sections {
        (0..25).collect()
    } else {
        genre_layers.to_vec()
    }
}

// The HTTP blocking job owns every CPU task through completion. Even an
// unwinding stage must not leave a detached decoder or head worker behind.
enum CpuTask<T> {
    Inline(Option<StageResult<T>>),
    Thread(Option<std::thread::JoinHandle<StageResult<T>>>),
}

impl<T: Send + 'static> CpuTask<T> {
    fn start(
        parallel: bool,
        name: &'static str,
        timings: &Timings,
        work: impl FnOnce() -> StageResult<T> + Send + 'static,
    ) -> Self {
        let timings = timings.clone();
        let run = move || {
            let start = Instant::now();
            let result = work();
            timings.stage(name, start.elapsed());
            result
        };
        if !parallel {
            return Self::Inline(Some(run()));
        }
        match std::thread::Builder::new()
            .name(format!("tsumugi-{name}"))
            .spawn(run)
        {
            Ok(task) => Self::Thread(Some(task)),
            Err(error) => Self::Inline(Some(Err(format!("failed to start {name}: {error}")))),
        }
    }

    fn ready(&self) -> bool {
        match self {
            Self::Inline(_) => true,
            Self::Thread(task) => task.as_ref().is_none_or(|task| task.is_finished()),
        }
    }

    fn join(mut self) -> StageResult<T> {
        match &mut self {
            Self::Inline(value) => value.take().unwrap(),
            Self::Thread(task) => task
                .take()
                .unwrap()
                .join()
                .map_err(|_| "CPU inference task panicked")?,
        }
    }
}

impl<T> Drop for CpuTask<T> {
    fn drop(&mut self) {
        if let Self::Thread(handle) = self
            && let Some(task) = handle.take()
        {
            let _ = task.join();
        }
    }
}

struct Trace {
    timings: Timings,
    start: Instant,
    stats: ResidentStats,
    device: String,
}

impl Trace {
    fn new() -> Self {
        Self {
            timings: Timings::new(),
            start: Instant::now(),
            stats: ResidentStats::default(),
            device: String::new(),
        }
    }

    fn add(&mut self, (mut stats, device): (ResidentStats, String)) {
        stats.hits += self.stats.hits;
        stats.misses += self.stats.misses;
        stats.upload_bytes += self.stats.upload_bytes;
        self.stats = stats;
        self.device = device;
    }

    fn finish(self, report: &Report) {
        if let Some(fields) = self.timings.summary() {
            let s = self.stats;
            let device = if self.device.is_empty() { "none" } else { &self.device };
            crate::timings::emit(format!(
                "inference: device={device} elapsed_ms={:.1} hits=+{} misses=+{} upload_bytes=+{} retained={} buffers={} tensors={} audio_s={:.3} results={} errors={} {fields}",
                self.start.elapsed().as_secs_f64() * 1000.,
                s.hits, s.misses, s.upload_bytes, s.retained_bytes, s.buffer_bytes, s.tensors,
                report.duration_seconds, report.results.len(), report.errors.len(),
            ));
        }
    }
}

/// Shared beat/melody results for Chords and Sections.
///
/// Groups the tracked grid with the owned raw melody logits so the shared
/// pass stays a single staged value instead of positional tuples.
struct SharedBeats {
    duration: f64,
    beats: Vec<f64>,
    downbeats: Vec<f64>,
    bars: Vec<beat_decode::Bar>,
    meters: Vec<usize>,
    melody: Vec<f32>,
    // Harmony/key failures are local to chords. Sections still use the grid.
    chords: Option<std::result::Result<Annotations, String>>,
}

enum ChordCrops {
    Stereo([Vec<f32>; 2]),
    Prefetched(Box<chord_song::PrefetchedCrops>),
}

fn chord_cpu_heads(
    weights: &Weights<'_>,
    states: &[Vec<f32>],
    duration: f64,
    threads: i32,
    want_chord_heads: bool,
) -> std::result::Result<SharedBeats, String> {
    let heads = annotations::beat_melody_logits(weights, states, threads)
        .map_err(|error| error.to_string())?;
    let beat_decode::BeatGrid {
        beats,
        downbeats,
        bars,
        meters,
    } = beat_decode::track(&heads.beat_logits);
    let chord_info = || -> Result<Annotations> {
        let harmony = annotations::harmony_logits(weights, states, threads)?;
        let keys = annotations::keys_strict(
            weights,
            &annotations::KeyStageInputs {
                states,
                melody: &heads.melody_logits,
                harmony: &harmony,
                beats: &beats,
                downbeats: &downbeats,
                duration,
                threads,
            },
        )?;
        Ok(Annotations {
            duration,
            beats: beats.clone(),
            downbeats: downbeats.clone(),
            bars: bars.clone(),
            meters: meters.clone(),
            keys,
        })
    };
    let chords = want_chord_heads.then(|| chord_info().map_err(|error| error.to_string()));
    Ok(SharedBeats {
        duration,
        beats,
        downbeats,
        bars,
        meters,
        melody: heads.melody_logits,
        chords,
    })
}

/// Borrowed section timing plus owned melody logits.
///
/// Beats/downbeats borrow the shared grid while the melody moves into the
/// section inputs without an extra clone of the encoder states.
struct SectionBeats<'a> {
    beats: &'a [f64],
    downbeats: &'a [f64],
    bars: &'a [beat_decode::Bar],
    meters: &'a [usize],
    melody: Vec<f32>,
    duration: f64,
}

/// Captured request facts for the worker-failure path. If the dedicated
/// thread is gone the job closure never runs, so [`Engine::analyze_prepared`]
/// builds an explicit per-branch error report here instead of yielding
/// silent success (no results, every requested branch errors).
struct WorkerFallback {
    want_genres: bool,
    want_chords: bool,
    want_sections: bool,
    duration_seconds: f64,
    provenance: BTreeMap<String, String>,
}

impl WorkerFallback {
    fn report(self, message: String) -> Report {
        let results = BTreeMap::new();
        let mut errors = BTreeMap::new();
        if self.want_genres {
            errors.insert(Analysis::Genres.as_str().to_string(), message.clone());
        }
        if self.want_chords {
            errors.insert(Analysis::Chords.as_str().to_string(), message.clone());
        }
        if self.want_sections {
            errors.insert(Analysis::SectionGenres.as_str().to_string(), message);
        }
        Report {
            schema_version: SCHEMA_VERSION,
            duration_seconds: self.duration_seconds,
            provenance: self.provenance,
            genre_tags: Vec::new(),
            results,
            errors,
        }
    }
}

/// Whole-song genre scores in the same model order as the shared catalog.
fn genre_scores(
    config: &genres::Config,
    weights: &Weights<'_>,
    states: &[&[f32]],
    threads: i32,
) -> Result<serde_json::Value> {
    let scores = genres::scores_from_states(config, weights, states, threads)?;
    validate_genre_scores(&scores, config.genres.len())?;
    Ok(serde_json::json!({"scores": scores}))
}

fn validate_genre_scores(scores: &[f32], tag_count: usize) -> Result<()> {
    if scores.len() != tag_count {
        return Err("genre score count mismatch".into());
    }
    if scores.iter().any(|score| !score.is_finite()) {
        return Err("the genre graph returned a nonfinite probability".into());
    }
    Ok(())
}

/// Shared genre catalog for a response: present exactly when at least one
/// genre branch (`genres` or `section_genres`) succeeded. Failed branches
/// leave no catalog behind; a chords-only response omits it as well.
fn genre_tags_for_results(
    results: &BTreeMap<String, serde_json::Value>,
    catalog: &[genres::Genre],
) -> Vec<genres::Genre> {
    if results.contains_key(Analysis::Genres.as_str())
        || results.contains_key(Analysis::SectionGenres.as_str())
    {
        catalog.to_vec()
    } else {
        Vec::new()
    }
}

/// Pool shared 25-layer encoder states to 3 layer groups with upstream F16
/// rounding (matches `section::beat_features` for `layers == 25`).
/// Returns 3 per-group `[frames, 1024]` row-major vecs; the caller flattens
/// layer-major without ever materialising the 25-layer flat copy.
fn pool_layer_groups(states_25: &[Vec<f32>], frames: usize) -> [Vec<f32>; 3] {
    const BLOCKS: [(usize, usize); 3] = [(0, 9), (9, 17), (17, 25)];
    let mut groups = [
        vec![0.0f32; frames * encoder::WIDTH],
        vec![0.0f32; frames * encoder::WIDTH],
        vec![0.0f32; frames * encoder::WIDTH],
    ];
    for (g, &(lo, hi)) in BLOCKS.iter().enumerate() {
        let out = &mut groups[g];
        for f in 0..frames {
            for c in 0..encoder::WIDTH {
                let mut sum = 0.0f32;
                for state in states_25.iter().take(hi).skip(lo) {
                    sum += state[f * encoder::WIDTH + c];
                }
                out[f * encoder::WIDTH + c] = half::f16::from_f32(sum / (hi - lo) as f32).to_f32();
            }
        }
    }
    groups
}

/// Map a section `[start, end)` in seconds to encoder frames with the same
/// convention as `annotations` (`(t * 25 - 0.5).ceil`, clamped, non-empty).
fn section_frame_range(start: f64, end: f64, frames: usize) -> (usize, usize) {
    if frames == 0 {
        return (0, 0);
    }
    let lo = ((start * 25.0 - 0.5).ceil().clamp(0.0, (frames - 1) as f64)) as usize;
    let hi = ((end * 25.0 - 0.5).ceil().clamp(1.0, frames as f64)) as usize;
    (lo, hi.max(lo + 1).min(frames))
}

/// One preserved section interval with scores in the shared catalog order.
/// Boundaries and labels are kept literally; repeated labels are never merged.
fn section_genres_json(
    section: &section::Section,
    scores: &[f32],
    tag_count: usize,
) -> Result<serde_json::Value> {
    validate_genre_scores(scores, tag_count)?;
    Ok(serde_json::json!({
        "start": section.start,
        "end": section.end,
        "label": section.label,
        "bars": section.bars,
        "scores": scores,
    }))
}

fn collect_provenance(into: &mut BTreeMap<String, String>, prefix: &str, weights: &Weights<'_>) {
    if let Some(kind) = weights.bundle_kind() {
        into.insert(format!("{prefix}_bundle"), kind);
    }
    if let Some(version) = weights.bundle_format_version() {
        into.insert(format!("{prefix}_format_version"), version.to_string());
    }
    if let Some(arch) = weights.general_architecture() {
        into.insert(format!("{prefix}_architecture"), arch);
    }
    if let Some(name) = weights.general_name() {
        into.insert(format!("{prefix}_name"), name);
    }
    let (repo, revision, commit) = weights.bundle_source();
    if !repo.is_empty() {
        into.insert(format!("{prefix}_source_repo"), repo);
    }
    if !revision.is_empty() {
        into.insert(format!("{prefix}_source_revision"), revision);
    }
    if !commit.is_empty() {
        into.insert(format!("{prefix}_source_commit"), commit);
    }
}

/// Stable [`Analysis`] lookup for HTTP query parsing.
pub fn analysis_from_name(name: &str) -> Option<Analysis> {
    Analysis::from_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_wait_leaves_worker_available_for_another_song() {
        use std::sync::mpsc;
        use std::time::Duration;

        let worker = InferenceWorker::spawn(1).unwrap();
        let (tx, rx) = mpsc::channel();
        let heads = worker
            .run(move |_| {
                CpuTask::start(true, "test", &Timings::default(), move || {
                    rx.recv_timeout(Duration::from_secs(5))
                        .map_err(|e| e.to_string())
                })
            })
            .unwrap();
        assert!(!heads.ready());
        worker.run(move |_| tx.send(42).unwrap()).unwrap();
        assert_eq!(heads.join().unwrap(), 42);
    }

    #[test]
    fn stage_counter_deltas_accumulate_but_retained_bytes_are_snapshots() {
        let mut trace = Trace::new();
        for retained_bytes in [10, 20] {
            trace.add((
                ResidentStats {
                    hits: 3,
                    misses: 1,
                    upload_bytes: 10,
                    retained_bytes,
                    ..ResidentStats::default()
                },
                "test".to_owned(),
            ));
        }
        assert_eq!(trace.stats.hits, 6);
        assert_eq!(trace.stats.misses, 2);
        assert_eq!(trace.stats.upload_bytes, 20);
        assert_eq!(trace.stats.retained_bytes, 20);
    }

    #[test]
    fn analysis_names_are_stable() {
        assert_eq!(Analysis::Genres.as_str(), "genres");
        assert_eq!(Analysis::Chords.as_str(), "chords");
        assert_eq!(Analysis::SectionGenres.as_str(), "section_genres");
    }

    #[test]
    fn section_genres_is_copy_eq() {
        let a = Analysis::SectionGenres;
        let b = a;
        assert_eq!(a, b);
    }

    #[test]
    fn engine_is_send_sync() {
        // The engine shares Arc'd across HTTP workers and crosses into
        // spawn_blocking: this must hold with no manual unsafe impls.
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Engine>();
    }

    #[test]
    fn worker_failure_reports_branch_errors_without_results() {
        // A dead worker never yields silent success: every requested
        // branch errors, nothing lands in `results`, and provenance plus
        // duration survive.
        let fallback = WorkerFallback {
            want_genres: true,
            want_chords: true,
            want_sections: true,
            duration_seconds: 2.5,
            provenance: BTreeMap::from([("refined_bundle".into(), "x".into())]),
        };
        let report = fallback.report("inference worker is unavailable".to_string());
        assert!(report.results.is_empty());
        assert!(serde_json::to_value(&report).unwrap().get("genre_tags").is_none());
        for key in ["genres", "chords", "section_genres"] {
            assert_eq!(
                report.errors.get(key).map(String::as_str),
                Some("inference worker is unavailable"),
                "missing error for {key}"
            );
        }
        assert_eq!(report.duration_seconds, 2.5);
        assert_eq!(
            report.provenance.get("refined_bundle").map(String::as_str),
            Some("x")
        );

        // Unrequested branches stay absent instead of erroring.
        let fallback = WorkerFallback {
            want_genres: true,
            want_chords: false,
            want_sections: false,
            duration_seconds: 1.0,
            provenance: BTreeMap::new(),
        };
        let report = fallback.report("gone".to_string());
        assert!(report.results.is_empty());
        assert_eq!(report.errors.len(), 1);
        assert!(report.errors.contains_key("genres"));
    }

    #[test]
    fn report_serializes_compact_genre_shape_in_catalog_order() {
        use serde_json::json;

        // Catalog order is bundle order, not score order: `scores[0]`
        // belongs to the pop tag even though rock scores higher here.
        let genre_tags = vec![
            genres::Genre { id: 47, name: "pop".into() },
            genres::Genre { id: 10, name: "rock".into() },
        ];
        let section = section::Section {
            start: 0.0,
            end: 1.5,
            label: "verse".into(),
            bars: 1,
        };
        let section_json = section_genres_json(&section, &[0.25, 0.75], genre_tags.len()).unwrap();
        let report = Report {
            schema_version: SCHEMA_VERSION,
            duration_seconds: 1.5,
            provenance: BTreeMap::from([("refined_bundle".into(), "sheetsage2-refined".into())]),
            genre_tags,
            results: BTreeMap::from([
                ("genres".into(), json!({"scores": [0.875, 0.125]})),
                ("section_genres".into(), json!({"sections": [section_json]})),
            ]),
            errors: BTreeMap::from([("chords".into(), "boom".into())]),
        };
        let value = serde_json::to_value(&report).unwrap();
        assert_eq!(value["schema_version"], 2);
        assert_eq!(value["genre_tags"], json!([
            {"id": 47, "name": "pop"}, {"id": 10, "name": "rock"}
        ]));
        assert_eq!(value["results"]["genres"], json!({"scores": [0.875, 0.125]}));
        assert_eq!(value["results"]["section_genres"]["sections"][0], json!({
            "start": 0.0, "end": 1.5, "label": "verse", "bars": 1, "scores": [0.25, 0.75]
        }));
        let back: Report = serde_json::from_value(value).unwrap();
        assert_eq!(back.genre_tags[0].id, 47);
        assert!(back.errors.contains_key("chords"));
    }

    #[test]
    fn genre_scores_reject_wrong_lengths_and_nonfinite_values() {
        assert!(validate_genre_scores(&[0.25], 2).is_err());
        assert!(validate_genre_scores(&[0.25, f32::NAN], 2).is_err());
        assert!(validate_genre_scores(&[0.25, 0.75], 2).is_ok());
    }

    #[test]
    fn genre_catalog_is_present_when_either_genre_branch_succeeds() {
        use serde_json::json;

        let catalog = vec![genres::Genre { id: 47, name: "pop".into() }];
        // Whole-song success alone carries the catalog.
        let results =
            BTreeMap::from([("genres".into(), json!({"scores": [0.5]}))]);
        assert_eq!(genre_tags_for_results(&results, &catalog).len(), 1);
        // Section success alone carries it too, even when whole-song failed.
        let results = BTreeMap::from([(
            "section_genres".into(),
            json!({"sections": []}),
        )]);
        assert_eq!(genre_tags_for_results(&results, &catalog).len(), 1);
    }

    #[test]
    fn genre_catalog_is_omitted_without_genre_success() {
        use serde_json::json;

        let catalog = vec![genres::Genre { id: 47, name: "pop".into() }];
        // Chords-only success omits the catalog.
        let results =
            BTreeMap::from([("chords".into(), json!({"chords": []}))]);
        assert!(genre_tags_for_results(&results, &catalog).is_empty());
        // No success at all omits it as well.
        let empty: BTreeMap<String, serde_json::Value> = BTreeMap::new();
        assert!(genre_tags_for_results(&empty, &catalog).is_empty());
    }

    #[test]
    fn plan_encode_layers_covers_branch_combinations() {
        // Genres-only stays narrow.
        assert_eq!(
            plan_encode_layers(true, false, false, &[3, 7, 11, 15]),
            vec![3, 7, 11, 15]
        );
        // Chords forces the full pass even without sections.
        assert_eq!(
            plan_encode_layers(false, true, false, &[3, 7, 11, 15]),
            (0..25).collect::<Vec<_>>()
        );
        // Sections alone forces the full pass.
        assert_eq!(
            plan_encode_layers(false, false, true, &[3, 7, 11, 15]),
            (0..25).collect::<Vec<_>>()
        );
        // Nothing selected means no work.
        assert!(plan_encode_layers(false, false, false, &[3, 7, 11, 15]).is_empty());
    }


    #[test]
    fn prepared_is_send() {
        // The server drops raw `Audio` after `prepare` and moves the owned
        // value into `spawn_blocking` with the engine: no manual impls.
        fn assert_send<T: Send>() {}
        assert_send::<PreparedAnalysis>();
    }

    #[test]
    fn needs_encode_agrees_with_plan_layers() {
        // The boolean CPU-prep gate must agree with the allocating planner
        // so skipping PCM never diverges from skipping encoder work.
        let genre_layers = [2usize, 7, 13, 21];
        for want_genres in [false, true] {
            for want_chords in [false, true] {
                for want_sections in [false, true] {
                    let layers = plan_encode_layers(want_genres, want_chords, want_sections, &genre_layers);
                    assert_eq!(needs_encode(want_genres, want_chords, want_sections), !layers.is_empty());
                }
            }
        }
    }

    #[test]
    fn channel_layout_and_resampling_equivalence() {
        use crate::audio::Audio;
        // Mono 16 kHz sine: mono downmix at the native encoder rate keeps
        // the averaging identity, and stereo preparation duplicates the
        // single lane into both channels.
        let rate = 16_000usize;
        let frames = rate * 2;
        let samples: Vec<f32> = (0..frames)
            .map(|i| (2.0 * std::f64::consts::PI * 440.0 * i as f64 / rate as f64).sin() as f32)
            .collect();
        let mono_audio = Audio::from_interleaved(samples.clone(), 1, rate).unwrap();
        let mono = mono_audio.mono(crate::refined::encoder::RATE);
        // Length follows the shared resampler convention.
        let expected_mono_len = (frames * crate::refined::encoder::RATE).div_ceil(rate);
        assert_eq!(mono.len(), expected_mono_len);
        let stereo = mono_audio.stereo(25600);
        assert_eq!(stereo[0], stereo[1], "mono input duplicates lanes");
        let expected_stereo_len = (frames * 25600).div_ceil(rate);
        assert_eq!(stereo[0].len(), expected_stereo_len);
        assert_eq!(stereo[1].len(), expected_stereo_len);

        // Stereo 44.1 kHz with distinct lanes: preparation preserves lane
        // semantics instead of mixing them.
        let rate = 44_100usize;
        let frames = rate;
        let mut interleaved = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = i as f64 / rate as f64;
            interleaved.push((2.0 * std::f64::consts::PI * 440.0 * t).sin() as f32);
            interleaved.push((2.0 * std::f64::consts::PI * 660.0 * t).sin() as f32);
        }
        let stereo_audio = Audio::from_interleaved(interleaved, 2, rate).unwrap();
        let [left, right] = stereo_audio.stereo(25600);
        assert_eq!(left.len(), right.len());
        assert_ne!(left, right, "stereo lanes stay separated");
        let expected = (frames * 25600).div_ceil(rate);
        assert_eq!(left.len(), expected);
        // Mono downmix averages the two lanes before resampling; with
        // distinct lanes the average differs from either lane resampled
        // alone, so just check finiteness and length here.
        let mixed = stereo_audio.mono(crate::refined::encoder::RATE);
        assert!(mixed.iter().all(|v| v.is_finite()));
        let expected_mono = (frames * crate::refined::encoder::RATE).div_ceil(rate);
        assert_eq!(mixed.len(), expected_mono);

        // Resampling identity: the same rate returns the channel average
        // unchanged (the shared resampler short-circuits `from == to`).
        let native: Vec<f32> = vec![0.25, -0.5, 0.75, -1.0, 0.0, 0.5];
        let native_audio =
            Audio::from_interleaved(native.clone(), 2, crate::refined::encoder::RATE).unwrap();
        let averaged: Vec<f32> = native
            .as_chunks::<2>()
            .0
            .iter()
            .map(|s| (s[0] + s[1]) / 2.0)
            .collect();
        assert_eq!(native_audio.mono(crate::refined::encoder::RATE), averaged);
    }

    // Staged-vs-direct equivalence with real bundles is covered by parent
    // before/after HTTP comparisons; the normal package suite stays
    // model-free with no machine-specific paths or silent skips.

    /// Deterministic synthetic stereo song: a chord-like tone mixture with
    /// a steady percussive pulse so beat/chord/section stages have timing
    /// to chew on. Fully deterministic (no RNG, no fixtures) with the
    /// requested duration; the engine regression below runs two different
    /// lengths through the same selection.
    fn synth_song(seconds: u64) -> Audio {
        let rate = 44_100usize;
        let frames = seconds as usize * rate;
        let mut samples = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = i as f64 / rate as f64;
            // Four-bar loop of root movement (A2/F2/C3/G2) with harmonics.
            let bar = ((t / 2.0) as usize) % 4;
            let root = [110.0, 87.31, 130.81, 98.0][bar];
            let tone = (2.0 * std::f64::consts::PI * root * t).sin()
                + 0.5 * (2.0 * std::f64::consts::PI * root * 2.0 * t).sin()
                + 0.25 * (2.0 * std::f64::consts::PI * root * 3.0 * t).sin();
            // Percussive pulse every 0.5 s with alternating accent.
            let beat_phase = (t * 2.0).fract();
            let accent = if ((t * 2.0) as usize).is_multiple_of(4) { 1.0 } else { 0.6 };
            let click = (-beat_phase * 40.0).exp() * accent;
            let left = 0.3 * tone + 0.4 * click;
            let right = 0.3 * (2.0 * std::f64::consts::PI * root * 1.5 * t).sin()
                + 0.4 * click;
            samples.push(left as f32);
            samples.push(right as f32);
        }
        Audio::from_interleaved(samples, 2, rate).expect("synthetic song")
    }

    /// Opt-in real-model residency regression (ignored by default).
    ///
    /// Loads real bundles, runs the same three-analysis selection over two
    /// different-length synthetic waveforms, and asserts the resident
    /// weight behavior: the first request uploads weights (positive new
    /// misses/bytes) while the second request with a different waveform
    /// length reuses them (no new misses/bytes, positive new hits), with
    /// all three branches succeeding on both runs. Stats are read through
    /// the crate-internal worker handle; no public stats surface is added.
    ///
    /// Requires an explicit GPU backend plus bundle fixtures; missing
    /// inputs fail loudly instead of skipping silently:
    ///
    /// ```sh
    /// TSUMUGI_GGML_DEVICE=MTL0 \
    ///   TSUMUGI_TEST_REFINED=<refined>.gguf TSUMUGI_TEST_GENRES=<genres>.gguf \
    ///   TSUMUGI_TEST_CHORDS=<chords>.gguf \
    ///   cargo test -p tsumugi-ggml -- --ignored engine_resident_warm_reuses_weights
    /// ```
    #[test]
    #[ignore = "needs real bundles and an explicit GPU backend (see doc comment)"]
    fn engine_resident_warm_reuses_weights() {
        let device = std::env::var("TSUMUGI_GGML_DEVICE").expect(
            "set TSUMUGI_GGML_DEVICE to an explicit GPU backend (e.g. MTL0), not CPU",
        );
        assert_ne!(device, "CPU", "this regression requires a GPU backend");
        let paths = ModelPaths {
            refined: std::env::var("TSUMUGI_TEST_REFINED")
                .expect("set TSUMUGI_TEST_REFINED to the refined bundle path")
                .into(),
            genres: std::env::var("TSUMUGI_TEST_GENRES")
                .expect("set TSUMUGI_TEST_GENRES to the genres bundle path")
                .into(),
            chords: std::env::var("TSUMUGI_TEST_CHORDS")
                .expect("set TSUMUGI_TEST_CHORDS to the chords bundle path")
                .into(),
        };
        let engine = Engine::load(paths, 2).expect("load bundles");
        let selection = [Analysis::Genres, Analysis::Chords, Analysis::SectionGenres];
        let stats = || {
            engine
                .worker
                .run(|runtime| runtime.stats())
                .expect("worker stats")
        };

        let before = stats();
        let first = engine.analyze(&synth_song(30), &selection);
        let mid = stats();
        // Different waveform length, same selection: request-dependent
        // shapes change while every static weight reuses its resident copy.
        let second = engine.analyze(&synth_song(45), &selection);
        let after = stats();

        for (name, report) in [("first", &first), ("second", &second)] {
            for key in ["genres", "chords", "section_genres"] {
                assert!(
                    report.results.contains_key(key),
                    "{name} report is missing branch {key}: errors={:?}",
                    report.errors
                );
            }
            assert!(
                report.errors.is_empty(),
                "{name} report has branch errors: {:?}",
                report.errors
            );
            assert_eq!(report.genre_tags.len(), 137, "{name} report genre count");
            let scores = report.results["genres"]["scores"]
                .as_array()
                .expect("whole-song genre scores");
            assert_eq!(scores.len(), report.genre_tags.len(), "{name} scores match catalog");
            assert!(
                scores.iter().all(|score| score.as_f64().is_some_and(|s| s.is_finite())),
                "{name} genre scores are finite"
            );
            let sections = report.results["section_genres"]["sections"]
                .as_array()
                .expect("section intervals");
            assert!(!sections.is_empty(), "{name} report has sections");
            for section in sections {
                let section_scores = section["scores"]
                    .as_array()
                    .expect("section genre scores");
                assert_eq!(
                    section_scores.len(),
                    report.genre_tags.len(),
                    "{name} section scores match catalog"
                );
            }
        }

        // First request uploads weights exactly once per used weight.
        assert!(mid.misses > before.misses, "first run uploaded no weights");
        assert!(
            mid.upload_bytes > before.upload_bytes,
            "first run transferred no weight bytes"
        );
        // Second request transfers nothing new and hits the resident set.
        assert_eq!(after.misses, mid.misses, "second run missed new weights");
        assert_eq!(
            after.upload_bytes, mid.upload_bytes,
            "second run transferred new weight bytes"
        );
        assert!(after.hits > mid.hits, "second run recorded no hits");
        assert!(after.hits > 0, "resident hits must be positive");
    }
}
