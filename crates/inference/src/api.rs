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
};
use std::{collections::BTreeMap, error::Error, path::PathBuf};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Schema version recorded in every [`Report`].
pub const SCHEMA_VERSION: u32 = 1;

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
/// Per-inference GGML work runs on one dedicated thread owning the resident
/// [`crate::ggml::InferenceRuntime`]: [`Engine::analyze_prepared`] hands the
/// whole request to that thread, so the backend cache survives whichever
/// Tokio blocking thread submitted it. [`Engine::prepare`] stays GGML-free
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
    pub results: BTreeMap<String, serde_json::Value>,
    pub errors: BTreeMap<String, String>,
}

/// Owned CPU-prepared waveforms for one request.
///
/// Built once via [`Engine::prepare`] so the server can drop the raw
/// [`Audio`] as soon as preparation returns: every downstream stage borrows
/// or takes ownership of these resampled buffers and never touches the
/// original interleaved PCM. No GGML work and no log-mel or HCQT state is
/// stored here, only the CPU resampling both branches need (mono 24 kHz
/// for the shared encoder, stereo 25.6 kHz for Chords when requested).
///
/// `None` means the selection needs no such buffer. Constructed only via [`Engine::prepare`]; the
/// fields stay private so the server treats the value as opaque.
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

        Ok(Self {
            worker,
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

    /// CPU-ahead preparation: resample once per needed lane and capture the
    /// request selection plus original duration. Performs no GGML work and
    /// stores no log-mel or HCQT state, so the caller may drop the raw
    /// [`Audio`] once this returns. Stereo 25.6 kHz is
    /// prepared only when Chords is requested.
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
        // One resample per needed lane, no duplication downstream: the
        // mono buffer feeds the shared encoder by borrow, the stereo pair
        // moves by ownership into the Chords stage.
        let mono_24k = Some(audio.mono(encoder::RATE));
        let stereo_25k6 = if want_chords {
            Some(audio.stereo(25600))
        } else {
            None
        };
        PreparedAnalysis {
            want_genres,
            want_chords,
            want_sections,
            duration_seconds,
            mono_24k,
            stereo_25k6,
        }
    }

    /// GGML inference over an owned [`PreparedAnalysis`]. The raw [`Audio`]
    /// is already dropped by the caller; per-analysis branches stay
    /// independent and `duration`/`duration_seconds` match [`Engine::analyze`]
    /// exactly because both derive from the stored original duration and
    /// reuse the same prepared waveforms without re-resampling or copying
    /// ready buffers into phases.
    ///
    /// The whole request runs on the dedicated inference thread inside the
    /// resident runtime, so the backend cache survives whichever Tokio
    /// blocking thread submitted it. The call rendezvous with capacity
    /// zero (no queue); the HTTP single GPU permit keeps its semantics.
    /// A failed worker never yields silent success: every requested branch
    /// reports the worker error. [`Engine::prepare`] stays GGML-free and
    /// never touches the worker.
    ///
    /// With `TSUMUGI_TIMINGS` set, each request logs its own residency
    /// delta (hits/misses/upload bytes plus retained totals), so a warm
    /// request is assertable request-by-request instead of only from
    /// shutdown totals.
    pub fn analyze_prepared(&self, prepared: PreparedAnalysis) -> Report {
        // The job owns a `'static` `Arc` clone plus the prepared buffers,
        // so nothing borrows `&self` across threads; the `Arc` keeps the
        // bundles alive until the worker finishes. Fallback facts are
        // captured before the move for the dead-worker path.
        let shared = std::sync::Arc::clone(&self.shared);
        let fallback = WorkerFallback {
            want_genres: prepared.want_genres,
            want_chords: prepared.want_chords,
            want_sections: prepared.want_sections,
            duration_seconds: prepared.duration_seconds,
            provenance: shared.provenance.clone(),
        };
        match self.worker.run(move |runtime| {
            let before = runtime.stats();
            let report =
                runtime.run(|| EngineShared::analyze_prepared_inner(&shared, prepared));
            let after = runtime.stats();
            if std::env::var_os("TSUMUGI_TIMINGS").is_some() {
                eprintln!(
                    "inference: device={} hits=+{} misses=+{} upload_bytes=+{} retained={} buffers={} tensors={}",
                    runtime.device(),
                    after.hits.saturating_sub(before.hits),
                    after.misses.saturating_sub(before.misses),
                    after.upload_bytes.saturating_sub(before.upload_bytes),
                    after.retained_bytes,
                    after.buffer_bytes,
                    after.tensors,
                );
            }
            report
        }) {
            Ok(report) => report,
            Err(message) => fallback.report(message),
        }
    }
}

impl EngineShared {
    /// Inference body on borrowed shared state; runs on the dedicated
    /// thread with the mappings and once-parsed directories alive via the
    /// job-owned `Arc`.
    fn analyze_prepared_inner(shared: &Self, prepared: PreparedAnalysis) -> Report {
        let want_genres = prepared.want_genres;
        let want_chords = prepared.want_chords;
        let want_sections = prepared.want_sections;
        let duration_seconds = prepared.duration_seconds;
        let mut results = BTreeMap::new();
        let mut errors = BTreeMap::new();

        if !want_genres && !want_chords && !want_sections {
            return Report {
                schema_version: SCHEMA_VERSION,
                duration_seconds,
                provenance: shared.provenance.clone(),
                results,
                errors,
            };
        }

        let outcome = shared.analyze_prepared_all(prepared);
        match outcome.genres {
            Some(Ok(value)) => {
                results.insert(Analysis::Genres.as_str().to_string(), value);
            }
            Some(Err(e)) => {
                errors.insert(Analysis::Genres.as_str().to_string(), e.to_string());
            }
            None => {}
        }
        match outcome.chords {
            Some(Ok(value)) => {
                results.insert(Analysis::Chords.as_str().to_string(), value);
            }
            Some(Err(e)) => {
                errors.insert(Analysis::Chords.as_str().to_string(), e.to_string());
            }
            None => {}
        }
        match outcome.sections {
            Some(Ok(value)) => {
                results.insert(Analysis::SectionGenres.as_str().to_string(), value);
            }
            Some(Err(e)) => {
                errors.insert(Analysis::SectionGenres.as_str().to_string(), e.to_string());
            }
            None => {}
        }

        Report {
            schema_version: SCHEMA_VERSION,
            duration_seconds,
            provenance: shared.provenance.clone(),
            results,
            errors,
        }
    }

    fn analyze_prepared_all(&self, prepared: PreparedAnalysis) -> AllOutcome {
        let PreparedAnalysis {
            want_genres,
            want_chords,
            want_sections,
            duration_seconds,
            mono_24k,
            stereo_25k6,
        } = prepared;
        // Once-parsed immutable directories borrowed with the mappings;
        // the payload was validated at load, so no bundle kind/config
        // revalidation and no header re-parse happens here.
        let refined_weights = Weights::from_index(&self.refined_index, &self.refined);
        let duration = duration_seconds.max(1.0 / encoder::RATE as f64);

        let encode_layers = plan_encode_layers(
            want_genres,
            want_chords,
            want_sections,
            &self.genres_config.layers,
        );

        // Prepared mono is the single owner: every branch below only borrows
        // it, never re-resamples or copies the ready buffer into phases.
        // `prepare` guarantees `Some` whenever `encode_layers` is nonempty.
        let Some(mono) = mono_24k else {
            let msg = "missing prepared mono waveform".to_string();
            return AllOutcome {
                genres: want_genres.then_some(Err(e_msg(msg.clone()))),
                chords: want_chords.then_some(Err(e_msg(msg.clone()))),
                sections: want_sections.then_some(Err(e_msg(msg))),
            };
        };
        let mut stereo_25k6 = stereo_25k6;
        let all_states = match encoder::encode_with_weights(
            &refined_weights,
            &mono,
            &encode_layers,
            self.threads,
        ) {
            Ok(s) => s,
            Err(e) => {
                let msg = e.to_string();
                return AllOutcome {
                    genres: want_genres.then_some(Err(e_msg(msg.clone()))),
                    chords: want_chords.then_some(Err(e_msg(msg.clone()))),
                    sections: want_sections.then_some(Err(e_msg(msg))),
                };
            }
        };
        // Release the prepared mono right after the single shared encode so
        // its ownership is not retained across the long later stages; every
        // branch below borrows only `all_states`.
        drop(mono);

        // Borrowed genre-layer view into the shared pass; no layer is
        // cloned. Built once when Genres or per-section scores need it.
        // (Layer indices were bounds-checked at load.)
        let encode_full = want_chords || want_sections;
        let genre_subset: Vec<&[f32]> = if want_genres || want_sections {
            if encode_full {
                self.genres_config
                    .layers
                    .iter()
                    .map(|&layer| all_states[layer].as_slice())
                    .collect()
            } else {
                all_states.iter().map(Vec::as_slice).collect()
            }
        } else {
            Vec::new()
        };

        // Genres first and independent of beat/melody: a shared head failure
        // below must never suppress whole-song Genres. The borrowed
        // directory view cannot fail; all validation happened at load.
        let mut outcome = AllOutcome {
            genres: None,
            chords: None,
            sections: None,
        };
        let mut genres_view: Option<Weights<'_>> = None;
        if want_genres || want_sections {
            let view = Weights::from_index(&self.genres_index, &self.genres);
            if want_genres {
                outcome.genres = Some(genre_scores(
                    &self.genres_config,
                    &view,
                    &genre_subset,
                    self.threads,
                ));
            }
            genres_view = Some(view);
        }

        // One shared beat+melody pass for Chords and Sections only.
        // Genres-only never reaches here; harmony/key stages stay
        // Chords-only below so their failure can never sink Sections.
        let need_beats = want_chords || want_sections;
        let shared_beats = if need_beats {
            match annotations::beat_melody_logits(&refined_weights, &all_states, self.threads) {
                Ok(heads) => {
                    let beat_decode::BeatGrid { beats, downbeats } =
                        beat_decode::track(&heads.beat_logits);
                    Some(SharedBeats {
                        beats,
                        downbeats,
                        melody: heads.melody_logits,
                    })
                }
                Err(e) => {
                    let msg = e.to_string();
                    if want_chords {
                        outcome.chords = Some(Err(e_msg(msg.clone())));
                    }
                    if want_sections {
                        outcome.sections = Some(Err(e_msg(msg)));
                    }
                    return outcome;
                }
            }
        } else {
            None
        };

        if want_chords {
            let shared = shared_beats.as_ref().expect("beats for chords");
            // An impossible-by-construction missing stereo (a foreign
            // `PreparedAnalysis` without chords PCM) fails only this branch;
            // fall through so a requested section still runs.
            match stereo_25k6.take() {
                Some(stereo) => {
                    // Borrowed chords directory; genres-only requests never
                    // reach here, and the view itself cannot fail.
                    let chords_weights = Weights::from_index(&self.chords_index, &self.chords);
                    outcome.chords = Some(self.chords_stage(
                        &refined_weights,
                        &chords_weights,
                        stereo,
                        &ChordsStages {
                            states: &all_states,
                            beats: &shared.beats,
                            downbeats: &shared.downbeats,
                            melody: &shared.melody,
                            duration,
                        },
                    ));
                }
                None => {
                    outcome.chords =
                        Some(Err(e_msg("missing prepared stereo waveform".to_string())));
                }
            }
        }

        if want_sections {
            let shared = shared_beats.as_ref().expect("beats for sections");
            let genres_weights = genres_view.as_ref().expect("genres borrowed");
            let capability = &self.section;
            outcome.sections = Some(self.sections_stage(
                &refined_weights,
                genres_weights,
                &genre_subset,
                &all_states,
                &SectionBeats {
                    beats: &shared.beats,
                    downbeats: &shared.downbeats,
                    melody: shared.melody.clone(),
                    duration,
                },
                capability,
            ));
        }

        outcome
    }

    /// Chords stage on borrowed shared state plus owned prepared stereo.
    /// Harmony runs only here; a harmony failure fails just this branch.
    /// Key decoding is strict except for intentional no-beat short audio
    /// (fewer than two beats yields empty keys); any other key failure
    /// fails this branch instead of silently shipping chords with missing
    /// key data. The stereo pair moves by ownership from `prepare` with
    /// lane semantics preserved (`Audio::stereo(25600)`), never cloned.
    fn chords_stage(
        &self,
        refined_weights: &Weights<'_>,
        chords_weights: &Weights<'_>,
        stereo: [Vec<f32>; 2],
        stages: &ChordsStages<'_>,
    ) -> Result<serde_json::Value> {
        // Both views borrow load-time directories; genres-only requests
        // never reach here.
        let harmony = annotations::harmony_logits(refined_weights, stages.states, self.threads)?;
        let keys = annotations::keys_strict(
            refined_weights,
            &annotations::KeyStageInputs {
                states: stages.states,
                melody: stages.melody,
                harmony: &harmony,
                beats: stages.beats,
                downbeats: stages.downbeats,
                duration: stages.duration,
                threads: self.threads,
            },
        )?;
        let info = Annotations {
            duration: stages.duration,
            beats: stages.beats.to_vec(),
            downbeats: stages.downbeats.to_vec(),
            keys,
        };
        // Prepared stereo 25.6 kHz moves in by ownership with channel
        // layout preserved by the caller; no re-resampling here.
        let values = chord_song::logits(chords_weights, stereo, &info, self.threads)?;
        let chords = chord_song::decode_with_decoder(&self.chords_decoder, &values, &info)?;
        Ok(serde_json::json!({
            "duration": info.duration,
            "beats": info.beats,
            "downbeats": info.downbeats,
            "keys": info.keys,
            "chords": chords,
        }))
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
                &self.genres_config.genres,
                &scores,
            )?);
        }
        Ok(serde_json::json!({
            "duration": beats.duration,
            "beats": beats.beats,
            "downbeats": beats.downbeats,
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

/// Shared beat/melody results for Chords and Sections.
///
/// Groups the tracked grid with the owned raw melody logits so the shared
/// pass stays a single staged value instead of positional tuples.
struct SharedBeats {
    beats: Vec<f64>,
    downbeats: Vec<f64>,
    melody: Vec<f32>,
}

/// Borrowed Chords inputs over shared state.
///
/// Groups the encoder states, tracked grid, raw melody logits and duration
/// so the Chords stage stays a two-argument call.
struct ChordsStages<'a> {
    states: &'a [Vec<f32>],
    beats: &'a [f64],
    downbeats: &'a [f64],
    melody: &'a [f32],
    duration: f64,
}

/// Borrowed section timing plus owned melody logits.
///
/// Beats/downbeats borrow the shared grid while the melody moves into the
/// section inputs without an extra clone of the encoder states.
struct SectionBeats<'a> {
    beats: &'a [f64],
    downbeats: &'a [f64],
    melody: Vec<f32>,
    duration: f64,
}

struct AllOutcome {
    genres: Option<Result<serde_json::Value>>,
    chords: Option<Result<serde_json::Value>>,
    sections: Option<Result<serde_json::Value>>,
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
            results,
            errors,
        }
    }
}

fn e_msg(message: String) -> Box<dyn Error> {
    message.into()
}

/// Whole-song genre scores in the CLI shape (`{genres: [{id,name,score}]}`)
/// using the shared pooled-features helper so segment scoring agrees.
fn genre_scores(
    config: &genres::Config,
    weights: &Weights<'_>,
    states: &[&[f32]],
    threads: i32,
) -> Result<serde_json::Value> {
    let scores = genres::scores_from_states(config, weights, states, threads)?;
    if scores.len() != config.genres.len() {
        return Err("genre score count mismatch".into());
    }
    let mut paired: Vec<(&genres::Genre, f32)> = config.genres.iter().zip(scores).collect();
    if paired.iter().any(|(_, s)| !s.is_finite()) {
        return Err("the genre graph returned a nonfinite probability".into());
    }
    paired.sort_by(|(_, a), (_, b)| b.total_cmp(a));
    let list: Vec<serde_json::Value> = paired
        .into_iter()
        .map(|(genre, score)| {
            serde_json::json!({"id": genre.id, "name": genre.name, "score": score})
        })
        .collect();
    Ok(serde_json::json!({"genres": list}))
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

/// One preserved section interval with all 137 genre scores (sorted like the
/// whole-song shape). Boundaries and labels are kept literally; repeated
/// labels are never merged.
fn section_genres_json(
    section: &section::Section,
    catalog: &[genres::Genre],
    scores: &[f32],
) -> Result<serde_json::Value> {
    if scores.len() != catalog.len() {
        return Err("section genre score count mismatch".into());
    }
    if scores.iter().any(|s| !s.is_finite()) {
        return Err("the genre graph returned a nonfinite probability".into());
    }
    let mut paired: Vec<(&genres::Genre, f32)> =
        catalog.iter().zip(scores.iter().copied()).collect();
    paired.sort_by(|(_, a), (_, b)| b.total_cmp(a));
    let list: Vec<serde_json::Value> = paired
        .into_iter()
        .map(|(genre, score)| {
            serde_json::json!({"id": genre.id, "name": genre.name, "score": score})
        })
        .collect();
    Ok(serde_json::json!({
        "start": section.start,
        "end": section.end,
        "label": section.label,
        "bars": section.bars,
        "genres": list,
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
    fn report_serializes_with_maps() {
        let report = Report {
            schema_version: SCHEMA_VERSION,
            duration_seconds: 1.5,
            provenance: BTreeMap::from([("refined_bundle".into(), "sheetsage2-refined".into())]),
            results: BTreeMap::from([("genres".into(), serde_json::json!({"genres": []}))]),
            errors: BTreeMap::from([("chords".into(), "boom".into())]),
        };
        let text = serde_json::to_string(&report).unwrap();
        let back: Report = serde_json::from_str(&text).unwrap();
        assert_eq!(back.schema_version, 1);
        assert!(back.results.contains_key("genres"));
        assert!(back.errors.contains_key("chords"));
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
            let genres = report.results["genres"]["genres"]
                .as_array()
                .expect("whole-song genre list");
            assert_eq!(genres.len(), 137, "{name} report genre count");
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
