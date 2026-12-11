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
    audio::Audio, chord_decode, chord_song, genres,
    refined::{
        annotations::{self, Annotations},
        beat_decode,
        encoder,
        section::{self, SectionCapability},
    },
    weights::Weights,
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
/// Bundles are mmap'd read-only at startup and every payload needed later
/// (genres config, chords decoder, embedded section capability) is parsed
/// and validated there, so a corrupt asset fails fast at load and requests
/// only parse the small GGUF headers. All stored state is read-only, and
/// `Mmap` itself is `Send + Sync`, so the engine shares freely across HTTP
/// worker threads with no manual impls. Per-inference ggml runners are
/// constructed inside [`Engine::analyze`].
pub struct Engine {
    threads: i32,
    refined: memmap2::Mmap,
    genres: memmap2::Mmap,
    chords: memmap2::Mmap,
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

impl Engine {
    /// Load and validate bundles. Mmaps are read-only for the engine
    /// lifetime; the genres config, chords decoder and embedded section
    /// capability are parsed here so corrupt assets fail fast instead of at
    /// first request (or, worse, per request in the hot path).
    pub fn load(paths: ModelPaths, threads: i32) -> std::result::Result<Self, Box<dyn Error>> {
        if threads < 1 {
            return Err("threads must be positive".into());
        }
        // SAFETY: bundles are treated as read-only for the engine lifetime.
        let refined = unsafe { memmap2::Mmap::map(&std::fs::File::open(&paths.refined)?)? };
        let genres_map = unsafe { memmap2::Mmap::map(&std::fs::File::open(&paths.genres)?)? };
        let chords_map = unsafe { memmap2::Mmap::map(&std::fs::File::open(&paths.chords)?)? };

        let refined_weights = Weights::parse(&refined)?;
        refined_weights.check_bundle("sheetsage2-refined")?;
        let _: serde_json::Value = serde_json::from_str(&refined_weights.bundle_config()?)
            .map_err(|e| format!("invalid sheetsage2-refined bundle.config: {e}"))?;

        let genres_weights = Weights::parse(&genres_map)?;
        genres_weights.check_bundle("tsumugi-genres")?;
        let genres_config: genres::Config = serde_json::from_str(&genres_weights.bundle_config()?)
            .map_err(|e| format!("invalid tsumugi-genres bundle.config: {e}"))?;
        if genres_config.genres.len() != 137
            || genres_config.layers.len() != 4
            || genres_config.layers.iter().any(|&l| l > 24)
        {
            return Err("unsupported Tsumugi-Genres model architecture".into());
        }

        let chords_weights = Weights::parse(&chords_map)?;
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

        Ok(Self {
            threads,
            refined,
            genres: genres_map,
            chords: chords_map,
            genres_config,
            chords_decoder,
            section,
            provenance,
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
    pub fn analyze(&self, audio: &Audio, requested: &[Analysis]) -> Report {
        let duration_seconds = audio.duration_seconds();
        let mut results = BTreeMap::new();
        let mut errors = BTreeMap::new();

        let want_genres = requested.contains(&Analysis::Genres);
        let want_chords = requested.contains(&Analysis::Chords);
        let want_sections = requested.contains(&Analysis::SectionGenres);

        if !want_genres && !want_chords && !want_sections {
            return Report {
                schema_version: SCHEMA_VERSION,
                duration_seconds,
                provenance: self.provenance.clone(),
                results,
                errors,
            };
        }

        let outcome = self.analyze_all(audio, want_genres, want_chords, want_sections);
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
            provenance: self.provenance.clone(),
            results,
            errors,
        }
    }

    fn analyze_all(
        &self,
        audio: &Audio,
        want_genres: bool,
        want_chords: bool,
        want_sections: bool,
    ) -> AllOutcome {
        // The refined GGUF header is parsed once per request; the payload
        // was validated at load and the mapping is immutable, so no bundle
        // kind/config revalidation happens here.
        let refined_weights = match Weights::parse(&self.refined) {
            Ok(w) => w,
            Err(e) => {
                let msg = e.to_string();
                return AllOutcome {
                    genres: want_genres.then_some(Err(e_msg(msg.clone()))),
                    chords: want_chords.then_some(Err(e_msg(msg.clone()))),
                    sections: want_sections.then_some(Err(e_msg(msg))),
                };
            }
        };
        let duration = audio
            .duration_seconds()
            .max(1.0 / encoder::RATE as f64);

        let encode_layers =
            plan_encode_layers(want_genres, want_chords, want_sections, &self.genres_config.layers);

        // One shared encoder pass per request. Genres-only encodes just its
        // configured layers; anything with Chords or Sections encodes all 25
        // layers once. This Vec is the single owner: every branch below only
        // borrows it.
        let mono = audio.mono(encoder::RATE);
        let all_states =
            match encoder::encode_with_weights(&refined_weights, &mono, &encode_layers, self.threads) {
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
        // below must never suppress whole-song Genres. The genres header is
        // parsed lazily so an unrequested chords bundle can never fail it.
        let mut outcome = AllOutcome {
            genres: None,
            chords: None,
            sections: None,
        };
        let mut genres_weights_ok: Option<Weights<'_>> = None;
        let mut genres_unavailable: Option<String> = None;
        if want_genres || want_sections {
            match Weights::parse(&self.genres) {
                Ok(w) => {
                    if want_genres {
                        outcome.genres = Some(genre_scores(
                            &self.genres_config,
                            &w,
                            &genre_subset,
                            self.threads,
                        ));
                    }
                    genres_weights_ok = Some(w);
                }
                Err(e) => {
                    let msg = e.to_string();
                    outcome.genres = want_genres.then_some(Err(e_msg(msg.clone())));
                    genres_unavailable = Some(msg);
                }
            }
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
                    if want_sections && genres_unavailable.is_none() {
                        outcome.sections = Some(Err(e_msg(msg)));
                    } else if want_sections {
                        outcome.sections = Some(Err(e_msg(
                            genres_unavailable.clone().expect("genres failure"),
                        )));
                    }
                    return outcome;
                }
            }
        } else {
            None
        };

        if want_chords {
            let shared = shared_beats.as_ref().expect("beats for chords");
            outcome.chords = Some(self.chords_stage(
                &refined_weights,
                audio,
                &ChordsStages {
                    states: &all_states,
                    beats: &shared.beats,
                    downbeats: &shared.downbeats,
                    melody: &shared.melody,
                    duration,
                },
            ));
        }

        if want_sections {
            if let Some(genres_err) = genres_unavailable.clone() {
                outcome.sections = Some(Err(e_msg(format!(
                    "genres bundle unavailable for section scoring: {genres_err}"
                ))));
            } else {
                let shared = shared_beats.as_ref().expect("beats for sections");
                let genres_weights = genres_weights_ok.as_ref().expect("genres parsed");
                let capability = &self.section;
                outcome.sections = Some(self.sections_stage(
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
        }

        outcome
    }

    /// Chords stage on borrowed shared state. Harmony runs only here; a
    /// harmony failure fails just this branch. Key decoding is strict except
    /// for intentional no-beat short audio (fewer than two beats yields
    /// empty keys); any other key failure fails this branch instead of
    /// silently shipping chords with missing key data.
    fn chords_stage(
        &self,
        refined_weights: &Weights<'_>,
        audio: &Audio,
        stages: &ChordsStages<'_>,
    ) -> Result<serde_json::Value> {
        // Lazy chords header parse: genres-only requests never touch it.
        let chords_weights = Weights::parse(&self.chords)?;
        let harmony =
            annotations::harmony_logits(refined_weights, stages.states, self.threads)?;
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
        // Chords frontend keeps channel layout: stereo 25.6 kHz.
        let stereo = audio.stereo(25600);
        let values = chord_song::logits(&chords_weights, stereo, &info, self.threads)?;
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
        let refined_weights = Weights::parse(&self.refined)?;
        let sections =
            section::run(&refined_weights, &inputs, capability.decoding(), self.threads)?;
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
                out[f * encoder::WIDTH + c] =
                    half::f16::from_f32(sum / (hi - lo) as f32).to_f32();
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
    let mut paired: Vec<(&genres::Genre, f32)> = catalog.iter().zip(scores.iter().copied()).collect();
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

}
