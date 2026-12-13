//! `tsumugi-ggml` inference library.
//!
//! The binary (`src/main.rs`) preserves the existing CLI surface. The
//! server path uses [`api::Engine`] with shared encoder states, independent
//! per-analysis branches, and embedded section phrase decoding plus
//! per-section genre scoring.
//!
//! SheetSage2-Refined pieces live under [`refined`] (section, encoder,
//! beat/time, annotations, frame/key heads); Tsumugi heads (`genres`,
//! `chords` plus the chord stack) stay top-level. Generic graph helpers
//! (`ggml`, `graph`, `numerics`) stay crate-private.

pub mod api;
pub mod audio;
pub mod chord_decode;
pub mod chord_front;
pub mod chord_song;
pub mod chord_stack;
pub mod chords;
pub mod genres;
pub mod progress;
pub mod refined;
// ggml/graph are build/runner internals shared across modules in this crate.
// They stay crate-private; the CLI and server only use the typed wrappers.
mod ggml;
mod graph;
// Dedicated single-thread GGML executor owning the resident runtime.
// Crate-private: only `api::Engine` uses it; no public API change.
mod worker;
mod timings;
// CPU probability helpers shared by beat/chord/annotation/section decoders.
// Crate-private by design: no broad public utilities.
pub(crate) mod numerics;
pub mod weights;
