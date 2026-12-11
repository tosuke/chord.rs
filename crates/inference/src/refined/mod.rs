//! SheetSage2-Refined bundle pieces shared by the server engine and CLI.
//!
//! The unified `sheetsage2-refined.gguf` bundle holds the encoder
//! (unprefixed tensors) plus the beat/melody/harmony/key heads under their
//! `beat.`/`melody.`/`harmony.`/`key.` namespaces and the section
//! head under `section.` (including `section.priors.*` F32). The head map
//! lives in `sheetsage2.heads`, the section model config in nested
//! `bundle.safetensors_metadata` (`section.config` upstream JSON string) and
//! the section decoding weights in `bundle.config`'s
//! `section_tracker.decoding`.
//!
//! Public boundaries are explicit: the engine uses [`annotations`],
//! [`section`] and [`encoder`]; beat tracking stays behind
//! [`beat_decode`] / [`beat_timing`]; frame/key graphs stay behind
//! [`frame_head`] / [`key_head`]. Generic helpers (`crate::numerics`,
//! `crate::ggml`, `crate::graph`) are crate-private and never re-exported
//! here.

pub mod annotations;
pub mod beat_decode;
pub mod beat_timing;
pub mod encoder;
pub mod frame_head;
pub mod key_head;
pub mod section;
