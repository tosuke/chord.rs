use gguf_rs_lib::{
    prelude::{GGUFFileReader, Metadata},
    tensor::{TensorInfo, TensorType},
};
use std::{
    borrow::Cow,
    collections::HashMap,
    error::Error,
    io::Cursor,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Dtype {
    F32,
    F16,
}

impl Dtype {
    pub fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }
}

/// A borrowed, dtype-tagged tensor view. This is the in-memory view type used
/// across the graph builders; SafeTensors files are only read at the CLI
/// debug-command boundary and converted into this type on load.
/// (Checkpoint conversion itself lives in tools/convert_to_gguf.py.)
pub struct TensorView<'a> {
    dtype: Dtype,
    shape: Vec<usize>,
    data: &'a [u8],
}

impl<'a> TensorView<'a> {
    pub fn new(dtype: Dtype, shape: Vec<usize>, data: &'a [u8]) -> Result<Self> {
        let elements = shape
            .iter()
            .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
            .ok_or("tensor shape overflow")?;
        let expected = elements
            .checked_mul(dtype.bytes())
            .ok_or("tensor size overflow")?;
        if data.len() != expected {
            return Err(format!(
                "unexpected tensor data length: got {}, want {expected}",
                data.len()
            )
            .into());
        }
        Ok(Self { dtype, shape, data })
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Decoded F32 values regardless of storage dtype. Used where the graph
    /// builder does F32 math on the host (mel filters, etc.).
    pub fn as_f32(&self) -> Vec<f32> {
        match self.dtype {
            Dtype::F32 => self
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect(),
            Dtype::F16 => self
                .data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| half::f16::from_le_bytes(*v).to_f32())
                .collect(),
        }
    }

    /// Matching ggml dtype tag for uploads preserving storage dtype.
    pub fn ggml_dtype(&self) -> crate::ggml::ggml_type {
        use crate::ggml::{GGML_TYPE_F16, GGML_TYPE_F32};
        match self.dtype {
            Dtype::F32 => GGML_TYPE_F32,
            Dtype::F16 => GGML_TYPE_F16,
        }
    }
}

/// Self-contained bundle format version written by tools/convert_to_gguf.py.
/// Bundles embed the JSON config (plus the Chords decoder) and the upstream
/// source repo/revision/commit as GGUF key-value metadata alongside the
/// weights. `tsumugi-genres.gguf` holds config+weights, `tsumugi-chords.gguf`
/// holds config+decoder+weights, and `sheetsage2-refined.gguf` holds
/// config+encoder+all heads. The schema keys are neutral (`bundle.*`); only
/// the SheetSage2-specific head map lives under `sheetsage2.*`. The refined
/// encoder tensors stay unprefixed; the beat/melody/harmony/key inference
/// heads live under the `beat.`, `melody.`, `harmony.` and `key.` tensor
/// namespaces and the section head under `section.` (with
/// `section.priors.*` F32); the mapping is recorded in `sheetsage2.heads`.
/// The refined bundle reports `general.architecture=sheetsage2` (the base
/// architecture) with `general.name=SheetSage2-Refined` (this fine-tune).
pub const BUNDLE_FORMAT_VERSION: u32 = 1;
pub const KEY_BUNDLE: &str = "bundle.kind";
pub const KEY_FORMAT: &str = "bundle.format_version";
pub const KEY_REPO: &str = "bundle.source_repo";
pub const KEY_REVISION: &str = "bundle.source_revision";
pub const KEY_COMMIT: &str = "bundle.source_commit";
pub const KEY_CONFIG: &str = "bundle.config";
pub const KEY_DECODER: &str = "bundle.decoder";
pub const KEY_HEADS: &str = "sheetsage2.heads";
/// Provenance for each bundled input (`bundle.safetensors_metadata`). For the
/// refined bundle this holds the per-head safetensors metadata; the section
/// model config lives at nested `section.config` as the upstream JSON string.
pub const KEY_METADATA: &str = "bundle.safetensors_metadata";

/// Tensor namespace prefixes inside a `refined` bundle.
pub const REFINED_BEAT_PREFIX: &str = "beat.";
pub const REFINED_MELODY_PREFIX: &str = "melody.";
pub const REFINED_HARMONY_PREFIX: &str = "harmony.";
pub const REFINED_KEY_PREFIX: &str = "key.";
/// Embedded section head namespace inside a unified `sheetsage2-refined`
/// bundle (`section.*`, including `section.priors.*` F32). The registry entry
/// lives in `sheetsage2.heads` as `section: {prefix:"section.",source:basename}`.
pub const REFINED_SECTION_PREFIX: &str = "section.";
/// GGUF-only weights. There is no SafeTensors fallback and no split-file
/// layout: every model input is a self-contained distribution bundle that
/// embeds its config (plus the Chords decoder) as GGUF metadata;
/// see `bundle_kind`.
///
/// Once-parsed bundle directory. The GGUF header (metadata plus tensor
/// descriptors) is parsed exactly once per bundle at [`Engine::load`] time
/// into an owned [`Index`]; every request then borrows that index through
/// [`Weights::from_index`] with the still-mapped bytes. [`Weights::parse`]
/// stays for one-shot CLI/debug uses and simply owns its index inline.
///
/// Crate-private: only the engine owns indices; model callers and the CLI
/// keep using [`Weights`]. The owned mapping plus its index travel together
/// as engine state, never as separate public pieces.
#[derive(Clone, Debug)]
pub(crate) struct Index {
    metadata: Metadata,
    tensors: Vec<TensorInfo>,
    // O(1) by-name lookup mirroring `GGUFFileReader::tensor_name_index`:
    // positions into `tensors`, so the request hot path never scans.
    by_name: HashMap<String, usize>,
    data_offset: u64,
}

impl Index {
    /// Parse the GGUF header once and retain owned metadata plus tensor
    /// descriptors. The tensor payload stays in the caller-owned mapping;
    /// only the small directory is cloned out of the reader.
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self> {
        if !bytes.starts_with(b"GGUF") {
            return Err("expected a GGUF file".into());
        }
        let reader = GGUFFileReader::new(Cursor::new(bytes))?;
        let tensors = reader.tensor_infos().to_vec();
        let mut by_name = HashMap::with_capacity(tensors.len());
        for (position, info) in tensors.iter().enumerate() {
            by_name.entry(info.name().to_string()).or_insert(position);
        }
        Ok(Self {
            metadata: reader.metadata().clone(),
            tensors,
            by_name,
            data_offset: reader.tensor_data_offset(),
        })
    }

    /// Borrowed GGUF metadata retained from load time.
    pub(crate) fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// File offset where the tensor payload begins.
    pub(crate) fn tensor_data_offset(&self) -> u64 {
        self.data_offset
    }

    /// Descriptor lookup without re-parsing the header.
    pub(crate) fn get_tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).and_then(|&position| self.tensors.get(position))
    }

    /// Number of tensors recorded in the bundle.
    pub(crate) fn tensor_count(&self) -> usize {
        self.tensors.len()
    }
}

pub struct Weights<'a> {
    index: Cow<'a, Index>,
    bytes: &'a [u8],
}

impl<'a> Weights<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        Ok(Self {
            index: Cow::Owned(Index::parse(bytes)?),
            bytes,
        })
    }

    /// Borrow a load-time [`Index`] with the still-mapped bytes. This is
    /// the request hot-path constructor: no header re-parse, just a borrow
    /// of the immutable bundle directory plus its mapping.
    pub(crate) fn from_index(index: &'a Index, bytes: &'a [u8]) -> Self {
        Self {
            index: Cow::Borrowed(index),
            bytes,
        }
    }

    pub fn tensor(&self, name: &str, shape: &[i64]) -> Result<TensorView<'a>> {
        let info = self
            .index
            .get_tensor_info(name)
            .ok_or_else(|| format!("missing GGUF tensor {name}"))?;
        let shape: Vec<usize> = shape
            .iter()
            .map(|&d| usize::try_from(d))
            .collect::<std::result::Result<_, _>>()?;
        let expected_dims = shape
            .iter()
            .rev()
            .map(|&d| d as u64)
            .chain(std::iter::repeat(1));
        // Older GGUF files can omit higher singleton dimensions.
        let is_f16 = info.tensor_type() == TensorType::F16;
        if !(info.tensor_type() == TensorType::F32 || is_f16)
            || !info
                .shape()
                .dims()
                .iter()
                .copied()
                .chain(std::iter::repeat(1))
                .take(4)
                .eq(expected_dims.take(4))
        {
            return Err(format!("unexpected dtype or shape for GGUF tensor {name}").into());
        }
        let dtype = if is_f16 { Dtype::F16 } else { Dtype::F32 };
        let length = shape
            .iter()
            .try_fold(dtype.bytes(), |acc, &d| acc.checked_mul(d))
            .ok_or("GGUF tensor size overflow")?;
        let offset = usize::try_from(self.index.tensor_data_offset())?
            .checked_add(usize::try_from(info.data_offset())?)
            .ok_or("GGUF tensor offset overflow")?;
        let end = offset
            .checked_add(length)
            .ok_or("GGUF tensor offset overflow")?;
        let data = self.bytes.get(offset..end).ok_or("truncated GGUF tensor")?;
        TensorView::new(dtype, shape, data)
    }

    fn metadata_string(&self, key: &str) -> Option<String> {
        self.index.metadata().get_string(key).map(str::to_string)
    }

    /// Bundle kind recorded in `bundle.kind`. Every model file the runtime
    /// opens is a self-contained distribution bundle.
    pub fn bundle_kind(&self) -> Option<String> {
        self.metadata_string(KEY_BUNDLE)
    }

    /// Embedded JSON config for bundle files (`bundle.config`).
    pub fn bundle_config(&self) -> Result<String> {
        self.metadata_string(KEY_CONFIG)
            .ok_or_else(|| "GGUF bundle is missing bundle.config".into())
    }

    /// Embedded Chords decoder JSON for `tsumugi-chords` bundles.
    pub fn bundle_decoder(&self) -> Result<String> {
        self.metadata_string(KEY_DECODER)
            .ok_or_else(|| "GGUF bundle is missing bundle.decoder".into())
    }

    /// Validates the bundle kind and format version, returning the kind.
    pub fn check_bundle(&self, want: &str) -> Result<Option<String>> {
        let Some(kind) = self.bundle_kind() else {
            return Ok(None);
        };
        if kind != want {
            return Err(format!("expected a {want} GGUF bundle, found {kind}").into());
        }
        match self.index.metadata().get(KEY_FORMAT) {
            Some(value) => {
                let version = value
                    .as_u64()
                    .or_else(|| value.as_i64().and_then(|v| u64::try_from(v).ok()));
                if version != Some(u64::from(BUNDLE_FORMAT_VERSION)) {
                    return Err(format!(
                        "unsupported {want} bundle format version {version:?} (want {})",
                        BUNDLE_FORMAT_VERSION
                    )
                    .into());
                }
            }
            None => return Err(format!("GGUF bundle is missing {KEY_FORMAT}").into()),
        }
        Ok(Some(kind))
    }

    /// Upstream provenance recorded at conversion time.
    pub fn bundle_source(&self) -> (String, String, String) {
        (
            self.metadata_string(KEY_REPO).unwrap_or_default(),
            self.metadata_string(KEY_REVISION).unwrap_or_default(),
            self.metadata_string(KEY_COMMIT).unwrap_or_default(),
        )
    }

    /// Embedded SheetSage2 head map (`sheetsage2.heads`), if present.
    pub fn bundle_heads(&self) -> Option<String> {
        self.metadata_string(KEY_HEADS)
    }

    /// Embedded per-input provenance (`bundle.safetensors_metadata`), if present.
    /// For the refined bundle the section model config is nested here as
    /// `section.config` (upstream JSON string verbatim).
    pub fn bundle_safetensors_metadata(&self) -> Option<String> {
        self.metadata_string(KEY_METADATA)
    }

    /// Whether a tensor name exists in the bundle.
    pub fn has_tensor(&self, name: &str) -> bool {
        self.index.get_tensor_info(name).is_some()
    }

    /// Bundle format version (`bundle.format_version`), if present.
    pub fn bundle_format_version(&self) -> Option<u64> {
        self.index.metadata().get(KEY_FORMAT).and_then(|value| {
            value
                .as_u64()
                .or_else(|| value.as_i64().and_then(|v| u64::try_from(v).ok()))
        })
    }

    /// Number of tensors in the file.
    pub fn tensor_count(&self) -> usize {
        self.index.tensor_count()
    }

    /// GGUF `general.architecture` (e.g. `sheetsage2` for the base encoder
    /// architecture; the fine-tune identity lives in `general.name`).
    pub fn general_architecture(&self) -> Option<String> {
        self.metadata_string("general.architecture")
    }

    /// GGUF `general.name` (e.g. `SheetSage2-Refined` for this fine-tune).
    pub fn general_name(&self) -> Option<String> {
        self.metadata_string("general.name")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gguf_rs_lib::builder::GGUFBuilder;
    use gguf_rs_lib::format::MetadataValue;

    fn build_bundle(
        kind: &str,
        config: &str,
        decoder: Option<&str>,
        tensors: Vec<(&str, Vec<usize>, Vec<f32>)>,
    ) -> Vec<u8> {
        let mut builder = GGUFBuilder::new()
            .add_metadata(
                "general.architecture",
                MetadataValue::String("test".to_string()),
            )
            .add_metadata(KEY_BUNDLE, MetadataValue::String(kind.to_string()))
            .add_metadata(KEY_FORMAT, MetadataValue::U32(BUNDLE_FORMAT_VERSION))
            .add_metadata(KEY_REPO, MetadataValue::String("test/repo".to_string()))
            .add_metadata(KEY_REVISION, MetadataValue::String("main".to_string()))
            .add_metadata(KEY_COMMIT, MetadataValue::String("abc123".to_string()))
            .add_metadata(KEY_CONFIG, MetadataValue::String(config.to_string()));
        if let Some(decoder) = decoder {
            builder = builder.add_metadata(KEY_DECODER, MetadataValue::String(decoder.to_string()));
        }
        for (name, dims, values) in tensors {
            builder = builder
                .add_f32_tensor(name, dims.into_iter().map(|d| d as u64).collect(), values)
                .expect("tensor");
        }
        let (bytes, _) = builder.build_to_bytes().expect("build");
        bytes
    }

    #[test]
    fn genres_bundle_config_roundtrip() {
        let config = r#"{"weights":"genres.safetensors","genres":[]}"#;
        let bytes = build_bundle(
            "tsumugi-genres",
            config,
            None,
            vec![("member0.queries", vec![2, 2], vec![1.0, 2.0, 3.0, 4.0])],
        );
        let weights = Weights::parse(&bytes).expect("parse");
        assert_eq!(
            weights
                .check_bundle("tsumugi-genres")
                .expect("check")
                .as_deref(),
            Some("tsumugi-genres")
        );
        assert_eq!(weights.bundle_config().expect("config"), config);
        assert!(weights.bundle_decoder().is_err());
        let (repo, revision, commit) = weights.bundle_source();
        assert_eq!(
            (repo.as_str(), revision.as_str(), commit.as_str()),
            ("test/repo", "main", "abc123")
        );
        let view = weights.tensor("member0.queries", &[2, 2]).expect("tensor");
        assert_eq!(view.shape(), &[2, 2]);
    }

    #[test]
    fn chords_bundle_decoder_roundtrip() {
        let decoder = r#"{"qualities":[]}"#;
        let bytes = build_bundle(
            "tsumugi-chords",
            r#"{"chord_tracker":{"model":"x"}}"#,
            Some(decoder),
            vec![("chord_token", vec![4], vec![0.0; 4])],
        );
        let weights = Weights::parse(&bytes).expect("parse");
        assert_eq!(
            weights
                .check_bundle("tsumugi-chords")
                .expect("check")
                .as_deref(),
            Some("tsumugi-chords")
        );
        assert_eq!(weights.bundle_decoder().expect("decoder"), decoder);
    }

    #[test]
    fn bundle_kind_mismatch_is_rejected() {
        let bytes = build_bundle("tsumugi-genres", "{}", None, vec![]);
        let weights = Weights::parse(&bytes).expect("parse");
        assert!(weights.check_bundle("tsumugi-chords").is_err());
    }

    #[test]
    fn bundle_without_kind_is_rejected() {
        // Files without `bundle.kind` are not distribution bundles; the
        // runtime refuses them instead of guessing another layout.
        let builder = GGUFBuilder::new().add_metadata(
            "general.architecture",
            MetadataValue::String("test".to_string()),
        );
        let (bytes, _) = builder
            .add_f32_tensor("w", vec![1], vec![1.0])
            .expect("tensor")
            .build_to_bytes()
            .expect("build");
        let weights = Weights::parse(&bytes).expect("parse");
        assert_eq!(weights.bundle_kind(), None);
        assert!(
            weights
                .check_bundle("tsumugi-genres")
                .expect("check")
                .is_none()
        );
    }

    #[test]
    fn index_parse_matches_weights_view() {
        // The load-time directory carries the same metadata and tensor
        // descriptors as a one-shot parse, so request views built with
        // `from_index` need no header re-parse.
        let config = r#"{"weights":"genres.safetensors","genres":[]}"#;
        let bytes = build_bundle(
            "tsumugi-genres",
            config,
            None,
            vec![
                ("member0.queries", vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]),
                ("member1.queries", vec![2], vec![5.0, 6.0]),
            ],
        );
        let index = Index::parse(&bytes).expect("index");
        assert_eq!(index.tensor_count(), 2);
        // The by-name map resolves every retained descriptor, so lookups
        // stay O(1) like the reader's own name index instead of scanning.
        for name in ["member0.queries", "member1.queries"] {
            assert!(index.get_tensor_info(name).is_some(), "missing {name}");
        }
        assert!(index.get_tensor_info("missing").is_none());
        let borrowed = Weights::from_index(&index, &bytes);
        assert_eq!(borrowed.tensor_count(), 2);
        assert!(borrowed.has_tensor("member0.queries"));
        assert!(borrowed.has_tensor("member1.queries"));
        assert_eq!(borrowed.bundle_config().expect("config"), config);
        assert_eq!(
            borrowed
                .check_bundle("tsumugi-genres")
                .expect("check")
                .as_deref(),
            Some("tsumugi-genres")
        );
        let view = borrowed.tensor("member0.queries", &[2, 2]).expect("tensor");
        assert_eq!(view.shape(), &[2, 2]);
        assert_eq!(view.as_f32(), vec![1.0, 2.0, 3.0, 4.0]);
        // A one-shot parse over the same bytes agrees on the payload.
        let owned = Weights::parse(&bytes).expect("parse");
        assert_eq!(
            owned
                .tensor("member0.queries", &[2, 2])
                .expect("tensor")
                .as_f32(),
            view.as_f32()
        );
    }

    #[test]
    fn index_rejects_non_gguf() {
        assert!(Index::parse(b"not gguf").is_err());
        assert!(Index::parse(&[]).is_err());
    }

    #[test]
    fn index_is_send_sync() {
        // The engine shares owned directories across HTTP worker threads;
        // views only borrow the index plus the mapping.
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Index>();
        fn assert_send<T: Send>() {}
        assert_send::<Weights<'static>>();
    }
}
