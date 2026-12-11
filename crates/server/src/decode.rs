//! Pure-Rust audio decoding for `POST /v1/analyze`.
//!
//! Supported uploads: WAV (via `hound` fast path, also pure Rust), FLAC,
//! AAC in ADTS or in fragmented MP4 / M4A (via Symphonia with the minimal
//! `flac` + `aac` + `isomp4` + `wav` + `pcm` features). No FFmpeg, no network
//! fetches, no spooling to disk.
//!
//! Guarantees:
//! - The original channel count and sample rate are preserved; output is
//!   interleaved `f32` (`LRLR...` for stereo) with no resampling.
//! - The first decodable audio track wins; video / subtitle tracks in MP4 are
//!   skipped by attempting decoder construction in track order.
//! - Limits are enforced from *actual decoded sample counts*, never from
//!   container metadata (`n_frames`, headers, duration boxes). The one
//!   exception is truncation detection: a reliable nonzero FLAC STREAMINFO
//!   total is used as a completeness cross-check only.
//! - Unknown containers / codecs and unsupported AAC profiles map to
//!   [`DecodeError::Unsupported`] (HTTP 415); recognizable but corrupt or
//!   truncated streams map to [`DecodeError::Corrupt`] (HTTP 422), including
//!   non-EOF I/O failures mid-stream; exceeding the configured duration maps
//!   to [`DecodeError::TooLong`] (HTTP 413).

use std::io::Cursor;

/// Decoded PCM in the upload's native layout.
#[derive(Debug)]
pub struct DecodedAudio {
    /// Interleaved `f32` samples (`channels` values per frame).
    pub samples: Vec<f32>,
    /// Channel count from the decoded stream (not the container header).
    pub channels: usize,
    /// Sample rate in Hz from the decoded stream.
    pub rate: usize,
}

/// Decode failure, already classified for HTTP mapping.
#[derive(Debug, Clone)]
pub enum DecodeError {
    /// Unknown container/codec, or an AAC profile Symphonia cannot decode.
    /// Mapped to `415 unsupported_audio_codec`.
    Unsupported(String),
    /// Recognizable input that is corrupt or truncated. Mapped to HTTP 422.
    Corrupt(String),
    /// Decoded audio exceeds `max_duration_secs`. Mapped to HTTP 413.
    TooLong(String),
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsupported(msg) => write!(f, "unsupported audio codec: {msg}"),
            Self::Corrupt(msg) => write!(f, "unprocessable audio: {msg}"),
            Self::TooLong(msg) => write!(f, "audio too long: {msg}"),
        }
    }
}

impl std::error::Error for DecodeError {}

/// Decode an in-memory upload, taking ownership of the compressed bytes.
///
/// The buffer moves straight into the Symphonia `Cursor` (or the `hound`
/// reader) with no second copy of the upload. `filename_hint` (the multipart
/// filename, if any) only seeds Symphonia's format hint (extension); format
/// detection still sniffs the bytes. `max_duration_secs` of `0` disables the
/// duration bound (the server CLI always sets the documented default of
/// 900s unless overridden).
pub fn decode_bytes(
    data: Vec<u8>,
    filename_hint: Option<&str>,
    max_duration_secs: u64,
) -> Result<DecodedAudio, DecodeError> {
    if data.is_empty() {
        return Err(DecodeError::Corrupt("empty upload".into()));
    }
    if looks_like_wav(&data) {
        return decode_wav_hound(data, max_duration_secs);
    }
    decode_symphonia(data, filename_hint, max_duration_secs)
}

fn looks_like_wav(data: &[u8]) -> bool {
    // RIFF....WAVE. RF64/BW64 (`RF64....WAVE`) is rare for uploads; let those
    // fall through to Symphonia's RIFF demuxer instead of hound.
    data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == b"WAVE"
}

fn max_frames_for(rate: usize, max_duration_secs: u64) -> Option<u64> {
    if max_duration_secs == 0 || rate == 0 {
        return None;
    }
    max_duration_secs.checked_mul(rate as u64)
}

// ---------------------------------------------------------------------------
// WAV via hound (pure Rust).
// ---------------------------------------------------------------------------

fn decode_wav_hound(data: Vec<u8>, max_duration_secs: u64) -> Result<DecodedAudio, DecodeError> {
    let mut reader = hound::WavReader::new(Cursor::new(data)).map_err(map_hound_error)?;
    let spec = reader.spec();
    if spec.channels == 0 || spec.sample_rate == 0 || spec.bits_per_sample == 0 {
        return Err(DecodeError::Corrupt("invalid WAV format".into()));
    }
    let channels = spec.channels as usize;
    let rate = spec.sample_rate as usize;
    let max_frames = max_frames_for(rate, max_duration_secs);

    let mut samples = Vec::new();
    match spec.sample_format {
        hound::SampleFormat::Float => {
            for sample in reader.samples::<f32>() {
                let value = sample
                    .map_err(|e| DecodeError::Corrupt(format!("truncated WAV payload: {e}")))?;
                samples.push(value);
                if let Some(limit) = max_frames
                    && samples.len() / channels > limit as usize
                {
                    return Err(DecodeError::TooLong(format!(
                        "audio exceeds {max_duration_secs}s limit"
                    )));
                }
            }
        }
        hound::SampleFormat::Int => {
            if spec.bits_per_sample > 32 {
                return Err(DecodeError::Unsupported(format!(
                    "unsupported WAV bit depth: {}",
                    spec.bits_per_sample
                )));
            }
            let scale = ((1_u64 << (spec.bits_per_sample - 1)) as f32).recip();
            for sample in reader.samples::<i32>() {
                let value = sample
                    .map_err(|e| DecodeError::Corrupt(format!("truncated WAV payload: {e}")))?;
                samples.push(value as f32 * scale);
                if let Some(limit) = max_frames
                    && samples.len() / channels > limit as usize
                {
                    return Err(DecodeError::TooLong(format!(
                        "audio exceeds {max_duration_secs}s limit"
                    )));
                }
            }
        }
    }

    if samples.is_empty() || samples.len() % channels != 0 {
        return Err(DecodeError::Corrupt(
            "WAV payload has no audio frames".into(),
        ));
    }
    Ok(DecodedAudio {
        samples,
        channels,
        rate,
    })
}

fn map_hound_error(err: hound::Error) -> DecodeError {
    use hound::Error as H;
    match err {
        H::Unsupported | H::TooWide | H::InvalidSampleFormat => {
            DecodeError::Unsupported(format!("unsupported WAV encoding: {err}"))
        }
        // `FormatError` / `IoError` here mean the header claims WAV but the
        // body is corrupt or truncated.
        _ => DecodeError::Corrupt(format!("invalid WAV payload: {err}")),
    }
}

// ---------------------------------------------------------------------------
// FLAC / AAC / MP4 / fallback via Symphonia.
// ---------------------------------------------------------------------------

fn decode_symphonia(
    data: Vec<u8>,
    filename_hint: Option<&str>,
    max_duration_secs: u64,
) -> Result<DecodedAudio, DecodeError> {
    use symphonia::core::audio::{AudioBuffer, Signal};
    use symphonia::core::codecs::{CODEC_TYPE_FLAC, DecoderOptions};
    use symphonia::core::errors::Error as SymphoniaError;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;
    use symphonia::default::{get_codecs, get_probe};

    let mut hint = Hint::new();
    if let Some(name) = filename_hint
        && let Some(ext) = name.rsplit('.').next()
        && ext.len() <= 8
        && !ext.is_empty()
        && name.contains('.')
    {
        hint.with_extension(ext);
    }

    // The owned upload buffer moves straight into the media source: no
    // second copy of the compressed bytes.
    let source = MediaSourceStream::new(Box::new(Cursor::new(data)), Default::default());

    let probed = get_probe()
        .format(
            &hint,
            source,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|err| match err {
            SymphoniaError::IoError(io) => {
                DecodeError::Corrupt(format!("truncated audio header: {io}"))
            }
            SymphoniaError::Unsupported(what) => {
                DecodeError::Unsupported(format!("unsupported container: {what}"))
            }
            // Probe-time decode/limit failures mean the bytes claim a known
            // container but are malformed.
            SymphoniaError::DecodeError(_) | SymphoniaError::LimitError(_) => {
                DecodeError::Corrupt(format!("malformed audio header: {err}"))
            }
            _ => DecodeError::Unsupported(format!("unrecognized audio format: {err}")),
        })?;
    let mut format = probed.format;

    // Choose the first track a registered decoder can actually open. With the
    // minimal feature set, video/subtitle tracks in MP4 fail here and are
    // skipped; if none open, the upload is an unknown/unsupported codec.
    // For FLAC the demuxer reports STREAMINFO's total frame count, which is
    // kept as a truncation cross-check (duration is still enforced from
    // actually decoded frames only).
    let mut track_id = None;
    let mut decoder = None;
    let mut expected_frames: Option<u64> = None;
    let mut is_flac = false;
    let mut last_unsupported = String::from("no audio track found");
    for track in format.tracks().to_vec() {
        match get_codecs().make(&track.codec_params, &DecoderOptions::default()) {
            Ok(dec) => {
                track_id = Some(track.id);
                expected_frames = track.codec_params.n_frames;
                is_flac = track.codec_params.codec == CODEC_TYPE_FLAC;
                decoder = Some(dec);
                break;
            }
            Err(SymphoniaError::Unsupported(what)) => {
                last_unsupported = what.to_string();
                continue;
            }
            Err(SymphoniaError::DecodeError(what)) => {
                return Err(DecodeError::Corrupt(format!(
                    "undecodable audio track: {what}"
                )));
            }
            Err(err) => {
                last_unsupported = err.to_string();
                continue;
            }
        }
    }
    let (track_id, mut decoder) = match (track_id, decoder) {
        (Some(id), Some(dec)) => (id, dec),
        _ => {
            return Err(aac_or_unsupported(&last_unsupported));
        }
    };

    let mut samples: Vec<f32> = Vec::new();
    let mut channels: Option<usize> = None;
    let mut rate: Option<u32> = None;
    let mut total_frames: u64 = 0;

    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::ResetRequired) => continue,
            // Only a clean end-of-stream ends the loop. Any other I/O
            // failure (connection/file cut mid-packet, etc.) is corruption,
            // not EOF; `Interrupted` is transient and retried.
            Err(SymphoniaError::IoError(io)) => match io.kind() {
                std::io::ErrorKind::UnexpectedEof => break,
                std::io::ErrorKind::Interrupted => continue,
                _ => {
                    return Err(DecodeError::Corrupt(format!(
                        "unreadable audio stream: {io}"
                    )));
                }
            },
            Err(SymphoniaError::DecodeError(what)) => {
                return Err(DecodeError::Corrupt(format!("malformed packet: {what}")));
            }
            Err(SymphoniaError::LimitError(what)) => {
                return Err(DecodeError::Corrupt(format!("demuxer limit: {what}")));
            }
            Err(SymphoniaError::Unsupported(what)) => {
                return Err(aac_or_unsupported(what));
            }
            Err(SymphoniaError::SeekError(_)) => break,
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(buf) => buf,
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(SymphoniaError::Unsupported(what)) => {
                return Err(aac_or_unsupported(what));
            }
            Err(SymphoniaError::DecodeError(what)) => {
                return Err(DecodeError::Corrupt(format!("undecodable packet: {what}")));
            }
            Err(SymphoniaError::IoError(io)) => {
                return Err(DecodeError::Corrupt(format!("truncated packet: {io}")));
            }
            Err(err) => {
                return Err(DecodeError::Corrupt(format!("decode failure: {err}")));
            }
        };

        let spec = *decoded.spec();
        let cur_channels = spec.channels.count();
        let cur_rate = spec.rate;
        if cur_channels == 0 || cur_rate == 0 {
            return Err(DecodeError::Corrupt("decoder reported empty format".into()));
        }
        match (channels, rate) {
            (None, None) => {
                channels = Some(cur_channels);
                rate = Some(cur_rate);
            }
            (Some(ch), Some(r)) if ch == cur_channels && r == cur_rate => {}
            _ => {
                return Err(DecodeError::Corrupt(
                    "audio parameters changed mid-stream".into(),
                ));
            }
        }
        let rate_hz = rate.expect("rate set above") as usize;
        if let Some(limit) = max_frames_for(rate_hz, max_duration_secs)
            && total_frames > limit
        {
            return Err(DecodeError::TooLong(format!(
                "audio exceeds {max_duration_secs}s limit"
            )));
        }

        // Normalize every sample format through Symphonia's FromSample impls
        // into f32, then interleave. `convert` handles U8/U16/U24/U32,
        // S8/S16/S24/S32 and F32/F64 uniformly. The destination must have at
        // least the source capacity (not just `frames`).
        let frames = decoded.frames();
        if frames == 0 {
            continue;
        }
        let mut f32buf = AudioBuffer::<f32>::new(decoded.capacity() as u64, spec);
        decoded.convert(&mut f32buf);
        total_frames += frames as u64;
        if let Some(limit) = max_frames_for(rate_hz, max_duration_secs)
            && total_frames > limit
        {
            return Err(DecodeError::TooLong(format!(
                "audio exceeds {max_duration_secs}s limit"
            )));
        }
        samples.reserve(frames * cur_channels);
        for frame in 0..frames {
            for ch in 0..cur_channels {
                samples.push(f32buf.chan(ch)[frame]);
            }
        }
        // Hard backstop against OOM on adversarial headers even when duration
        // is unbounded: ~32M frames (~8min stereo at 192kHz) is plenty.
        if max_duration_secs == 0 && total_frames > 33_554_432 {
            return Err(DecodeError::TooLong(
                "audio exceeds decoder backstop".into(),
            ));
        }
    }

    match (channels, rate) {
        (Some(channels), Some(rate)) if !samples.is_empty() => {
            if incomplete_flac(expected_frames, total_frames, is_flac) {
                return Err(DecodeError::Corrupt(format!(
                    "truncated FLAC stream: decoded {total_frames} of {} frames",
                    expected_frames.unwrap_or(0)
                )));
            }
            Ok(DecodedAudio {
                samples,
                channels,
                rate: rate as usize,
            })
        }
        _ => Err(DecodeError::Corrupt(
            "stream contains no decodable audio frames".into(),
        )),
    }
}

/// STREAMINFO completeness check for FLAC: when the container advertises a
/// reliable nonzero total frame count, decoding fewer frames means the
/// stream was cut short. Duration limits are still enforced separately from
/// actually decoded frames; this only detects truncation.
fn incomplete_flac(expected_frames: Option<u64>, decoded_frames: u64, is_flac: bool) -> bool {
    is_flac && matches!(expected_frames, Some(n) if n > 0 && decoded_frames < n)
}

/// Symphonia reports unsupported AAC profiles (e.g. HE-AAC / xHE-AAC layers
/// the bundled decoder does not implement) as `Unsupported`; surface those
/// as 415 rather than 422 so callers can distinguish "re-encode" from
/// "re-upload". Unknown containers/codecs are 415 as well.
fn aac_or_unsupported(detail: &str) -> DecodeError {
    DecodeError::Unsupported(detail.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav_fixture(channels: u16, rate: u32, frames: usize) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels,
            sample_rate: rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut writer = hound::WavWriter::new(&mut cursor, spec).unwrap();
            for i in 0..frames * channels as usize {
                let phase = i as f32 / rate as f32 * 440.0 * std::f32::consts::TAU;
                writer
                    .write_sample((phase.sin() * 10_000.0) as i16)
                    .unwrap();
            }
            writer.finalize().unwrap();
        }
        cursor.into_inner()
    }

    #[test]
    fn wav_roundtrip_preserves_layout() {
        let bytes = wav_fixture(2, 44_100, 1_000);
        let decoded = decode_bytes(bytes, Some("up.wav"), 900).unwrap();
        assert_eq!(decoded.channels, 2);
        assert_eq!(decoded.rate, 44_100);
        assert_eq!(decoded.samples.len(), 2_000);
        assert!(decoded.samples.iter().all(|v| v.abs() <= 1.0));
    }

    #[test]
    fn wav_mono_rate_preserved() {
        let bytes = wav_fixture(1, 8_000, 400);
        let decoded = decode_bytes(bytes, Some("a.wav"), 900).unwrap();
        assert_eq!((decoded.channels, decoded.rate), (1, 8_000));
        assert_eq!(decoded.samples.len(), 400);
    }

    #[test]
    fn truncated_wav_is_422() {
        let mut bytes = wav_fixture(1, 16_000, 500);
        bytes.truncate(bytes.len() / 2);
        match decode_bytes(bytes, Some("cut.wav"), 900) {
            Err(DecodeError::Corrupt(_)) => {}
            other => panic!("expected corrupt, got {other:?}"),
        }
    }

    #[test]
    fn unknown_bytes_are_415() {
        match decode_bytes(b"not audio at all".to_vec(), Some("x.bin"), 900) {
            Err(DecodeError::Unsupported(_)) => {}
            other => panic!("expected unsupported, got {other:?}"),
        }
    }

    #[test]
    fn empty_upload_is_422() {
        match decode_bytes(Vec::new(), None, 900) {
            Err(DecodeError::Corrupt(_)) => {}
            other => panic!("expected corrupt, got {other:?}"),
        }
    }

    #[test]
    fn duration_bound_uses_actual_frames() {
        // 2s of audio with a 1s bound must fail even though the WAV header is
        // well-formed (i.e. the bound counts decoded frames, not metadata).
        let bytes = wav_fixture(1, 8_000, 16_000);
        match decode_bytes(bytes, Some("long.wav"), 1) {
            Err(DecodeError::TooLong(_)) => {}
            other => panic!("expected too-long, got {other:?}"),
        }
    }

    #[test]
    fn symphonia_fallback_decodes_wav_without_trusting_metadata() {
        // Force the Symphonia path (RIFF demuxer + PCM decoder) on bytes the
        // hound fast path would also accept. This exercises the same packet
        // loop used for FLAC/AAC/MP4: track choice, incremental frame
        // counting, and f32 interleaving.
        let bytes = wav_fixture(2, 22_050, 2_000);
        let decoded = decode_symphonia(bytes, Some("up.wav"), 900).unwrap();
        assert_eq!(decoded.channels, 2);
        assert_eq!(decoded.rate, 22_050);
        assert_eq!(decoded.samples.len(), 4_000);
        // Same bytes through the public entry point (hound fast path) agree
        // on layout.
        let fast = decode_bytes(wav_fixture(2, 22_050, 2_000), Some("up.wav"), 900).unwrap();
        assert_eq!((fast.channels, fast.rate), (decoded.channels, decoded.rate));
        assert_eq!(fast.samples.len(), decoded.samples.len());
    }

    #[test]
    fn symphonia_duration_bound_counts_frames() {
        let bytes = wav_fixture(1, 8_000, 16_000);
        match decode_symphonia(bytes, Some("long.wav"), 1) {
            Err(DecodeError::TooLong(_)) => {}
            other => panic!("expected too-long, got {other:?}"),
        }
    }

    #[test]
    fn flac_completeness_needs_reliable_nonzero_total() {
        // Fewer decoded frames than advertised means truncation.
        assert!(incomplete_flac(Some(88_200), 8_192, true));
        // Exact or excess counts are fine (decoders may emit priming/padding).
        assert!(!incomplete_flac(Some(88_200), 88_200, true));
        assert!(!incomplete_flac(Some(88_200), 90_112, true));
        // Unknown (None) or zero totals are not reliable: never flag.
        assert!(!incomplete_flac(None, 0, true));
        assert!(!incomplete_flac(None, 8_192, true));
        assert!(!incomplete_flac(Some(0), 0, true));
        // Non-FLAC codecs (e.g. AAC, whose sample count includes encoder
        // delay/padding) never use this check.
        assert!(!incomplete_flac(Some(89_224), 8_192, false));
    }
}
