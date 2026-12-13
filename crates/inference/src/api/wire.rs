use super::PreparedAnalysis;
use std::io::{self, Read, Write};

const WANT_GENRES: u8 = 1 << 0;
const WANT_CHORDS: u8 = 1 << 1;
const WANT_SECTIONS: u8 = 1 << 2;
const HAS_MONO: u8 = 1 << 3;
const HAS_STEREO: u8 = 1 << 4;
const KNOWN_FLAGS: u8 = WANT_GENRES | WANT_CHORDS | WANT_SECTIONS | HAS_MONO | HAS_STEREO;
const SAMPLES_PER_CHUNK: usize = 4096;
const BYTES_PER_CHUNK: usize = SAMPLES_PER_CHUNK * size_of::<f32>();

impl PreparedAnalysis {
    /// Write a compact little-endian representation for the trusted
    /// same-binary worker pipe. PCM is streamed in fixed-size chunks.
    pub fn write_to(&self, writer: &mut impl Write) -> io::Result<()> {
        let flags = u8::from(self.want_genres) * WANT_GENRES
            | u8::from(self.want_chords) * WANT_CHORDS
            | u8::from(self.want_sections) * WANT_SECTIONS
            | u8::from(self.mono_24k.is_some()) * HAS_MONO
            | u8::from(self.stereo_25k6.is_some()) * HAS_STEREO;
        writer.write_all(&[flags])?;
        writer.write_all(&self.duration_seconds.to_le_bytes())?;
        if let Some(mono) = self.mono_24k.as_deref() {
            write_samples(writer, mono)?;
        }
        if let Some([left, right]) = self.stereo_25k6.as_ref() {
            write_samples(writer, left)?;
            write_samples(writer, right)?;
        }
        Ok(())
    }

    /// Read the trusted same-binary representation. Every length is checked
    /// for platform and allocation overflow; a partial header or PCM chunk
    /// returns `UnexpectedEof` from `read_exact`.
    pub fn read_from(reader: &mut impl Read) -> io::Result<Self> {
        let mut byte = [0; 1];
        reader.read_exact(&mut byte)?;
        let flags = byte[0];
        if flags & !KNOWN_FLAGS != 0 {
            return Err(invalid_data("unknown prepared-analysis flags"));
        }
        let mut duration = [0; size_of::<f64>()];
        reader.read_exact(&mut duration)?;
        let duration_seconds = f64::from_le_bytes(duration);
        let mono_24k = if flags & HAS_MONO != 0 {
            Some(read_samples(reader)?)
        } else {
            None
        };
        let stereo_25k6 = if flags & HAS_STEREO != 0 {
            Some([read_samples(reader)?, read_samples(reader)?])
        } else {
            None
        };
        Ok(Self {
            want_genres: flags & WANT_GENRES != 0,
            want_chords: flags & WANT_CHORDS != 0,
            want_sections: flags & WANT_SECTIONS != 0,
            duration_seconds,
            mono_24k,
            stereo_25k6,
        })
    }
}

fn write_samples(writer: &mut impl Write, samples: &[f32]) -> io::Result<()> {
    let count = u64::try_from(samples.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "PCM vector is too long"))?;
    writer.write_all(&count.to_le_bytes())?;

    let mut bytes = [0; BYTES_PER_CHUNK];
    for chunk in samples.chunks(SAMPLES_PER_CHUNK) {
        let byte_len = chunk.len() * size_of::<f32>();
        for (sample, encoded) in chunk.iter().zip(bytes[..byte_len].chunks_exact_mut(4)) {
            encoded.copy_from_slice(&sample.to_le_bytes());
        }
        writer.write_all(&bytes[..byte_len])?;
    }
    Ok(())
}

fn read_samples(reader: &mut impl Read) -> io::Result<Vec<f32>> {
    let mut length = [0; size_of::<u64>()];
    reader.read_exact(&mut length)?;
    let count = usize::try_from(u64::from_le_bytes(length))
        .map_err(|_| invalid_data("PCM vector length does not fit this platform"))?;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(count)
        .map_err(|_| invalid_data("PCM vector length exceeds available address space"))?;

    let mut bytes = [0; BYTES_PER_CHUNK];
    let mut remaining = count;
    while remaining > 0 {
        let chunk_count = remaining.min(SAMPLES_PER_CHUNK);
        let byte_len = chunk_count * size_of::<f32>();
        reader.read_exact(&mut bytes[..byte_len])?;
        samples.extend(
            bytes[..byte_len]
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])),
        );
        remaining -= chunk_count;
    }
    Ok(samples)
}

fn invalid_data(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> PreparedAnalysis {
        PreparedAnalysis {
            want_genres: true,
            want_chords: true,
            want_sections: false,
            duration_seconds: f64::from_bits(0x4009_21fb_5444_2d18),
            mono_24k: Some(vec![
                0.0,
                -0.0,
                f32::from_bits(1),
                f32::from_bits(0x3f12_3456),
            ]),
            stereo_25k6: Some([vec![0.25, -0.5], Vec::new()]),
        }
    }

    fn sample_bits(samples: &[f32]) -> Vec<u32> {
        samples.iter().map(|sample| sample.to_bits()).collect()
    }

    #[test]
    fn prepared_pcm_roundtrips_exactly() {
        let original = sample();
        let mut encoded = Vec::new();
        original.write_to(&mut encoded).unwrap();
        let decoded = PreparedAnalysis::read_from(&mut encoded.as_slice()).unwrap();

        assert_eq!(decoded.want_genres, original.want_genres);
        assert_eq!(decoded.want_chords, original.want_chords);
        assert_eq!(decoded.want_sections, original.want_sections);
        assert_eq!(
            decoded.duration_seconds.to_bits(),
            original.duration_seconds.to_bits()
        );
        assert_eq!(
            sample_bits(decoded.mono_24k.as_deref().unwrap()),
            sample_bits(original.mono_24k.as_deref().unwrap())
        );
        let decoded_stereo = decoded.stereo_25k6.as_ref().unwrap();
        let original_stereo = original.stereo_25k6.as_ref().unwrap();
        assert_eq!(
            sample_bits(&decoded_stereo[0]),
            sample_bits(&original_stereo[0])
        );
        assert_eq!(
            sample_bits(&decoded_stereo[1]),
            sample_bits(&original_stereo[1])
        );

        let mut reencoded = Vec::new();
        decoded.write_to(&mut reencoded).unwrap();
        assert_eq!(reencoded, encoded);
    }

    #[test]
    fn absent_pcm_roundtrips_as_absent() {
        let original = PreparedAnalysis {
            want_genres: false,
            want_chords: false,
            want_sections: true,
            duration_seconds: 0.0,
            mono_24k: None,
            stereo_25k6: None,
        };
        let mut encoded = Vec::new();
        original.write_to(&mut encoded).unwrap();
        let decoded = PreparedAnalysis::read_from(&mut encoded.as_slice()).unwrap();
        assert!(decoded.mono_24k.is_none());
        assert!(decoded.stereo_25k6.is_none());
        assert_eq!(decoded.want_sections, original.want_sections);
    }

    #[test]
    fn truncated_prepared_input_returns_unexpected_eof() {
        let mut encoded = Vec::new();
        sample().write_to(&mut encoded).unwrap();
        for length in [0, encoded.len() - 1] {
            let error = PreparedAnalysis::read_from(&mut &encoded[..length])
                .err()
                .expect("truncated input must fail");
            assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
        }
    }
}
