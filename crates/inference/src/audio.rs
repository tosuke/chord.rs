use std::{error::Error, path::Path};
type Result<T> = std::result::Result<T, Box<dyn Error>>;

pub struct Audio {
    samples: Vec<f32>,
    channels: usize,
    rate: usize,
}

impl Audio {
    /// In-memory interleaved PCM used by the server library path.
    /// `samples` are channel-interleaved (`channels` values per frame).
    pub fn from_interleaved(
        samples: Vec<f32>,
        channels: usize,
        rate: usize,
    ) -> std::result::Result<Self, Box<dyn Error>> {
        if channels == 0 || rate == 0 {
            return Err("expected nonzero channels and sample rate".into());
        }
        if !samples.len().is_multiple_of(channels) {
            return Err("interleaved samples must be a multiple of channels".into());
        }
        if samples.iter().any(|v| !v.is_finite()) {
            return Err("interleaved samples must be finite".into());
        }
        Ok(Self {
            samples,
            channels,
            rate,
        })
    }

    /// Duration in seconds derived from the stored layout.
    pub fn duration_seconds(&self) -> f64 {
        if self.channels == 0 || self.rate == 0 {
            return 0.0;
        }
        self.samples.len() as f64 / self.channels as f64 / self.rate as f64
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn rate(&self) -> usize {
        self.rate
    }

    pub fn frames(&self) -> usize {
        self.samples.len().checked_div(self.channels).unwrap_or(0)
    }
    pub fn open(path: &Path) -> Result<Self> {
        let mut reader = hound::WavReader::open(path)?;
        let spec = reader.spec();
        if spec.channels == 0 || spec.sample_rate == 0 || spec.bits_per_sample == 0 {
            return Err("invalid WAV format".into());
        }
        let samples = match spec.sample_format {
            hound::SampleFormat::Float => reader
                .samples::<f32>()
                .collect::<std::result::Result<Vec<_>, _>>()?,
            hound::SampleFormat::Int => {
                let scale = ((1_u64 << (spec.bits_per_sample - 1)) as f32).recip();
                reader
                    .samples::<i32>()
                    .map(|x| x.map(|v| v as f32 * scale))
                    .collect::<std::result::Result<Vec<_>, _>>()?
            }
        };
        Ok(Self {
            samples,
            channels: spec.channels as usize,
            rate: spec.sample_rate as usize,
        })
    }

    pub fn mono(&self, rate: usize) -> Vec<f32> {
        let wave: Vec<_> = self
            .samples
            .chunks_exact(self.channels)
            .map(|s| s.iter().sum::<f32>() / self.channels as f32)
            .collect();
        resample(wave, self.rate, rate)
    }

    pub fn stereo(&self, rate: usize) -> [Vec<f32>; 2] {
        let channel = |i| {
            resample(
                self.samples
                    .chunks_exact(self.channels)
                    .map(|s| s[i])
                    .collect(),
                self.rate,
                rate,
            )
        };
        let left = channel(0);
        let right = if self.channels == 1 {
            left.clone()
        } else {
            channel(1)
        };
        [left, right]
    }
}

fn resample(wave: Vec<f32>, from: usize, to: usize) -> Vec<f32> {
    if from == to || wave.is_empty() {
        return wave;
    }
    let gcd = |mut a, mut b| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let divisor = gcd(from, to);
    let (from, to) = (from / divisor, to / divisor);
    let rate = from.min(to) as f64 * 0.99;
    let padding = (6. * from as f64 / rate).ceil() as isize;
    let phases: Vec<_> = (0..to)
        .map(|phase| {
            let center = (phase * from / to) as isize;
            (center - padding..=center + padding + 1)
                .filter_map(|tap| {
                    let x = (tap as f64 / from as f64 - phase as f64 / to as f64) * rate;
                    if x.abs() >= 6. {
                        return None;
                    }
                    let theta = x * std::f64::consts::PI;
                    let sinc = if theta == 0. { 1. } else { theta.sin() / theta };
                    let w = (theta / 12.).cos().powi(2);
                    Some((tap, (sinc * w * rate / from as f64) as f32))
                })
                .collect::<Vec<_>>()
        })
        .collect();
    (0..(wave.len() * to).div_ceil(from))
        .map(|i| {
            let base = (i / to * from) as isize;
            phases[i % to]
                .iter()
                .filter_map(|&(k, w)| wave.get((base + k) as usize).map(|&x| x * w))
                .sum()
        })
        .collect()
}
