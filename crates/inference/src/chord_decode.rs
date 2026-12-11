use crate::{
    chords::CLASSES,
    numerics::{sigmoid, softmax},
    refined::{annotations::Annotations, beat_timing::median_beat_step},
};
use serde::{Deserialize, Serialize};
use std::error::Error;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const N: usize = 744;
const NONE: usize = 240;
const NEG: f64 = -1e9;
const NOTES: [&str; 12] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];
const FLAT: [&str; 12] = [
    "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B",
];
const LETTERS: [char; 7] = ['C', 'D', 'E', 'F', 'G', 'A', 'B'];
const NATURAL: [i32; 7] = [0, 2, 4, 5, 7, 9, 11];
const DEGREE: [usize; 12] = [0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6];
const DUR: [f64; 11] = [0.375, 0.625, 0.875, 1.25, 1.75, 2.5, 3.5, 5., 7., 10., 14.];
const SUB: [f64; 7] = [0., 0.25, 1. / 3., 0.5, 2. / 3., 0.75, 1.];

#[derive(Deserialize)]
pub struct Decoder {
    qualities: Vec<String>,
    family: Vec<usize>,
    family_names: Vec<String>,
    labels: Vec<[String; 12]>,
    tones: Vec<[u8; 12]>,
    table: Tables,
    transition: Vec<Vec<f64>>,
}
#[derive(Deserialize)]
struct Tables {
    dur_chord: [f64; 12],
    dur_bass: [f64; 12],
    pos_chord: Vec<f64>,
    pos_bass: Vec<f64>,
    bass_interval: Vec<[f64; 12]>,
}
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Chord {
    pub start: f64,
    pub end: f64,
    pub label: String,
    pub root: Option<usize>,
    pub quality: Option<String>,
    pub bass: Option<usize>,
    pub symbol: String,
}
#[derive(Clone, Copy)]
struct Segment {
    lo: usize,
    hi: usize,
    detail: usize,
    bass: usize,
}

impl Decoder {
    /// Chords decoder embedded in a `tsumugi-chords.gguf` bundle
    /// (`bundle.decoder`).
    pub fn from_bundle(weights: &crate::weights::Weights<'_>) -> Result<Self> {
        weights.check_bundle("tsumugi-chords")?;
        Self::from_json(weights.bundle_decoder()?.as_bytes())
    }

    pub fn from_json(bytes: &[u8]) -> Result<Self> {
        let d: Self = serde_json::from_slice(bytes)?;
        if d.qualities.len() != 62
            || d.labels.len() != 62
            || d.family.len() != 62
            || d.family.iter().any(|&i| i >= 20)
            || d.family_names.len() != 20
            || d.tones.len() != N
            || d.table.bass_interval.len() != 20
            || d.table.pos_chord.len() != 29
            || d.table.pos_bass.len() != 29
            || d.transition.len() != 241
            || d.transition.iter().any(|r| r.len() != 241)
        {
            return Err("invalid Chords decoder data".into());
        }
        Ok(d)
    }

    pub fn run(&self, logits: &[f32], annotation: &Annotations) -> Result<Vec<Chord>> {
        if !logits.len().is_multiple_of(CLASSES) || logits.iter().any(|v| !v.is_finite()) {
            return Err("invalid chord logits".into());
        }
        if logits.is_empty() {
            return Ok(vec![]);
        }
        let mut detail: Vec<_> = logits
            .as_chunks::<CLASSES>()
            .0
            .iter()
            .map(|row| softmax(&row[38..783]))
            .collect();
        let bass: Vec<_> = logits
            .as_chunks::<CLASSES>()
            .0
            .iter()
            .map(|row| softmax(&row[13..26]))
            .collect();
        let boundary: Vec<_> = logits
            .as_chunks::<CLASSES>()
            .0
            .iter()
            .map(|row| f64::from(sigmoid(row[783])))
            .collect();
        if annotation
            .beats
            .iter()
            .chain(&annotation.downbeats)
            .any(|t| !t.is_finite())
            || annotation.beats.windows(2).any(|w| w[0] >= w[1])
        {
            return Err("beat times must be finite and strictly increasing".into());
        }
        self.repeat(&mut detail, &bass, &annotation.downbeats);
        let family = self.family_probs(&detail);
        let mut grid = annotation.beats.clone();
        if grid.len() < 2 {
            grid = vec![0., 0.5];
        }
        let path = self.search(&family, &bass, &boundary, annotation, &grid);
        let mut segs = Vec::new();
        for (a, b, state, bass) in path {
            let detail_index = if state == NONE {
                N
            } else {
                let fam = state / 12;
                let root = best_index(self.roots(fam, state % 12), |r| {
                    family[a..b]
                        .iter()
                        .map(|row| f64::from(row[12 * fam + r]))
                        .sum()
                });
                let q = best_index((0..62).filter(|&q| self.family[q] == fam), |q| {
                    detail[a..b]
                        .iter()
                        .zip(&family[a..b])
                        .map(|(d, f)| f64::from(d[12 * q + root] / f[12 * fam + root].max(1e-9)))
                        .sum()
                });
                q * 12 + root
            };
            segs.push(Segment {
                lo: a,
                hi: b,
                detail: detail_index,
                bass,
            });
        }
        let mut merged: Vec<Segment> = Vec::new();
        for mut seg in segs {
            let opening = merged
                .last()
                .is_some_and(|p| merged.len() < 2 || merged[merged.len() - 2].detail != p.detail);
            if let Some(prev) = merged.last_mut()
                && opening
                    && prev.detail == seg.detail
                    && seg.detail < N
                    && seg.bass == seg.detail % 12
                    && prev.bass != seg.bass
                    && beat_of(&grid, prev.hi as f64 / 25.) - beat_of(&grid, prev.lo as f64 / 25.)
                        < 1.25
            {
                seg.lo = prev.lo;
                *prev = seg;
                continue;
            }
            merged.push(seg);
        }
        let mut final_segs: Vec<Segment> = Vec::new();
        for seg in merged {
            if let Some(prev) = final_segs.last_mut()
                && prev.detail < N
                    && seg.detail < N
                    && prev.bass == seg.bass
                    && prev.detail % 12 != seg.detail % 12
            {
                    let notes = |s: Segment| {
                        self.tones[s.detail]
                            .iter()
                            .enumerate()
                            .fold(1u16 << s.bass, |a, (i, &b)| a | (u16::from(b) << i))
                    };
                    let (a, b) = (notes(*prev), notes(seg));
                    if a & b == a || a & b == b {
                        let weight = |s: Segment| {
                            self.roots(self.family[s.detail / 12], s.detail % 12)
                                .iter()
                                .map(|&root| {
                                    detail[prev.lo..seg.hi]
                                        .iter()
                                        .map(|d| d[s.detail / 12 * 12 + root])
                                        .sum::<f32>()
                                })
                                .sum::<f32>()
                        };
                        if weight(seg) > weight(*prev) {
                            prev.detail = seg.detail;
                        }
                        prev.hi = seg.hi;
                        continue;
                    }
            }
            final_segs.push(seg);
        }
        Ok(final_segs
            .into_iter()
            .map(|seg| {
                let (start, end) = (seg.lo as f64 / 25., seg.hi as f64 / 25.);
                if seg.detail == N {
                    return Chord {
                        start,
                        end,
                        label: "N".into(),
                        root: None,
                        quality: None,
                        bass: None,
                        symbol: "N".into(),
                    };
                }
                let (r, q) = (seg.detail % 12, seg.detail / 12);
                let bass = (seg.bass < 12).then_some(seg.bass);
                let interval = (seg.bass + 12 - r) % 12;
                let label = format!(
                    "{}{}",
                    NOTES[r],
                    &self.labels[q][if bass.is_some() { interval } else { 0 }][1..]
                );
                let mid = (start + end) / 2.;
                let key = annotation
                    .keys
                    .iter()
                    .find(|k| k.start <= mid && mid < k.end)
                    .or_else(|| annotation.keys.last())
                    .map_or("C:major", |k| k.key.as_str());
                Chord {
                    start,
                    end,
                    label,
                    root: Some(r),
                    quality: Some(self.qualities[q].clone()),
                    bass,
                    symbol: symbol(r, &self.qualities[q], bass, key),
                }
            })
            .collect())
    }

    fn family_probs(&self, detail: &[Vec<f32>]) -> Vec<[f32; 241]> {
        detail
            .iter()
            .map(|d| {
                let mut row = [0.; 241];
                for (q, v) in d[..N].iter().enumerate() {
                    row[self.family[q / 12] * 12 + q % 12] += v;
                }
                row[NONE] = d[N];
                row
            })
            .collect()
    }

    fn roots(&self, fam: usize, root: usize) -> Vec<usize> {
        let step = match self.family_names[fam].as_str() {
            "aug" => 4,
            "dim7" => 3,
            _ => 12,
        };
        (0..12).step_by(step).map(|i| (root + i) % 12).collect()
    }

    fn search(
        &self,
        family: &[[f32; 241]],
        bass: &[Vec<f32>],
        boundary: &[f64],
        ann: &Annotations,
        grid: &[f64],
    ) -> Vec<(usize, usize, usize, usize)> {
        let frames = family.len();
        let step = median_beat_step(grid);
        let mut ext = Vec::new();
        let mut t = grid[0] - step;
        while t > -step {
            ext.push(t);
            t -= step;
        }
        ext.reverse();
        ext.extend_from_slice(grid);
        let mut t = grid[grid.len() - 1] + step;
        while t < frames as f64 / 25. + step {
            ext.push(t);
            t += step;
        }
        let mut candidates = vec![0, frames];
        for w in ext.windows(2) {
            for &s in &SUB {
                candidates.push(
                    ((w[0] + s * (w[1] - w[0])) * 25.)
                        .round_ties_even()
                        .clamp(0., frames as f64) as usize,
                );
            }
        }
        for t in 1..frames.saturating_sub(1) {
            if boundary[t] >= boundary[t - 1] && boundary[t] > boundary[t + 1] && boundary[t] > 0.2
            {
                candidates.push(t);
            }
        }
        candidates.sort_unstable();
        candidates.dedup();
        let nb = candidates.len();
        let mut meter = vec![usize::MAX; ext.len()];
        let mut starts: Vec<_> = ann
            .downbeats
            .iter()
            .map(|d| best_index(0..ext.len(), |i| -(ext[i] - d).abs()))
            .collect();
        starts.sort_unstable();
        starts.dedup();
        for (i, &a) in starts.iter().enumerate() {
            let end = starts.get(i + 1).copied().unwrap_or(ext.len());
            for (j, m) in meter[a..end].iter_mut().enumerate() {
                *m = j.min(3);
            }
        }
        let coords: Vec<_> = candidates
            .iter()
            .map(|&f| beat_of(&ext, f as f64 / 25.))
            .collect();
        let pos: Vec<_> = coords
            .iter()
            .map(|&u| {
                let beat = (u + 1e-6).floor();
                let frac = u - beat;
                let near = best_index(0..7, |i| -(SUB[i] - frac).abs());
                let on = (SUB[near] - frac).abs() <= 0.07;
                let beat = (beat + f64::from(on && near == 6)) as isize;
                let k = if !on {
                    6
                } else if near == 6 {
                    0
                } else {
                    near
                };
                if beat >= 0 && meter.get(beat as usize).is_some_and(|&m| m < 4) {
                    meter[beat as usize] * 7 + k
                } else {
                    28
                }
            })
            .collect();
        let mut tonic = vec![0; frames];
        let mut last = 0;
        for k in &ann.keys {
            let lo = frame_index(k.start, frames);
            let hi = frame_index(k.end, frames);
            if lo < hi {
                tonic[lo..hi].fill(key_notes(&k.key).1);
            }
            last = last.max(hi);
        }
        if last > 0 && last < frames {
            let t = tonic[last - 1];
            tonic[last..].fill(t);
        }
        let roots: Vec<_> = (0..NONE).map(|i| self.roots(i / 12, i % 12)).collect();
        let value = |row: &[f32; 241], i: usize| {
            if i == NONE {
                row[NONE]
            } else {
                roots[i].iter().map(|&r| row[i / 12 * 12 + r]).sum()
            }
        };
        let kept: Vec<_> = (0..=NONE)
            .filter(|&i| i == NONE || family.iter().any(|f| value(f, i) >= 0.01))
            .collect();
        let kcount = kept.len();
        let no = kcount - 1;
        let mut cp = vec![0.; nb * kcount];
        let mut bp = vec![[0.; 12]; nb];
        let mut stay = vec![0.; frames + 1];
        let mut change = vec![0.; frames];
        let mut cc = vec![0.; kcount];
        let mut bc = [0.; 12];
        let mut next = 1;
        for f in 0..frames {
            for (k, &id) in kept.iter().enumerate() {
                cc[k] += f64::from(value(&family[f], id).max(1e-6).ln());
            }
            for (b, s) in bc.iter_mut().enumerate() {
                *s += f64::from(bass[f][b].max(1e-6).ln());
            }
            let p = boundary[f].clamp(1e-4, 1. - 1e-4);
            change[f] = -p.ln();
            stay[f + 1] = stay[f] - (-p).ln_1p();
            if f + 1 == candidates[next] {
                cp[next * kcount..(next + 1) * kcount].copy_from_slice(&cc);
                bp[next] = bc;
                next += 1;
            }
        }
        let mut prior = vec![[0.; 12]; kcount];
        let mut nct = vec![[0.; 12]; kcount];
        for (k, &state) in kept[..no].iter().enumerate() {
            let fam = state / 12;
            let first = self.family.iter().position(|&i| i == fam).unwrap();
            for b in 0..12 {
                prior[k][b] = 0.5
                    * roots[state]
                        .iter()
                        .map(|&r| self.table.bass_interval[fam][(b + 12 - r) % 12])
                        .fold(f64::NEG_INFINITY, f64::max);
                nct[k][b] = if self.tones[first * 12 + state % 12][b] != 0 {
                    0.
                } else {
                    8.
                };
            }
        }
        let dim = kcount * 12;
        let idx = |j, k, b| j * dim + k * 12 + b;
        let mut c = vec![NEG; nb * dim];
        let mut b = vec![NEG; nb * dim];
        let mut l = vec![NEG; nb * dim];
        let mut ptr = vec![(0u32, 0u8); nb * dim];
        let mut ptr_long = ptr.clone();
        let mut previous = vec![(0, 0); nb * kcount];
        let mut top = previous.clone();
        for k in 0..kcount {
            for bass in 0..if k == no { 1 } else { 12 } {
                c[idx(0, k, bass)] = stay[1] + prior[k][bass];
            }
        }
        let mut scores = vec![NEG; dim];
        let mut long = vec![NEG; dim];
        let mut best_b = vec![0.; kcount];
        for j in 1..nb {
            scores.fill(NEG);
            long.fill(NEG);
            let f = candidates[j];
            for i in j.saturating_sub(200)..j {
                let length = coords[j] - coords[i];
                if length > 8. && i != j - 1 {
                    continue;
                }
                let bin = DUR.partition_point(|&x| x <= length);
                let long_enough = length >= 4.;
                let dc = 2. * self.table.dur_chord[bin];
                let db = 2. * self.table.dur_bass[bin];
                for k in 0..kcount {
                    let chord = cp[j * kcount + k] - cp[i * kcount + k];
                    for bass in 0..if k == no { 1 } else { 12 } {
                        let start = idx(i, k, bass);
                        let evidence = chord
                            + if k == no {
                                0.
                            } else {
                                bp[j][bass] - bp[i][bass]
                            };
                        let (mut v, mut kind) = (c[start] + dc, 0);
                        if b[start] + db > v {
                            v = b[start] + db;
                            kind = 1;
                        }
                        if l[start] > v {
                            v = l[start];
                            kind = 2;
                        }
                        let z = k * 12 + bass;
                        v += evidence;
                        if v > scores[z] {
                            scores[z] = v;
                            ptr[idx(j, k, bass)] = (i as u32, kind);
                        }
                        if long_enough && v > long[z] {
                            long[z] = v;
                            ptr_long[idx(j, k, bass)] = (i as u32, kind);
                        }
                    }
                }
            }
            for x in scores.iter_mut().chain(long.iter_mut()) {
                *x -= stay[f];
            }
            if j == nb - 1 {
                break;
            }
            let g = stay[f + 1] - change[f];
            for k in 0..kcount {
                let row = &scores[k * 12..];
                let limit = if k == no { 1 } else { 12 };
                let best = best_index(0..limit, |bass| row[bass]);
                let second = if limit == 1 {
                    0
                } else {
                    best_index((0..limit).filter(|&i| i != best), |bass| row[bass])
                };
                best_b[k] = row[best];
                top[j * kcount + k] = (best, second);
                for bass in 0..limit {
                    if k != no {
                        b[idx(j, k, bass)] =
                            row[if bass == best { second } else { best }] - 2. - nct[k][bass]
                                + prior[k][bass]
                                + self.table.pos_bass[pos[j]]
                                + stay[f];
                    }
                    l[idx(j, k, bass)] = long[k * 12 + bass] + stay[f];
                }
            }
            let rel = |id: usize| {
                if id == NONE {
                    NONE
                } else {
                    id / 12 * 12 + (id % 12 + 12 - tonic[f]) % 12
                }
            };
            for k in 0..kcount {
                let target = rel(kept[k]);
                let transition = |p: usize| {
                    best_b[p]
                        + if p == k {
                            NEG
                        } else {
                            self.transition[rel(kept[p])][target]
                        }
                };
                let p = best_index(0..kcount, transition);
                previous[j * kcount + k] = (p, top[j * kcount + p].0);
                for bass in 0..if k == no { 1 } else { 12 } {
                    c[idx(j, k, bass)] =
                        transition(p) - 8. + self.table.pos_chord[pos[j]] + g + prior[k][bass];
                }
            }
        }
        let best = best_index(0..(no * 12 + 1), |i| scores[i]);
        let (mut j, mut k, mut bass, mut is_long) = (nb - 1, best / 12, best % 12, false);
        let mut path = Vec::new();
        while j > 0 {
            let (i, kind) = if is_long {
                ptr_long[idx(j, k, bass)]
            } else {
                ptr[idx(j, k, bass)]
            };
            let i = i as usize;
            path.push((
                candidates[i],
                candidates[j],
                kept[k],
                if k == no { 12 } else { bass },
            ));
            if i == 0 {
                break;
            }
            match kind {
                0 => {
                    (k, bass) = previous[i * kcount + k];
                    is_long = false;
                }
                1 => {
                    let (a, b) = top[i * kcount + k];
                    bass = if a == bass { b } else { a };
                    is_long = false;
                }
                _ => is_long = true,
            }
            j = i;
        }
        path.reverse();
        let mut runs: Vec<(usize, usize, usize, usize)> = Vec::new();
        for x in path {
            if let Some(y) = runs.last_mut().filter(|y| y.2 == x.2 && y.3 == x.3) {
                y.1 = x.1;
            } else {
                runs.push(x);
            }
        }
        runs
    }

    fn repeat(&self, detail: &mut [Vec<f32>], bass: &[Vec<f32>], downs: &[f64]) {
        let frames = detail.len();
        let edges: Vec<_> = downs
            .iter()
            .map(|&x| (x * 25.).round_ties_even() as i64)
            .filter(|&x| x >= 0 && x < frames as i64)
            .map(|x| x as usize)
            .collect();
        let bars: Vec<_> = edges
            .windows(2)
            .filter(|w| w[0] < w[1])
            .map(|w| (w[0], w[1]))
            .collect();
        let n = bars.len();
        if n < 6 {
            return;
        }
        let mut chroma = vec![[0.; 12]; frames];
        for (p, row) in detail.iter().zip(&mut chroma) {
            for (q, &p) in p[..N].iter().enumerate().filter(|&(_, p)| *p != 0.) {
                for (i, &b) in self.tones[q].iter().enumerate() {
                    row[i] += p * f32::from(b);
                }
            }
        }
        let scale = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>().sqrt() + 1e-6).recip();
        let mut repr = vec![[[0.; 25]; 8]; n];
        for (i, &(a, b)) in bars.iter().enumerate() {
            let edge = |s| (a as f64 + (b - a) as f64 * s as f64 / 8.).round_ties_even() as usize;
            for (slot, slot_repr) in repr[i].iter_mut().enumerate().take(8) {
                let lo = edge(slot);
                let hi = edge(slot + 1).max(lo + 1).min(frames);
                let mut z = [0.; 25];
                for f in lo..hi {
                    for j in 0..12 {
                        z[j] += chroma[f][j];
                    }
                    for j in 0..13 {
                        z[12 + j] += bass[f][j];
                    }
                }
                for x in &mut z {
                    *x /= (hi - lo) as f32;
                }
                let norm = scale(&z[..12]);
                for x in &mut z[..12] {
                    *x *= norm;
                }
                for x in &mut z[12..] {
                    *x *= 0.7;
                }
                let norm = scale(&z);
                for x in &mut z {
                    *x *= norm;
                }
                *slot_repr = z;
            }
        }
        let mut sim = vec![vec![0.0_f32; n * n]; 12];
        for (shift, matrix) in sim.iter_mut().enumerate() {
            for (a, ra) in repr.iter().enumerate() {
                for (b, rb) in repr.iter().enumerate() {
                    let mut value = 0.;
                    for (x, y) in ra.iter().zip(rb) {
                        for j in 0..12 {
                            let k = (j + 12 - shift) % 12;
                            value += x[j] * y[k] + x[j + 12] * y[k + 12];
                        }
                        value += x[24] * y[24];
                    }
                    matrix[a * n + b] = value / 8.;
                }
            }
        }
        let original = detail.to_vec();
        for (a, &(lo, hi)) in bars.iter().enumerate() {
            let mut total = 0.;
            let mut mixed = vec![vec![0.; 745]; hi - lo];
            for (b, &(blo, bhi)) in bars.iter().enumerate() {
                if a.abs_diff(b) < 2 {
                    continue;
                }
                let context = |s: usize| {
                    let mut sum = 0.;
                    let mut count = 0;
                    for d in [-2, -1, 1, 2] {
                        let (i, j) = (a as i32 + d, b as i32 + d);
                        if i >= 0 && j >= 0 && i < n as i32 && j < n as i32 {
                            sum += sim[s][i as usize * n + j as usize];
                            count += 1;
                        }
                    }
                    sum / (count.max(1) as f32)
                };
                let s = best_index(0..12, |s| f64::from(context(s)));
                let weight = context(s);
                if weight < 0.9 || sim[s][a * n + b] < 0.75 {
                    continue;
                }
                total += weight;
                for (i, row) in mixed.iter_mut().enumerate() {
                    let f = (blo as f64 + i as f64 / (hi - lo) as f64 * (bhi - blo) as f64)
                        .round_ties_even() as usize;
                    let x = &original[f.min(frames - 1)];
                    for q in 0..N {
                        row[q] += weight * x[q / 12 * 12 + (q % 12 + 12 - s) % 12];
                    }
                    row[N] += weight * x[N];
                }
            }
            if total > 0. {
                for (row, mix) in detail[lo..hi].iter_mut().zip(mixed) {
                    for (q, x) in row.iter_mut().enumerate() {
                        *x = (*x + 0.5 * mix[q]) / (1. + 0.5 * total);
                    }
                }
            }
        }
    }
}

fn best_index(list: impl IntoIterator<Item = usize>, score: impl Fn(usize) -> f64) -> usize {
    let mut best = (f64::NEG_INFINITY, 0);
    for i in list {
        let s = score(i);
        if s > best.0 {
            best = (s, i);
        }
    }
    best.1
}
fn frame_index(x: f64, frames: usize) -> usize {
    (25. * x).round_ties_even().clamp(0., frames as f64) as usize
}
fn beat_of(beats: &[f64], time: f64) -> f64 {
    let at = beats.partition_point(|&b| b <= time);
    if at == 0 || at == beats.len() {
        let step = median_beat_step(beats);
        if at == 0 {
            return (time - beats[0]) / step;
        }
        return (at - 1) as f64 + (time - beats[at - 1]) / step;
    }
    (beats[at] - beats[at - 1]).recip() * (time - beats[at - 1]) + (at - 1) as f64
}
pub fn key_notes(key: &str) -> (usize, usize) {
    let (tonic, mode) = key.split_once(':').unwrap_or((key, "major"));
    let root = NOTES
        .iter()
        .position(|&n| n == tonic)
        .or_else(|| FLAT.iter().position(|&n| n == tonic))
        .unwrap_or(0);
    let shift = match mode {
        "minor" | "harmonic_minor" => 3,
        "dorian" => -2,
        "phrygian" | "phrygian_dominant" => -4,
        "lydian" => -5,
        "mixolydian" => -7,
        "locrian" => 1,
        _ => 0,
    };
    (root, (root as i32 + shift).rem_euclid(12) as usize)
}
fn accidental(pc: usize, letter: usize) -> Option<String> {
    let offset = (pc as i32 - NATURAL[letter] + 6).rem_euclid(12) - 6;
    let symbol = match offset {
        -1 => "b",
        0 => "",
        1 => "#",
        _ => return None,
    };
    let name = format!("{}{symbol}", LETTERS[letter]);
    (!["Cb", "Fb", "E#", "B#"].contains(&name.as_str())).then_some(name)
}
fn spell(pc: usize, key: &str, raised: bool) -> String {
    let (tonic, parent) = key_notes(key);
    let names = if [1, 3, 5, 8, 10].contains(&parent) {
        FLAT
    } else {
        NOTES
    };
    let degree = (pc + 12 - tonic) % 12;
    let mut step = DEGREE[degree];
    if raised
        && !NATURAL.contains(&(((pc + 12 - parent) % 12) as i32))
        && [1, 3, 8, 10].contains(&degree)
    {
        step -= 1;
    }
    let start = LETTERS
        .iter()
        .position(|&c| names[tonic].starts_with(c))
        .unwrap();
    accidental(pc, (start + step) % 7).unwrap_or_else(|| names[pc].to_string())
}
fn symbol(root: usize, quality: &str, bass: Option<usize>, key: &str) -> String {
    let name = spell(root, key, quality.starts_with("dim"));
    let Some(bass) = bass.filter(|&b| b != root) else {
        return format!("{name}{quality}");
    };
    let interval = (bass + 12 - root) % 12;
    let step = if (interval == 6 && (quality.contains("-5") || quality.starts_with("dim")))
        || (interval == 8 && quality.contains("aug"))
    {
        4
    } else {
        DEGREE[interval]
    };
    let start = LETTERS.iter().position(|&c| name.starts_with(c)).unwrap();
    let low = accidental(bass, (start + step) % 7).unwrap_or_else(|| spell(bass, key, false));
    format!("{name}{quality}/{low}")
}
