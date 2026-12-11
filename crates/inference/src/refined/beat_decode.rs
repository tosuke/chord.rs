use crate::numerics::{median, sigmoid, softmax};
use serde::{Deserialize, Serialize};

/// Tracked beat grid: downbeat-agnostic beats plus downbeat times.
///
/// Named so call sites read `grid.beats` / `grid.downbeats` instead of
/// destructuring an anonymous `(Vec<f64>, Vec<f64>)` tuple.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BeatGrid {
    pub beats: Vec<f64>,
    pub downbeats: Vec<f64>,
}

pub fn track(logits: &[f32]) -> BeatGrid {
    let frames = logits.len() / 51;
    if frames == 0 {
        return BeatGrid::default();
    }
    let p: Vec<_> = logits
        .as_chunks::<51>()
        .0
        .iter()
        .map(|row| f64::from(sigmoid(row[2])))
        .collect();
    let d: Vec<_> = logits
        .as_chunks::<51>()
        .0
        .iter()
        .map(|row| f64::from(sigmoid(row[3])))
        .collect();
    let bar: Vec<_> = logits
        .as_chunks::<51>()
        .0
        .iter()
        .map(|row| softmax(&row[5..21]))
        .collect();
    let left: Vec<_> = logits
        .as_chunks::<51>()
        .0
        .iter()
        .map(|row| softmax(&row[21..37]))
        .collect();
    let frames100 = frames * 4 - 1;
    let mut scores = vec![[0.0; 16]; frames100 + 1];
    for i in 0..frames100 {
        for b in 0..16 {
            scores[i + 1][b] = scores[i][b] + f64::from(bar[i / 4][b]);
        }
    }
    let mean = &scores[frames100];
    let most = (1..16)
        .rev()
        .max_by(|&a, &b| mean[a].total_cmp(&mean[b]))
        .unwrap();
    let metres: Vec<_> = (1..16)
        .filter(|&b| {
            b == most
                || mean[b] >= 0.04 * frames100 as f64
                || (frames100 > 50
                    && (50..=frames100).any(|t| scores[t][b] - scores[t - 50][b] >= 25.))
        })
        .map(|b| b + 1)
        .collect();
    let rows: Vec<_> = metres
        .iter()
        .flat_map(|&b| (0..b).map(move |k| (b, k)))
        .collect();
    let mut starts = Vec::new();
    let mut lasts = Vec::new();
    let mut size = 0;
    for &b in &metres {
        starts.push(size);
        size += b;
        lasts.push(size - 1);
    }
    let mut tau: Vec<_> = (0..60)
        .map(|i| {
            let low: f64 = 6000. / 440.;
            let high: f64 = 120.;
            (low * (high / low).powf(i as f64 / 59.)).round_ties_even() as usize
        })
        .collect();
    tau.dedup();
    let edges = |bar_change: bool| {
        let n = tau.len();
        let mut values = vec![vec![0.; n]; n];
        for (i, &from) in tau.iter().enumerate() {
            for (j, &to) in tau.iter().enumerate() {
                let r = to as f64 / from as f64;
                let same = (-100. * (r - 1.).abs()).exp();
                values[i][j] = if bar_change {
                    same + 0.02
                        * ((-100. * (2. * r - 1.).abs()).exp()
                            + (-100. * (r / 2. - 1.).abs()).exp())
                } else {
                    same
                };
            }
            let sum: f64 = values[i].iter().sum();
            for x in &mut values[i] {
                *x = (*x / sum).ln();
            }
        }
        (0..n)
            .map(|j| {
                let top = values
                    .iter()
                    .map(|r| r[j])
                    .fold(f64::NEG_INFINITY, f64::max);
                values
                    .iter()
                    .enumerate()
                    .filter_map(|(i, r)| (r[j] >= top - 200.).then_some((i, r[j])))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    let regular = edges(false);
    let at_bar = edges(true);
    let mut bound = Vec::new();
    let mut span = 0;
    for &v in &tau {
        bound.push(span);
        span += v;
    }
    let nt = tau.len();
    let nr = rows.len();
    let ix = |r, j| r * nt + j;
    let mut ring = vec![-((nr * span) as f64).ln(); nr * span];
    let mut back = vec![0u32; frames100 * nr * nt];
    let mut end = vec![0.; nr * nt];
    let mut begin = vec![0.; nr * nt];
    let mut temp = vec![(0., 0); metres.len() * nt];
    let interp = |v: &[f64], t: usize| {
        let a = (t as f64 - 2.) / 4.;
        if a <= 0. {
            v[0]
        } else if a >= (frames - 1) as f64 {
            v[frames - 1]
        } else {
            let k = a as usize;
            v[k] + (a - k as f64) * (v[k + 1] - v[k])
        }
    };
    for frame in 0..frames100 {
        for r in 0..nr {
            for (j, &period) in tau.iter().enumerate() {
                end[ix(r, j)] = ring[r * span + bound[j] + frame % period];
            }
        }
        let best = |row: usize, e: &[(usize, f64)]| {
            let mut v = (f64::NEG_INFINITY, 0);
            for &(j, cost) in e {
                let candidate = end[ix(row, j)] + cost;
                if candidate > v.0 {
                    v = (candidate, j);
                }
            }
            v
        };
        for (r, &(_, k)) in rows.iter().enumerate().filter(|(_, (_, k))| *k > 0) {
            let _ = k;
            for (j, e) in regular.iter().enumerate() {
                let (v, p) = best(r - 1, e);
                begin[ix(r, j)] = v;
                back[frame * nr * nt + ix(r, j)] = ix(r - 1, p) as u32;
            }
        }
        for (m, &row) in lasts.iter().enumerate() {
            for (j, e) in at_bar.iter().enumerate() {
                temp[ix(m, j)] = best(row, e);
            }
        }
        for (m, &row) in starts.iter().enumerate() {
            for j in 0..nt {
                let mut choice = (f64::NEG_INFINITY, 0);
                for (old, &last) in lasts.iter().enumerate() {
                    let (v, p) = temp[ix(old, j)];
                    let transition = if old == m {
                        if metres.len() == 1 { 0. } else { 0.98_f64.ln() }
                    } else {
                        (0.02 / (metres.len() - 1) as f64).ln()
                    };
                    if v + transition > choice.0 {
                        choice = (v + transition, ix(last, p));
                    }
                }
                begin[ix(row, j)] = choice.0;
                back[frame * nr * nt + ix(row, j)] = choice.1 as u32;
            }
        }
        let pb = interp(&p, frame).clamp(1e-6, 1. - 1e-6);
        let pd = interp(&d, frame).clamp(1e-6, 1. - 1e-6);
        let gain = pb.ln() - (-pb).ln_1p();
        let down = gain + pd.ln();
        let normal = gain + (-pd).ln_1p();
        for (r, &(b, k)) in rows.iter().enumerate() {
            let mut obs = f64::from(left[frame / 4][b - k - 1]).clamp(1e-6, 1.).ln();
            if k == 0 {
                obs += f64::from(bar[frame / 4][b - 1]).clamp(1e-6, 1.).ln();
            }
            let on = if k == 0 { down } else { normal };
            let off = if k == b - 1 { down } else { normal };
            for (j, &period) in tau.iter().enumerate() {
                let base = r * span + bound[j];
                let slot = frame % period;
                ring[base + slot] = begin[ix(r, j)] + obs;
                for phase in 0..=4 {
                    ring[base + (slot + period - phase) % period] += on;
                }
                for phase in period - 4..period {
                    ring[base + (slot + period - phase) % period] += off;
                }
            }
        }
        if frame % 256 == 255 {
            let max = ring.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            ring.iter_mut().for_each(|x| *x -= max);
        }
    }
    let mut best = (f64::NEG_INFINITY, 0, 0, 0);
    for r in 0..nr {
        for (j, &period) in tau.iter().enumerate() {
            for i in 0..period {
                let v = ring[r * span + bound[j] + i];
                if v > best.0 {
                    best = (v, r, j, (frames100 - 1 + period - i) % period);
                }
            }
        }
    }
    let (_, mut row, mut interval, mut phase) = best;
    let mut point = frames100 as isize - 1;
    let mut found = Vec::new();
    while point >= phase as isize {
        let start = (point - phase as isize) as usize;
        let time = start as f64 / 100.;
        let frame = (time * 25.) as usize;
        let mut pick = frame.min(frames - 1);
        for n in frame.saturating_sub(1)..=(frame + 1).min(frames - 1) {
            if p[n] > p[pick] {
                pick = n;
            }
        }
        let moved = (pick as f64 + 0.5 + f64::from(logits[pick * 51 + 49].clamp(-1.5, 1.5))) / 25.;
        found.push((
            if (time - moved).abs() <= 0.06 {
                moved
            } else {
                time
            },
            rows[row].1 == 0,
        ));
        let prior = back[start * nr * nt + ix(row, interval)] as usize;
        row = prior / nt;
        interval = prior % nt;
        point = start as isize - 1;
        phase = tau[interval] - 1;
    }
    found.reverse();
    let mut beats: Vec<_> = found.iter().map(|&(v, _)| v).collect();
    let mut downs: Vec<_> = found.iter().filter_map(|&(v, d)| d.then_some(v)).collect();
    refold(&mut beats, &mut downs);
    for v in beats.iter_mut().chain(downs.iter_mut()) {
        *v = (*v * 10000.).round_ties_even() / 10000.;
    }
    BeatGrid {
        beats,
        downbeats: downs,
    }
}

fn refold(beats: &mut Vec<f64>, downs: &mut Vec<f64>) {
    let n = downs.len();
    if n < 3 {
        return;
    }
    let mut edges = downs.clone();
    edges.push(beats.last().unwrap() + 1e-3);
    let inside: Vec<_> = edges
        .windows(2)
        .map(|ab| {
            beats.partition_point(|&x| x < ab[0] - 1e-6)
                ..beats.partition_point(|&x| x < ab[1] - 1e-6)
        })
        .collect();
    let mut half = vec![false; n];
    for i in 0..n - 1 {
        let mut context: Vec<_> = (i.saturating_sub(32)..(i + 33).min(n - 1))
            .filter(|&j| j != i && inside[j].len() == inside[i].len())
            .map(|j| edges[j + 1] - edges[j])
            .collect();
        if let Some(step) = median(&mut context) {
            let ratio = (edges[i + 1] - edges[i]) / step;
            half[i] = ratio > 0.42 && ratio < 0.58;
        }
    }
    let (mut keep, mut merge) = (vec![true; beats.len()], vec![false; n]);
    let mut i = 0;
    while i < n - 1 {
        if !half[i] {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n - 1 && half[j] && inside[j].len() == inside[i].len() {
            j += 1;
        }
        if i > 0
            && !half[i - 1]
            && inside[i - 1].len() == inside[i].len()
            && inside[i].len() == inside[j].len()
            && !half[j]
            && inside[i].len() % 2 == 0
        {
            for range in &inside[i..j] {
                for k in (range.start + 1..range.end).step_by(2) {
                    keep[k] = false;
                }
            }
            for k in (i + 1..j).step_by(2) {
                merge[k] = true;
            }
        }
        i = j;
    }
    let mut k = 0;
    beats.retain(|_| {
        let v = keep[k];
        k += 1;
        v
    });
    let mut k = 0;
    downs.retain(|_| {
        let v = !merge[k];
        k += 1;
        v
    });
}
