//! Private beat-timing helper: median interval between consecutive beat
//! times with the musical fallback. Keeps the `0.5` s domain knowledge out
//! of the generic [`crate::numerics`] module.

/// Musical fallback for a missing beat step (seconds).
pub(crate) const FALLBACK_BEAT_STEP: f64 = 0.5;

/// Each beat's bar and each bar's first beat (upstream `bar_layout`).
///
/// Shared by the key and section decoders so pickup/downbeat-epsilon
/// handling stays identical. `bar_for_beat[i]` is the bar containing beat
/// `i`; `first_beat_of_bar[bar]` is the first beat in that bar.
///
/// A beat before the first downbeat is pickup bar 0; the beat at that
/// first downbeat starts bar 1 when pickup beats exist (otherwise it is
/// bar 0). Requires non-empty `beats` in practice -- callers only invoke
/// this with tracked beats -- and an empty slice yields an empty layout
/// instead of panicking.
#[derive(Clone, Debug, Default)]
pub(crate) struct BarLayout {
    pub(crate) bar_for_beat: Vec<usize>,
    pub(crate) first_beat_of_bar: Vec<usize>,
}

/// Assign beats to bars with the historical `1e-3` s downbeat epsilon.
///
/// `downbeats.partition_point(|&d| d <= beat + 1e-3)` counts downbeats up
/// to and including the current beat, minus the downbeats at or before
/// the first beat (the pickup offset). A beat up to 1 ms *before* a
/// downbeat already counts as on it, so it starts the next bar, while a
/// beat farther earlier stays in the previous bar; floating-point wobble
/// around an exact downbeat therefore stays in-bar.
pub(crate) fn bar_layout(beats: &[f64], downbeats: &[f64]) -> BarLayout {
    if beats.is_empty() {
        return BarLayout::default();
    }
    let first = downbeats.partition_point(|&d| d <= beats[0] + 1e-3);
    let bar_for_beat: Vec<usize> = beats
        .iter()
        .map(|&b| downbeats.partition_point(|&d| d <= b + 1e-3) - first)
        .collect();
    let first_beat_of_bar: Vec<usize> = (0..bar_for_beat.len())
        .filter(|&i| i == 0 || bar_for_beat[i] != bar_for_beat[i - 1])
        .collect();
    BarLayout {
        bar_for_beat,
        first_beat_of_bar,
    }
}

/// Median interval between consecutive beat times.
///
/// Returns [`FALLBACK_BEAT_STEP`] when the median itself is missing (fewer
/// than two beats yields no intervals). Non-positive medians pass through
/// so section timing can apply its historical `> 0.0` filter on top.
pub(crate) fn median_beat_step(beats: &[f64]) -> f64 {
    let mut diffs: Vec<f64> = beats.windows(2).map(|w| w[1] - w[0]).collect();
    crate::numerics::median(&mut diffs).unwrap_or(FALLBACK_BEAT_STEP)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_beat_step_falls_back_to_half_second() {
        assert_eq!(median_beat_step(&[]), FALLBACK_BEAT_STEP);
        assert_eq!(median_beat_step(&[1.0]), FALLBACK_BEAT_STEP);
        assert_eq!(median_beat_step(&[0.0, 0.5, 1.0, 1.5]), 0.5);
        // Non-positive medians pass through so section keeps its `> 0` filter.
        assert_eq!(median_beat_step(&[1.0, 1.0, 1.0]), 0.0);
    }

    #[test]
    fn bar_layout_splits_before_first_downbeat() {
        let beats = vec![0.2, 0.7, 1.2, 1.7];
        let downs = vec![0.7, 1.7];
        let layout = bar_layout(&beats, &downs);
        assert_eq!(layout.bar_for_beat, vec![0, 1, 1, 2]);
        assert_eq!(layout.first_beat_of_bar, vec![0, 1, 3]);
    }

    #[test]
    fn bar_layout_keeps_pickup_and_epsilon() {
        // Pickup beats strictly before the first downbeat stay in bar 0;
        // the beat at that downbeat starts bar 1.
        let beats = vec![0.0, 0.5, 1.0, 1.5];
        let downs = vec![1.0, 2.0];
        let layout = bar_layout(&beats, &downs);
        assert_eq!(layout.bar_for_beat, vec![0, 0, 1, 1]);
        assert_eq!(layout.first_beat_of_bar, vec![0, 2]);
        // Epsilon direction: a beat 0.5 ms before a downbeat already
        // counts as on it, while one 2 ms before does not.
        let beats = vec![0.0, 1.998, 1.9995, 2.5];
        let downs = vec![2.0];
        let layout = bar_layout(&beats, &downs);
        assert_eq!(layout.bar_for_beat, vec![0, 0, 1, 1]);
        assert_eq!(layout.first_beat_of_bar, vec![0, 2]);
    }

    #[test]
    fn bar_layout_empty_beats_yields_empty_layout() {
        let layout = bar_layout(&[], &[1.0]);
        assert!(layout.bar_for_beat.is_empty());
        assert!(layout.first_beat_of_bar.is_empty());
    }
}
