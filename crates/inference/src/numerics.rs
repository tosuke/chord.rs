//! Private CPU probability helpers shared by the beat/chord/annotation
//! decoders and the section head.
//!
//! This module owns the exact F32 formulae previously duplicated in
//! `beat_decode` (sigmoid, softmax) so every CPU caller shares one
//! implementation: max-subtracted exp, `iter().sum()` order and per-element
//! division. GGML graph math (`ggml_sigmoid`, `ggml_soft_max`, log-softmax)
//! is distinct and untouched.

/// Logistic sigmoid, `1 / (1 + exp(-x))`.
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Softmax over one F32 row, preserving the historical formula.
pub(crate) fn softmax(row: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; row.len()];
    softmax_into(row, &mut out);
    out
}

/// Allocation-free softmax sharing [`softmax`] numerics.
///
/// `out.len()` must equal `row.len()`; empty rows are a no-op.
pub(crate) fn softmax_into(row: &[f32], out: &mut [f32]) {
    debug_assert_eq!(row.len(), out.len());
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for (dst, &x) in out.iter_mut().zip(row.iter()) {
        *dst = (x - max).exp();
    }
    let sum: f32 = out.iter().sum();
    for dst in out.iter_mut() {
        *dst /= sum;
    }
}

/// Median of in-place values, sorting with `total_cmp`.
///
/// Returns `None` for an empty slice instead of inventing a value.
pub(crate) fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len().is_multiple_of(2) {
        Some((values[middle - 1] + values[middle]) / 2.)
    } else {
        Some(values[middle])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmoid_matches_formula() {
        assert_eq!(sigmoid(0.0), 0.5);
        assert_eq!(sigmoid(1000.0), 1.0);
        assert_eq!(sigmoid(-1000.0), 0.0);
        assert!(sigmoid(f32::NAN).is_nan());
    }

    #[test]
    fn softmax_matches_historical_values() {
        let row = [1.0_f32, 2.0, 3.0];
        let out = softmax(&row);
        let max: f32 = 3.0;
        let exps = [
            (1.0 - max).exp(),
            (2.0 - max).exp(),
            (3.0 - max).exp(),
        ];
        let sum: f32 = exps.iter().sum();
        for (got, &want) in out.iter().zip(exps.iter()) {
            assert_eq!(*got, want / sum);
        }
        let total: f32 = out.iter().sum();
        assert!((total - 1.0).abs() < 1e-6);
    }

    #[test]
    fn softmax_into_shares_softmax() {
        let row = [0.5_f32, -1.0, 2.0, 0.0];
        let mut buf = [0.0_f32; 4];
        softmax_into(&row, &mut buf);
        assert_eq!(buf.to_vec(), softmax(&row));
        let empty: [f32; 0] = [];
        let mut empty_out: [f32; 0] = [];
        softmax_into(&empty, &mut empty_out);
        assert!(softmax(&empty).is_empty());
    }

    #[test]
    fn median_returns_none_when_empty() {
        let mut empty: Vec<f64> = vec![];
        assert_eq!(median(&mut empty), None);
        let mut odd = vec![3.0, 1.0, 2.0];
        assert_eq!(median(&mut odd), Some(2.0));
        let mut even = vec![4.0, 1.0, 3.0, 2.0];
        assert_eq!(median(&mut even), Some(2.5));
    }

}
