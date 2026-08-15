//! A minimal (row, col, value) triplet-based sparse matrix, built by
//! hand rather than pulled from a linear-algebra crate -- the brief
//! explicitly allows "collecting triplets and converting them to a
//! sparse matrix", so that's exactly what this does.
//!
//! Storage: after summing duplicate (row, col) contributions (which
//! happen naturally at shared nodes during assembly), each row is kept
//! as a small `Vec<(col, value)>`. For this 1D P1 problem every row has
//! at most 3 nonzeros (self + two neighbours), so this is effectively
//! a hand-rolled CSR.

use std::collections::HashMap;

pub struct Triplet {
    pub row: usize,
    pub col: usize,
    pub val: f64,
}

pub struct SparseMatrix {
    pub n: usize,
    pub rows: Vec<Vec<(usize, f64)>>,
}

impl SparseMatrix {
    /// Build from triplets, summing entries that share a (row, col) --
    /// this is the "add" behaviour the scatter-add assembly loop relies on.
    pub fn from_triplets(n: usize, triplets: &[Triplet]) -> Self {
        let mut merged: HashMap<(usize, usize), f64> = HashMap::new();
        for t in triplets {
            *merged.entry((t.row, t.col)).or_insert(0.0) += t.val;
        }

        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for ((r, c), v) in merged {
            rows[r].push((c, v));
        }
        for row in rows.iter_mut() {
            row.sort_by_key(|&(c, _)| c);
        }
        SparseMatrix { n, rows }
    }

    /// Dense value at (row, col); 0.0 if not stored explicitly.
    pub fn get(&self, row: usize, col: usize) -> f64 {
        self.rows[row]
            .iter()
            .find(|&&(c, _)| c == col)
            .map(|&(_, v)| v)
            .unwrap_or(0.0)
    }

    /// Set (overwrite, not add) the value at (row, col).
    pub fn set(&mut self, row: usize, col: usize, val: f64) {
        if let Some(entry) = self.rows[row].iter_mut().find(|(c, _)| *c == col) {
            entry.1 = val;
        } else {
            self.rows[row].push((col, val));
            self.rows[row].sort_by_key(|&(c, _)| c);
        }
    }

    /// Remove the (row, col) entry entirely, if present.
    pub fn remove(&mut self, row: usize, col: usize) {
        self.rows[row].retain(|&(c, _)| c != col);
    }

    /// Matrix-vector product y = A x.
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.n];
        for r in 0..self.n {
            let mut acc = 0.0;
            for &(c, v) in &self.rows[r] {
                acc += v * x[c];
            }
            y[r] = acc;
        }
        y
    }

    /// Extract the tridiagonal bands (sub, diag, sup). Valid only when
    /// the matrix really is tridiagonal, which is guaranteed here
    /// because 1D P1 elements only couple each node to its immediate
    /// neighbours (each row has at most 3 nonzeros: col-1, col, col+1).
    pub fn to_tridiagonal_bands(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = self.n;
        let mut sub = vec![0.0; n]; // sub[i] = A[i, i-1], sub[0] unused
        let mut diag = vec![0.0; n];
        let mut sup = vec![0.0; n]; // sup[i] = A[i, i+1], sup[n-1] unused
        for r in 0..n {
            for &(c, v) in &self.rows[r] {
                if c == r {
                    diag[r] = v;
                } else if c + 1 == r {
                    sub[r] = v;
                } else if c == r + 1 {
                    sup[r] = v;
                } else {
                    panic!(
                        "matrix is not tridiagonal: nonzero at ({r}, {c}) is not a \
                         neighbour of the diagonal"
                    );
                }
            }
        }
        (sub, diag, sup)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_triplets_are_summed() {
        // Two contributions to the same (row, col), as happens at a
        // shared node during assembly, should add rather than overwrite.
        let triplets = vec![
            Triplet { row: 0, col: 0, val: 1.0 },
            Triplet { row: 0, col: 0, val: 2.0 },
            Triplet { row: 0, col: 1, val: 5.0 },
        ];
        let m = SparseMatrix::from_triplets(2, &triplets);
        assert!((m.get(0, 0) - 3.0).abs() < 1e-12);
        assert!((m.get(0, 1) - 5.0).abs() < 1e-12);
        assert!((m.get(1, 0) - 0.0).abs() < 1e-12); // never stored
    }

    #[test]
    fn matvec_matches_hand_computation() {
        // [[2, -1], [-1, 2]] * [1, 3] = [2 - 3, -1 + 6] = [-1, 5]
        let triplets = vec![
            Triplet { row: 0, col: 0, val: 2.0 },
            Triplet { row: 0, col: 1, val: -1.0 },
            Triplet { row: 1, col: 0, val: -1.0 },
            Triplet { row: 1, col: 1, val: 2.0 },
        ];
        let m = SparseMatrix::from_triplets(2, &triplets);
        let y = m.matvec(&[1.0, 3.0]);
        assert!((y[0] - (-1.0)).abs() < 1e-12);
        assert!((y[1] - 5.0).abs() < 1e-12);
    }

    #[test]
    fn tridiagonal_bands_round_trip() {
        let triplets = vec![
            Triplet { row: 0, col: 0, val: 2.0 },
            Triplet { row: 0, col: 1, val: -1.0 },
            Triplet { row: 1, col: 0, val: -1.0 },
            Triplet { row: 1, col: 1, val: 2.0 },
            Triplet { row: 1, col: 2, val: -1.0 },
            Triplet { row: 2, col: 1, val: -1.0 },
            Triplet { row: 2, col: 2, val: 2.0 },
        ];
        let m = SparseMatrix::from_triplets(3, &triplets);
        let (sub, diag, sup) = m.to_tridiagonal_bands();
        assert!((diag[0] - 2.0).abs() < 1e-12);
        assert!((diag[1] - 2.0).abs() < 1e-12);
        assert!((diag[2] - 2.0).abs() < 1e-12);
        assert!((sup[0] - (-1.0)).abs() < 1e-12);
        assert!((sub[1] - (-1.0)).abs() < 1e-12);
        assert!((sup[1] - (-1.0)).abs() < 1e-12);
        assert!((sub[2] - (-1.0)).abs() < 1e-12);
    }
}
