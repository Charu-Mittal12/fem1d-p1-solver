//! Element-level (local) quantities for linear (P1) finite elements on
//! an interval \[x1, x2\] of length h = x2 - x1. Mirrors
//! `python/fem1d/element.py` -- see that file for the full derivation
//! of the local stiffness matrix from the two "hat" shape functions;
//! the short version is repeated here.
//!
//! phi_1(x) = (x2 - x) / h,  phi_2(x) = (x - x1) / h, with constant
//! derivatives -1/h and 1/h. The local stiffness entries
//! K_ij = integral phi_i' phi_j' dx are then just (derivative product)
//! times the element length h, giving
//!
//! ```text
//! K = (1/h) * [[ 1, -1],
//!              [-1,  1]]
//! ```
//!
//! which is exactly the matrix quoted in the brief.
//!
//! The local load vector F_i = integral f(x) phi_i(x) dx is evaluated
//! with 2-point Gauss-Legendre quadrature (exact up to cubic
//! polynomials) -- more than accurate enough that the quadrature error
//! is negligible next to the O(h^2) discretisation error of the method,
//! while staying simple to implement.

/// 2-point Gauss-Legendre nodes on the reference interval [-1, 1].
pub const GAUSS_POINTS: [f64; 2] = [-0.5773502691896258, 0.5773502691896258]; // +/- 1/sqrt(3)
pub const GAUSS_WEIGHTS: [f64; 2] = [1.0, 1.0];

/// Local 2x2 stiffness matrix for an element of length h.
pub fn local_stiffness(h: f64) -> [[f64; 2]; 2] {
    let inv_h = 1.0 / h;
    [[inv_h, -inv_h], [-inv_h, inv_h]]
}

/// Local 2-vector load, integrating f(x) * phi_i(x) with 2-point
/// Gauss-Legendre quadrature mapped from [-1, 1] onto [x1, x2].
pub fn local_load(x1: f64, x2: f64, f: impl Fn(f64) -> f64) -> [f64; 2] {
    let h = x2 - x1;
    let jacobian = h / 2.0;

    let mut f1 = 0.0;
    let mut f2 = 0.0;
    for i in 0..2 {
        let xi = GAUSS_POINTS[i];
        let w = GAUSS_WEIGHTS[i];
        let x = x1 + (xi + 1.0) * h / 2.0;

        let phi1 = (x2 - x) / h;
        let phi2 = (x - x1) / h;
        let f_val = f(x);

        f1 += w * f_val * phi1;
        f2 += w * f_val * phi2;
    }
    [f1 * jacobian, f2 * jacobian]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_stiffness_matches_brief() {
        let h = 0.25;
        let k = local_stiffness(h);
        assert!((k[0][0] - 4.0).abs() < 1e-12);
        assert!((k[0][1] - (-4.0)).abs() < 1e-12);
        assert!((k[1][0] - (-4.0)).abs() < 1e-12);
        assert!((k[1][1] - 4.0).abs() < 1e-12);
        // Rows/cols sum to zero: constants are in the null space.
        assert!((k[0][0] + k[0][1]).abs() < 1e-12);
        assert!((k[1][0] + k[1][1]).abs() < 1e-12);
    }

    #[test]
    fn local_load_exact_for_constant_f() {
        // f(x) = c: each shape function integrates to h/2 over the
        // element, so each load entry should be c * h / 2 exactly
        // (our 2-point Gauss rule is exact for this).
        let (x0, x1) = (0.3, 0.5);
        let h = x1 - x0;
        let f = local_load(x0, x1, |_x| 2.0);
        assert!((f[0] - 2.0 * h / 2.0).abs() < 1e-12);
        assert!((f[1] - 2.0 * h / 2.0).abs() < 1e-12);
    }
}
