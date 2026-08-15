//! L2 and H1 (energy) error norms of the FE solution against the known
//! exact solution. Mirrors `python/fem1d/solver.py::compute_errors`.
//!
//! * L2 error:  sqrt( integral (u_h - u)^2 dx )       -- theory: O(h^2)
//! * H1 error:  sqrt( integral (u_h' - u')^2 dx )     -- theory: O(h^1)
//!
//! Both use the same 2-point Gauss quadrature as the load-vector
//! assembly, evaluating the piecewise-linear u_h element by element.

use crate::element::{GAUSS_POINTS, GAUSS_WEIGHTS};
use crate::mesh::Mesh;

pub fn compute_errors(
    mesh: &Mesh,
    u_h: &[f64],
    u_exact: impl Fn(f64) -> f64,
    du_exact: impl Fn(f64) -> f64,
) -> (f64, f64) {
    let mut l2_sq = 0.0;
    let mut h1_sq = 0.0;

    for e in 0..mesh.n_elements() {
        let x0 = mesh.nodes[e];
        let x1 = mesh.nodes[e + 1];
        let h = x1 - x0;
        let u0 = u_h[e];
        let u1 = u_h[e + 1];

        let duh_dx = (u1 - u0) / h;
        let jacobian = h / 2.0;

        for i in 0..2 {
            let xi = GAUSS_POINTS[i];
            let w = GAUSS_WEIGHTS[i];
            let x = x0 + (xi + 1.0) * h / 2.0;

            let uh = u0 + (u1 - u0) * (x - x0) / h;
            let err_val = uh - u_exact(x);
            let err_deriv = duh_dx - du_exact(x);

            l2_sq += w * err_val * err_val * jacobian;
            h1_sq += w * err_deriv * err_deriv * jacobian;
        }
    }

    (l2_sq.sqrt(), h1_sq.sqrt())
}
