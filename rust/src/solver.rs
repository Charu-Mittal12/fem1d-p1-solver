//! Solving K u = F.
//!
//! Direct solve: after Dirichlet elimination the matrix is still
//! tridiagonal (1D P1 elements only couple nearest-neighbour nodes),
//! so we solve it directly and exactly with the Thomas algorithm
//! (a specialised Gaussian elimination for tridiagonal systems) rather
//! than reaching for a general sparse LU crate.
//!
//! CG solve: a hand-written, unpreconditioned conjugate-gradient
//! solver, mirroring the optional-extra part of the Python solution.
//! It only needs the matrix's matvec, so it works against the same
//! `SparseMatrix` used for assembly.

use crate::sparse::SparseMatrix;

/// Thomas algorithm for a tridiagonal system with bands (sub, diag, sup).
/// sub[i] = A[i, i-1] (sub[0] unused), sup[i] = A[i, i+1] (sup[n-1] unused).
pub fn thomas_solve(sub: &[f64], diag: &[f64], sup: &[f64], rhs: &[f64]) -> Vec<f64> {
    let n = diag.len();
    let mut c_prime = vec![0.0; n];
    let mut d_prime = vec![0.0; n];

    c_prime[0] = sup[0] / diag[0];
    d_prime[0] = rhs[0] / diag[0];

    for i in 1..n {
        let denom = diag[i] - sub[i] * c_prime[i - 1];
        c_prime[i] = if i < n - 1 { sup[i] / denom } else { 0.0 };
        d_prime[i] = (rhs[i] - sub[i] * d_prime[i - 1]) / denom;
    }

    let mut x = vec![0.0; n];
    x[n - 1] = d_prime[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = d_prime[i] - c_prime[i] * x[i + 1];
    }
    x
}

/// Convenience wrapper: extract the tridiagonal bands from a
/// `SparseMatrix` and solve directly.
pub fn solve_direct(k: &SparseMatrix, f: &[f64]) -> Vec<f64> {
    let (sub, diag, sup) = k.to_tridiagonal_bands();
    thomas_solve(&sub, &diag, &sup, f)
}

/// Unpreconditioned conjugate gradients. Returns (solution, iteration count).
/// `k` must be symmetric positive definite (true here after the
/// symmetric-elimination boundary treatment in `boundary.rs`).
pub fn solve_cg(k: &SparseMatrix, f: &[f64], tol: f64, max_iter: usize) -> (Vec<f64>, usize) {
    let n = k.n;
    let mut x = vec![0.0; n];
    let mut r = f.to_vec(); // r = f - K*x, x0 = 0 so r0 = f
    let mut p = r.clone();
    let mut rs_old: f64 = dot(&r, &r);

    let b_norm = dot(f, f).sqrt();
    let target = tol * b_norm.max(1e-300);

    let mut iters = 0;
    while r_norm(&r) > target && iters < max_iter {
        let ap = k.matvec(&p);
        let alpha = rs_old / dot(&p, &ap);
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let rs_new = dot(&r, &r);
        let beta = rs_new / rs_old;
        for i in 0..n {
            p[i] = r[i] + beta * p[i];
        }
        rs_old = rs_new;
        iters += 1;
    }

    (x, iters)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn r_norm(r: &[f64]) -> f64 {
    dot(r, r).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assembly::assemble_system;
    use crate::boundary::apply_dirichlet_bc;
    use crate::mesh::uniform_mesh;
    use crate::problem::f;

    #[test]
    fn thomas_solve_matches_hand_worked_example() {
        // Tridiagonal system [[2,-1,0],[-1,2,-1],[0,-1,2]] x = [1,0,1]
        // has the symmetric solution x = [1, 1, 1].
        let sub = vec![0.0, -1.0, -1.0];
        let diag = vec![2.0, 2.0, 2.0];
        let sup = vec![-1.0, -1.0, 0.0];
        let rhs = vec![1.0, 0.0, 1.0];
        let x = thomas_solve(&sub, &diag, &sup, &rhs);
        for xi in x {
            assert!((xi - 1.0).abs() < 1e-10);
        }
    }

    #[test]
    fn cg_matches_direct_solve() {
        let mesh = uniform_mesh(0.0, 1.0, 40);
        let (k, load) = assemble_system(&mesh, f);
        let (k_bc, f_bc) = apply_dirichlet_bc(&k, &load, &[0, mesh.n_nodes() - 1], &[0.0, 0.0]);
        let u_direct = solve_direct(&k_bc, &f_bc);
        let (u_cg, _) = solve_cg(&k_bc, &f_bc, 1e-10, 10_000);
        for (a, b) in u_direct.iter().zip(u_cg.iter()) {
            assert!((a - b).abs() < 1e-8);
        }
    }
}
