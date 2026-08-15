//! Driver: solves -u'' = pi^2 sin(pi x) on (0,1), u(0)=u(1)=0 with P1
//! FEM for a sequence of mesh sizes, reports L2 / H1 errors and their
//! observed convergence rates, cross-checks the direct solve against
//! CG, and (bonus) shows how CG's iteration count grows with mesh
//! refinement for a generic right-hand side. Mirrors
//! `python/run_convergence.py`.

use fem1d::assembly::assemble_system;
use fem1d::boundary::apply_dirichlet_bc;
use fem1d::errors::compute_errors;
use fem1d::mesh::uniform_mesh;
use fem1d::problem::{du_exact, f, u_exact, DOMAIN};
use fem1d::solver::{solve_cg, solve_direct};

const N_VALUES: [usize; 5] = [10, 20, 40, 80, 160];

struct RunResult {
    h: f64,
    l2_err: f64,
    h1_err: f64,
    cg_iters: usize,
}

fn run_one(n_elements: usize) -> RunResult {
    let mesh = uniform_mesh(DOMAIN.0, DOMAIN.1, n_elements);
    let h = mesh.nodes[1] - mesh.nodes[0];

    let (k, load) = assemble_system(&mesh, f);

    let boundary_dofs = [0usize, mesh.n_nodes() - 1];
    let boundary_values = [0.0, 0.0];
    let (k_bc, f_bc) = apply_dirichlet_bc(&k, &load, &boundary_dofs, &boundary_values);

    let u_h = solve_direct(&k_bc, &f_bc);
    let (l2_err, h1_err) = compute_errors(&mesh, &u_h, u_exact, du_exact);

    let (u_cg, cg_iters) = solve_cg(&k_bc, &f_bc, 1e-10, 100_000);
    // Sanity check: the direct and iterative solves must agree closely.
    let max_diff = u_h
        .iter()
        .zip(u_cg.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(
        max_diff < 1e-6,
        "direct and CG solves disagree by {max_diff} for n={n_elements}"
    );

    RunResult { h, l2_err, h1_err, cg_iters }
}

fn rate(err_prev: f64, err_curr: f64, h_prev: f64, h_curr: f64) -> f64 {
    (err_prev / err_curr).ln() / (h_prev / h_curr).ln()
}

/// A generic (non-eigenmode) forcing used only for the bonus CG-growth
/// demo -- see the comment in main() below.
fn flat_forcing(_x: f64) -> f64 {
    1.0
}

fn main() {
    let results: Vec<RunResult> = N_VALUES.iter().map(|&n| run_one(n)).collect();

    println!(
        "{:>6} {:>10} {:>14} {:>9} {:>14} {:>9} {:>9}",
        "n", "h", "L2 error", "L2 rate", "H1 error", "H1 rate", "CG iters"
    );
    for (i, (&n, r)) in N_VALUES.iter().zip(results.iter()).enumerate() {
        if i == 0 {
            println!(
                "{:6} {:10.5} {:14.6e} {:>9} {:14.6e} {:>9} {:9}",
                n, r.h, r.l2_err, "-", r.h1_err, "-", r.cg_iters
            );
        } else {
            let prev = &results[i - 1];
            let l2_rate = rate(prev.l2_err, r.l2_err, prev.h, r.h);
            let h1_rate = rate(prev.h1_err, r.h1_err, prev.h, r.h);
            println!(
                "{:6} {:10.5} {:14.6e} {:9.3} {:14.6e} {:9.3} {:9}",
                n, r.h, r.l2_err, l2_rate, r.h1_err, h1_rate, r.cg_iters
            );
        }
    }

    // --- Bonus note on the CG column above ---
    // For this problem, f(x) = pi^2 sin(pi x), the assembled load
    // vector is almost exactly proportional to the first eigenvector
    // of the discrete stiffness matrix (the tridiagonal 1D-Laplacian
    // matrix has exact eigenvectors sin(k pi x_i), same as the
    // continuous operator). CG converges in at most k iterations when
    // the RHS lies in a k-dimensional invariant subspace, so it
    // converges in essentially one iteration here at every mesh size --
    // not because the problem is easy in general, but because this
    // particular RHS is (almost) a single eigenmode. To show the
    // "expected" growth in iteration count with mesh refinement, we
    // repeat the experiment with a generic RHS, f(x) = 1, which excites
    // many eigenmodes at once.
    println!("\nBonus: CG iteration count for a generic RHS f(x) = 1");
    println!("{:>6} {:>9}", "n", "CG iters");
    for &n in N_VALUES.iter() {
        let mesh = uniform_mesh(DOMAIN.0, DOMAIN.1, n);
        let (k, load) = assemble_system(&mesh, flat_forcing);
        let boundary_dofs = [0usize, mesh.n_nodes() - 1];
        let boundary_values = [0.0, 0.0];
        let (k_bc, f_bc) = apply_dirichlet_bc(&k, &load, &boundary_dofs, &boundary_values);
        let (_, cg_iters) = solve_cg(&k_bc, &f_bc, 1e-10, 100_000);
        println!("{:6} {:9}", n, cg_iters);
    }
    println!(
        "(iteration count roughly doubles with n, as expected: the condition \
         number of the 1D stiffness matrix grows like O(n^2), so unpreconditioned \
         CG needs O(n) iterations.)"
    );
}
