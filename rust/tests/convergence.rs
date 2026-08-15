//! Integration test: solves the full problem at increasing mesh
//! resolution and checks the L2 error shrinks at close to the
//! theoretical rate of 2, mirroring
//! `python/tests/test_fem1d.py::test_solution_converges_to_exact_solution`.

use fem1d::assembly::assemble_system;
use fem1d::boundary::apply_dirichlet_bc;
use fem1d::errors::compute_errors;
use fem1d::mesh::uniform_mesh;
use fem1d::problem::{du_exact, f, u_exact, DOMAIN};
use fem1d::solver::solve_direct;

#[test]
fn l2_error_converges_at_rate_two() {
    let mut errors = Vec::new();
    for &n in &[10usize, 20, 40, 80] {
        let mesh = uniform_mesh(DOMAIN.0, DOMAIN.1, n);
        let (k, load) = assemble_system(&mesh, f);
        let (k_bc, f_bc) =
            apply_dirichlet_bc(&k, &load, &[0, mesh.n_nodes() - 1], &[0.0, 0.0]);
        let u_h = solve_direct(&k_bc, &f_bc);
        let (l2_err, _) = compute_errors(&mesh, &u_h, u_exact, du_exact);
        errors.push(l2_err);
    }

    // Monotonically decreasing.
    for w in errors.windows(2) {
        assert!(w[1] < w[0], "L2 error did not decrease: {:?}", errors);
    }

    // Observed rate over the last refinement should be close to 2.
    let observed_rate =
        (errors[errors.len() - 2] / errors[errors.len() - 1]).ln() / (2f64).ln();
    assert!(
        (1.9..2.1).contains(&observed_rate),
        "observed L2 rate {observed_rate} not close to 2"
    );
}
