//! Applying Dirichlet boundary conditions u(0) = u(1) = 0. Mirrors
//! `python/fem1d/boundary.py`: symmetric elimination, so that the
//! reduced matrix stays symmetric positive definite (needed for the
//! CG solver) rather than just overwriting the boundary rows.
//!
//! For a boundary dof i with prescribed value g_i:
//!   1. Move its contribution onto the RHS of every other equation:
//!      F_j -= K[j, i] * g_i  for all j != i.
//!   2. Zero row i and column i.
//!   3. Set K[i, i] = 1 and F[i] = g_i.

use crate::sparse::SparseMatrix;

pub fn apply_dirichlet_bc(
    k: &SparseMatrix,
    f: &[f64],
    bc_dofs: &[usize],
    bc_values: &[f64],
) -> (SparseMatrix, Vec<f64>) {
    let n = k.n;
    let mut triplets = Vec::new();
    for r in 0..n {
        for &(c, v) in &k.rows[r] {
            triplets.push(crate::sparse::Triplet { row: r, col: c, val: v });
        }
    }
    let mut k_bc = SparseMatrix::from_triplets(n, &triplets);
    let mut f_bc = f.to_vec();

    for (&dof, &value) in bc_dofs.iter().zip(bc_values.iter()) {
        if value != 0.0 {
            // Move this dof's known contribution onto the RHS of every
            // other row before the column is destroyed. Since K is
            // symmetric, column `dof` has the same entries as row `dof`.
            for row in 0..n {
                if row == dof {
                    continue;
                }
                let coeff = k_bc.get(row, dof);
                if coeff != 0.0 {
                    f_bc[row] -= coeff * value;
                }
            }
        }
        // Zero the row and column, then pin the diagonal entry.
        let neighbours: Vec<usize> = k_bc.rows[dof].iter().map(|&(c, _)| c).collect();
        for c in neighbours {
            k_bc.remove(dof, c);
        }
        for row in 0..n {
            if row != dof {
                k_bc.remove(row, dof);
            }
        }
        k_bc.set(dof, dof, 1.0);
        f_bc[dof] = value;
    }

    (k_bc, f_bc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assembly::assemble_system;
    use crate::mesh::uniform_mesh;
    use crate::problem::f;
    use crate::solver::solve_direct;

    #[test]
    fn boundary_conditions_pin_endpoints() {
        let mesh = uniform_mesh(0.0, 1.0, 10);
        let (k, load) = assemble_system(&mesh, f);
        let (k_bc, f_bc) = apply_dirichlet_bc(&k, &load, &[0, mesh.n_nodes() - 1], &[0.0, 0.0]);
        let u_h = solve_direct(&k_bc, &f_bc);
        assert!(u_h[0].abs() < 1e-12);
        assert!(u_h[mesh.n_nodes() - 1].abs() < 1e-12);
    }

    #[test]
    fn boundary_elimination_keeps_matrix_symmetric() {
        let mesh = uniform_mesh(0.0, 1.0, 10);
        let (k, load) = assemble_system(&mesh, f);
        let (k_bc, _) = apply_dirichlet_bc(&k, &load, &[0, mesh.n_nodes() - 1], &[0.0, 0.0]);
        let n = k_bc.n;
        for r in 0..n {
            for &(c, v) in &k_bc.rows[r] {
                assert!((v - k_bc.get(c, r)).abs() < 1e-10, "K_bc not symmetric at ({r},{c})");
            }
        }
    }
}
