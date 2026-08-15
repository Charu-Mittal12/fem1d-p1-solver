//! Global assembly for the 1D P1 FEM system K u = F. Mirrors
//! `python/fem1d/assembly.py`: for each element we compute its local
//! 2x2 stiffness matrix and local 2-vector load, then scatter-add
//! those contributions into global (row, col, value) triplets / a
//! dense load vector, by hand -- no library assembly routine.

use crate::element::{local_load, local_stiffness};
use crate::mesh::Mesh;
use crate::sparse::{SparseMatrix, Triplet};

pub fn assemble_system(mesh: &Mesh, f: impl Fn(f64) -> f64 + Copy) -> (SparseMatrix, Vec<f64>) {
    let n_nodes = mesh.n_nodes();
    let mut load = vec![0.0; n_nodes];
    let mut triplets: Vec<Triplet> = Vec::new();

    for e in 0..mesh.n_elements() {
        // Global node indices of this element's two local nodes.
        let n0 = e;
        let n1 = e + 1;
        let x0 = mesh.nodes[n0];
        let x1 = mesh.nodes[n1];
        let h = x1 - x0;

        let k_local = local_stiffness(h);
        let f_local = local_load(x0, x1, f);
        let dofs = [n0, n1];

        // Scatter-add the 2x2 local stiffness block into the global
        // triplet list, entry by entry.
        for a in 0..2 {
            for b in 0..2 {
                triplets.push(Triplet {
                    row: dofs[a],
                    col: dofs[b],
                    val: k_local[a][b],
                });
            }
        }

        // Scatter-add the local load vector into the global load vector.
        for a in 0..2 {
            load[dofs[a]] += f_local[a];
        }
    }

    let k = SparseMatrix::from_triplets(n_nodes, &triplets);
    (k, load)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::uniform_mesh;
    use crate::problem::f;

    #[test]
    fn assembled_stiffness_is_symmetric_and_singular() {
        let mesh = uniform_mesh(0.0, 1.0, 10);
        let (k, _) = assemble_system(&mesh, f);
        let n = k.n;
        // Symmetric.
        for r in 0..n {
            for &(c, v) in &k.rows[r] {
                assert!((v - k.get(c, r)).abs() < 1e-10, "K not symmetric at ({r},{c})");
            }
        }
        // Pure-Neumann stiffness (before BCs) is singular: the constant
        // vector is in its null space (row sums are zero).
        let ones = vec![1.0; n];
        let y = k.matvec(&ones);
        for v in y {
            assert!(v.abs() < 1e-10);
        }
    }
}
