"""
Global assembly for the 1D P1 FEM system K u = F.

The brief asks for the scatter-add loop to be written by hand rather
than delegated to a library assembler. We do that here: for each
element we compute its local 2x2 stiffness matrix and local 2-vector
load, and "scatter" (add) their entries into (row, col, value) triplet
lists / a dense load vector at the global degree-of-freedom indices of
that element's two nodes.

Because a node can be shared by two elements, contributions to the
same (row, col) pair legitimately arrive more than once; this is why
we accumulate triplets and let `scipy.sparse.coo_matrix` sum duplicates
on conversion, rather than writing into a dense/sparse matrix in place
(which would silently overwrite instead of add).
"""

import numpy as np
from scipy.sparse import coo_matrix

from .element import local_stiffness, local_load
from .mesh import Mesh


def assemble_system(mesh: Mesh, f):
    """Assemble the global stiffness matrix K and load vector F.

    Returns
    -------
    K : scipy.sparse.csr_matrix, shape (n_nodes, n_nodes)
    F : np.ndarray, shape (n_nodes,)
    """
    n_nodes = mesh.n_nodes
    F = np.zeros(n_nodes)

    rows = []
    cols = []
    vals = []

    for e in range(mesh.n_elements):
        # Global node indices of this element's two local nodes.
        n0, n1 = e, e + 1
        x0, x1 = mesh.nodes[n0], mesh.nodes[n1]
        h = x1 - x0

        k_local = local_stiffness(h)
        f_local = local_load(x0, x1, f)

        global_dofs = (n0, n1)

        # Scatter-add the 2x2 local stiffness block into the global
        # triplet lists, one entry at a time.
        for a in range(2):
            for b in range(2):
                rows.append(global_dofs[a])
                cols.append(global_dofs[b])
                vals.append(k_local[a, b])

        # Scatter-add the local load vector into the global load vector.
        for a in range(2):
            F[global_dofs[a]] += f_local[a]

    # coo_matrix sums entries that share the same (row, col), which is
    # exactly the "add" behaviour we need at shared nodes.
    K = coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
    return K, F
