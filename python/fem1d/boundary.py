"""
Applying Dirichlet boundary conditions u(0) = u(1) = 0 to the assembled
system K u = F.

We use symmetric elimination rather than the simpler "just overwrite
the row" trick, even though the latter would be enough for a direct
solve. Symmetric elimination keeps K symmetric positive definite after
the boundary rows/columns are modified, which matters for the optional
conjugate-gradient solver (CG requires an SPD matrix) and is also just
better practice, since it doesn't quietly discard the symmetry of the
original stiffness matrix.

For a boundary dof i with prescribed value g_i:
  1. Move that dof's contribution to the right-hand side of every other
     equation:  F_j -= K[j, i] * g_i   for all j != i.
  2. Zero out row i and column i.
  3. Set K[i, i] = 1 and F[i] = g_i, so the i-th equation reads u_i = g_i.
"""

from typing import Iterable

import numpy as np
from scipy.sparse import lil_matrix


def apply_dirichlet_bc(K, F: np.ndarray, bc_dofs: Iterable[int],
                        bc_values: Iterable[float]):
    """Return (K_bc, F_bc) with Dirichlet conditions imposed.

    K is left untouched (a modified copy is returned); F is copied too.
    """
    K_bc = lil_matrix(K)  # lil supports efficient row/column edits
    F_bc = F.copy()

    bc_dofs = list(bc_dofs)
    bc_values = list(bc_values)

    for dof, value in zip(bc_dofs, bc_values):
        if value != 0.0:
            # Move this dof's known contribution onto the RHS of every
            # other row before we destroy the column.
            column = np.asarray(K_bc[:, dof].todense()).flatten()
            F_bc -= column * value
        # Zero the row and column, then pin the diagonal entry.
        K_bc.rows[dof] = [dof]
        K_bc.data[dof] = [1.0]
        for other in range(K_bc.shape[0]):
            if other == dof:
                continue
            if dof in K_bc.rows[other]:
                idx = K_bc.rows[other].index(dof)
                del K_bc.rows[other][idx]
                del K_bc.data[other][idx]
        F_bc[dof] = value

    return K_bc.tocsr(), F_bc
