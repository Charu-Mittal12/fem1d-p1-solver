"""
Solving the assembled linear system and measuring the discretisation
error against the known exact solution.

Two error norms are reported:

* L2 error:  ||u_h - u||_L2 = sqrt( integral (u_h - u)^2 dx )
  Standard FEM theory for P1 elements predicts O(h^2) convergence.

* H1 (energy) error: ||u_h - u||_H1 = sqrt( integral (u_h' - u')^2 dx )
  Standard theory predicts one power of h less, O(h^1), because
  differentiating a piecewise-linear interpolant throws away an order
  of accuracy.

Both are computed with the same 2-point Gauss quadrature used for the
load vector, evaluating u_h element-by-element from its nodal values.
"""

import numpy as np
from scipy.sparse.linalg import spsolve, cg

from .element import _GAUSS_POINTS, _GAUSS_WEIGHTS
from .mesh import Mesh


def solve_direct(K, F) -> np.ndarray:
    """Solve K u = F with a sparse direct solver."""
    return spsolve(K.tocsr(), F)


def solve_cg(K, F, tol: float = 1e-10, maxiter: int = 10000):
    """Solve K u = F with (unpreconditioned) conjugate gradients.

    Returns (u, n_iterations). K must be symmetric positive definite,
    which is why boundary.apply_dirichlet_bc uses symmetric elimination
    rather than simple row overwriting.
    """
    iterations = [0]

    def _count(_xk):
        iterations[0] += 1

    u, info = cg(K.tocsr(), F, rtol=tol, maxiter=maxiter, callback=_count)
    if info != 0:
        raise RuntimeError(f"CG did not converge (info={info})")
    return u, iterations[0]


def compute_errors(mesh: Mesh, u_h: np.ndarray, u_exact, du_exact):
    """Compute the L2 and H1 (energy) errors of the FE solution u_h.

    u_h is piecewise-linear (given by its nodal values); on each
    element we evaluate it and its constant derivative directly, then
    integrate the squared error against the exact solution with
    2-point Gauss quadrature.
    """
    l2_sq = 0.0
    h1_sq = 0.0

    for e in range(mesh.n_elements):
        x0, x1 = mesh.nodes[e], mesh.nodes[e + 1]
        h = x1 - x0
        u0, u1 = u_h[e], u_h[e + 1]

        # Constant slope of the FE solution on this element.
        duh_dx = (u1 - u0) / h

        x_quad = x0 + (_GAUSS_POINTS + 1.0) * h / 2.0
        # Linear interpolation of the nodal values at the quad points.
        uh_quad = u0 + (u1 - u0) * (x_quad - x0) / h

        err_val = uh_quad - u_exact(x_quad)
        err_deriv = duh_dx - du_exact(x_quad)

        jacobian = h / 2.0
        l2_sq += np.sum(_GAUSS_WEIGHTS * err_val ** 2) * jacobian
        h1_sq += np.sum(_GAUSS_WEIGHTS * err_deriv ** 2) * jacobian

    return np.sqrt(l2_sq), np.sqrt(h1_sq)
