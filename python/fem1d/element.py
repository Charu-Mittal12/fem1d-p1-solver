"""
Element-level (local) quantities for linear (P1) finite elements on an
interval [x1, x2] of length h = x2 - x1.

Derivation of the local stiffness matrix
-----------------------------------------
On a single element the two P1 shape functions are the "hat" functions
that are 1 at one endpoint and 0 at the other:

    phi_1(x) = (x2 - x) / h        phi_1(x1) = 1, phi_1(x2) = 0
    phi_2(x) = (x - x1) / h        phi_2(x1) = 0, phi_2(x2) = 1

Their derivatives are constant on the element:

    phi_1'(x) = -1/h                phi_2'(x) = 1/h

The weak form of -u'' = f is: find u with u(0) = u(1) = 0 such that for
all test functions v (also vanishing at the boundary)

    integral_0^1  u'(x) v'(x) dx  =  integral_0^1  f(x) v(x) dx

Restricting this bilinear form to a single element and evaluating it for
each pair of local shape functions gives the local stiffness matrix

    K_ij = integral_{x1}^{x2}  phi_i'(x) phi_j'(x) dx

Since phi_i' is constant on the element, this integral is just the
product of the derivatives times the element length h:

    K_11 = (-1/h)(-1/h) * h =  1/h        K_12 = (-1/h)(1/h) * h = -1/h
    K_21 =  (1/h)(-1/h) * h = -1/h        K_22 =  (1/h)(1/h) * h =  1/h

i.e. K = (1/h) * [[1, -1], [-1, 1]], which is exactly the matrix given
in the brief.

Local load vector
-----------------------------------------
The local load vector is

    F_i = integral_{x1}^{x2} f(x) phi_i(x) dx

`f` here is a smooth transcendental function (pi^2 sin(pi x)), so there
is no reason to integrate it exactly by hand. Instead we use 2-point
Gauss-Legendre quadrature mapped onto the element. It is exact for
polynomials up to degree 3, which is more than enough to make the
quadrature error negligible next to the O(h^2) discretisation error of
the method itself, while being cheap and simple to implement (no need
for a fancier rule, and a fancier rule wouldn't change the convergence
rate anyway since the FEM error dominates).
"""

import numpy as np

# 2-point Gauss-Legendre quadrature on the reference interval [-1, 1]:
# nodes at +/- 1/sqrt(3), both with weight 1.
_GAUSS_POINTS = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
_GAUSS_WEIGHTS = np.array([1.0, 1.0])


def local_stiffness(h: float) -> np.ndarray:
    """Local 2x2 stiffness matrix for an element of length h."""
    return (1.0 / h) * np.array([[1.0, -1.0], [-1.0, 1.0]])


def local_load(x1: float, x2: float, f) -> np.ndarray:
    """Local 2-vector load, integrating f(x) * phi_i(x) with 2-point
    Gauss-Legendre quadrature.

    Parameters
    ----------
    x1, x2 : element endpoints
    f      : source term, callable as f(x) for scalar or array x
    """
    h = x2 - x1
    # Map Gauss points from [-1, 1] to [x1, x2]: x = x1 + (xi + 1) * h / 2
    x_quad = x1 + (_GAUSS_POINTS + 1.0) * h / 2.0
    f_quad = f(x_quad)

    # Shape functions evaluated at the mapped quadrature points.
    phi1 = (x2 - x_quad) / h
    phi2 = (x_quad - x1) / h

    # The Jacobian of the map from [-1, 1] to [x1, x2] is h / 2, and the
    # quadrature weights already sum to the length (2) of the reference
    # interval, so each contribution is weighted by (h / 2).
    jacobian = h / 2.0
    F1 = np.sum(_GAUSS_WEIGHTS * f_quad * phi1) * jacobian
    F2 = np.sum(_GAUSS_WEIGHTS * f_quad * phi2) * jacobian

    return np.array([F1, F2])
