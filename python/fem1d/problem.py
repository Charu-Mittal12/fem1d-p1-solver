"""
The specific boundary value problem being solved:

    -u''(x) = f(x)      on (0, 1)
    u(0) = u(1) = 0

with f(x) = pi^2 * sin(pi * x), whose exact solution is u(x) = sin(pi * x).

Kept in one place so the manufactured solution used for verification is
unambiguous and can't drift out of sync with the source term.
"""

import numpy as np

DOMAIN = (0.0, 1.0)


def f(x):
    """Source term (right-hand side of -u'' = f)."""
    return (np.pi ** 2) * np.sin(np.pi * x)


def u_exact(x):
    """Known exact solution, used only to measure the discretisation error."""
    return np.sin(np.pi * x)


def du_exact(x):
    """Derivative of the exact solution, needed for the H1 (energy) error."""
    return np.pi * np.cos(np.pi * x)
