"""
Driver script for the 1D P1-FEM solve of  -u'' = pi^2 sin(pi x)  on (0,1),
u(0) = u(1) = 0.

Runs the solve for a sequence of mesh sizes, reports L2 / H1 errors and
their observed convergence rates, and (optionally) reports how many CG
iterations are needed at each mesh size. Produces:

  - a printed table on stdout
  - convergence_plot.png (log-log error vs. h)

Usage:
    python run_convergence.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless: just save the figure, don't try to pop a window
import matplotlib.pyplot as plt

from fem1d.mesh import uniform_mesh
from fem1d.assembly import assemble_system
from fem1d.boundary import apply_dirichlet_bc
from fem1d.solver import solve_direct, solve_cg, compute_errors
from fem1d.problem import f, u_exact, du_exact, DOMAIN

N_VALUES = [10, 20, 40, 80, 160]


def flat_forcing(x):
    """A generic RHS (f(x) = 1) used only for the bonus CG-growth demo
    below -- see the note in main() about why the *problem's own* RHS
    is a poor illustration of typical CG behaviour."""
    return np.ones_like(x)


def run_one(n_elements: int):
    mesh = uniform_mesh(*DOMAIN, n_elements)
    h = mesh.nodes[1] - mesh.nodes[0]  # uniform mesh -> constant h

    K, F = assemble_system(mesh, f)

    # u(0) = u(1) = 0: the boundary dofs are the first and last nodes.
    boundary_dofs = [0, mesh.n_nodes - 1]
    boundary_values = [0.0, 0.0]
    K_bc, F_bc = apply_dirichlet_bc(K, F, boundary_dofs, boundary_values)

    u_h = solve_direct(K_bc, F_bc)
    l2_err, h1_err = compute_errors(mesh, u_h, u_exact, du_exact)

    _, cg_iters = solve_cg(K_bc, F_bc)

    return h, l2_err, h1_err, cg_iters


def rate(err_prev, err_curr, h_prev, h_curr):
    """Observed convergence rate p such that err ~ C h^p."""
    return np.log(err_prev / err_curr) / np.log(h_prev / h_curr)


def main():
    results = [run_one(n) for n in N_VALUES]

    print(f"{'n':>6} {'h':>10} {'L2 error':>14} {'L2 rate':>9} "
          f"{'H1 error':>14} {'H1 rate':>9} {'CG iters':>9}")
    for i, (n, (h, l2, h1, cg_iters)) in enumerate(zip(N_VALUES, results)):
        if i == 0:
            l2_rate_str = h1_rate_str = "   -"
        else:
            h_prev = results[i - 1][0]
            l2_rate_str = f"{rate(results[i-1][1], l2, h_prev, h):.3f}"
            h1_rate_str = f"{rate(results[i-1][2], h1, h_prev, h):.3f}"
        print(f"{n:6d} {h:10.5f} {l2:14.6e} {l2_rate_str:>9} "
              f"{h1:14.6e} {h1_rate_str:>9} {cg_iters:9d}")

    # Log-log convergence plot.
    hs = [r[0] for r in results]
    l2s = [r[1] for r in results]
    h1s = [r[2] for r in results]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.loglog(hs, l2s, "o-", label="L2 error")
    ax.loglog(hs, h1s, "s-", label="H1 (energy) error")

    # Reference slope lines, anchored at the coarsest mesh point.
    h_ref = np.array(hs)
    ax.loglog(h_ref, l2s[0] * (h_ref / h_ref[0]) ** 2, "k--", alpha=0.5,
              label="slope 2 (reference)")
    ax.loglog(h_ref, h1s[0] * (h_ref / h_ref[0]) ** 1, "k:", alpha=0.5,
              label="slope 1 (reference)")

    ax.set_xlabel("mesh size h")
    ax.set_ylabel("error")
    ax.set_title("P1-FEM convergence: -u'' = pi^2 sin(pi x)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig("convergence_plot.png", dpi=150)
    print("\nSaved convergence_plot.png")

    # --- Bonus note on the CG column above ---
    # For this particular problem, f(x) = pi^2 sin(pi x), the assembled
    # load vector is almost exactly proportional to the *first*
    # eigenvector of the discrete stiffness matrix (the tridiagonal
    # 1D-Laplacian matrix has exact eigenvectors sin(k pi x_i), same as
    # the continuous operator). CG converges in at most k iterations
    # when the RHS lies in a k-dimensional invariant subspace, so here
    # it converges in essentially *one* iteration at every mesh size --
    # not because the problem is easy in general, but because this
    # particular right-hand side is (almost) a single eigenmode.
    # That is a genuine, mesh-independent result worth reporting, but
    # it is not representative of CG's typical behaviour. To show the
    # "expected" growth in iteration count with mesh refinement, we
    # repeat the experiment with a generic RHS, f(x) = 1, which excites
    # many eigenmodes at once.
    print("\nBonus: CG iteration count for a generic RHS f(x) = 1")
    print(f"{'n':>6} {'CG iters':>9}")
    for n in N_VALUES:
        mesh = uniform_mesh(*DOMAIN, n)
        K, F = assemble_system(mesh, flat_forcing)
        K_bc, F_bc = apply_dirichlet_bc(K, F, [0, mesh.n_nodes - 1], [0.0, 0.0])
        _, cg_iters = solve_cg(K_bc, F_bc)
        print(f"{n:6d} {cg_iters:9d}")
    print("(iteration count roughly doubles with n, as expected: the "
          "condition number of the 1D stiffness matrix grows like O(n^2), "
          "so unpreconditioned CG needs O(n) iterations.)")


if __name__ == "__main__":
    main()
