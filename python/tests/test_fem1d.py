"""
Small sanity-check test suite. These are not exhaustive, but each one
checks a specific claim made in the code comments / README, so a
failure here points at a concrete, wrong assumption.
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fem1d.mesh import uniform_mesh
from fem1d.element import local_stiffness, local_load
from fem1d.assembly import assemble_system
from fem1d.boundary import apply_dirichlet_bc
from fem1d.solver import solve_direct, solve_cg, compute_errors
from fem1d.problem import f, u_exact, du_exact, DOMAIN


def test_mesh_has_n_plus_1_nodes():
    mesh = uniform_mesh(0.0, 1.0, 7)
    assert mesh.n_nodes == 8
    assert mesh.n_elements == 7
    assert np.isclose(mesh.nodes[0], 0.0)
    assert np.isclose(mesh.nodes[-1], 1.0)


def test_local_stiffness_matches_brief():
    h = 0.25
    K = local_stiffness(h)
    expected = (1.0 / h) * np.array([[1.0, -1.0], [-1.0, 1.0]])
    assert np.allclose(K, expected)
    # Rows/cols should sum to zero (constant functions are in the null
    # space of the stiffness operator).
    assert np.allclose(K.sum(axis=0), 0.0)
    assert np.allclose(K.sum(axis=1), 0.0)


def test_local_load_exact_for_constant_f():
    # For f(x) = c (a constant), each local load entry should be
    # c * h / 2 (each shape function integrates to h/2 over the
    # element), and our 2-point Gauss rule is exact for this.
    x0, x1 = 0.3, 0.5
    h = x1 - x0
    F = local_load(x0, x1, lambda x: 2.0 * np.ones_like(x))
    assert np.allclose(F, [2.0 * h / 2.0, 2.0 * h / 2.0])


def test_assembled_stiffness_is_symmetric_and_singular():
    mesh = uniform_mesh(0.0, 1.0, 10)
    K, _ = assemble_system(mesh, f)
    K_dense = K.toarray()
    assert np.allclose(K_dense, K_dense.T)
    # Pure Neumann stiffness matrix (before BCs) is singular: constant
    # vector is in its null space.
    assert np.allclose(K_dense @ np.ones(mesh.n_nodes), 0.0, atol=1e-10)


def test_boundary_conditions_pin_endpoints():
    mesh = uniform_mesh(0.0, 1.0, 10)
    K, F = assemble_system(mesh, f)
    K_bc, F_bc = apply_dirichlet_bc(K, F, [0, mesh.n_nodes - 1], [0.0, 0.0])
    u_h = solve_direct(K_bc, F_bc)
    assert np.isclose(u_h[0], 0.0, atol=1e-12)
    assert np.isclose(u_h[-1], 0.0, atol=1e-12)


def test_solution_converges_to_exact_solution():
    errors = []
    for n in [10, 20, 40, 80]:
        mesh = uniform_mesh(*DOMAIN, n)
        K, F = assemble_system(mesh, f)
        K_bc, F_bc = apply_dirichlet_bc(K, F, [0, mesh.n_nodes - 1], [0.0, 0.0])
        u_h = solve_direct(K_bc, F_bc)
        l2_err, h1_err = compute_errors(mesh, u_h, u_exact, du_exact)
        errors.append(l2_err)

    # Errors should shrink...
    assert all(errors[i] > errors[i + 1] for i in range(len(errors) - 1))
    # ...at close to the theoretical L2 rate of 2 (halving h should
    # quarter the L2 error).
    observed_rate = np.log(errors[-2] / errors[-1]) / np.log(2)
    assert 1.9 < observed_rate < 2.1


def test_cg_matches_direct_solve():
    mesh = uniform_mesh(*DOMAIN, 40)
    K, F = assemble_system(mesh, f)
    K_bc, F_bc = apply_dirichlet_bc(K, F, [0, mesh.n_nodes - 1], [0.0, 0.0])
    u_direct = solve_direct(K_bc, F_bc)
    u_cg, _ = solve_cg(K_bc, F_bc)
    assert np.allclose(u_direct, u_cg, atol=1e-8)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
