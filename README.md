# 1D P1 Finite Element Solver

Solves the two-point boundary value problem

```
-u''(x) = f(x)   on (0, 1)
u(0) = u(1) = 0
```

with `f(x) = pi^2 sin(pi x)`, exact solution `u(x) = sin(pi x)`, using
linear (P1) finite elements. Implemented independently in Python and
Rust. The two implementations mirror each other module-for-module
(`python/fem1d/foo.py` <-> `rust/src/foo.rs`) so they can be read side
by side.

## Repository layout

```
python/
  fem1d/
    mesh.py       -- uniform mesh generation
    problem.py    -- f, exact solution, exact derivative
    element.py    -- local stiffness matrix + local load vector
    assembly.py   -- global scatter-add assembly loop (hand-written)
    boundary.py   -- Dirichlet BC via symmetric elimination
    solver.py     -- direct solve, CG solve, L2/H1 error norms
  run_convergence.py  -- driver: table + convergence_plot.png
  tests/test_fem1d.py -- pytest suite
  requirements.txt

rust/
  src/
    mesh.rs, problem.rs, element.rs, sparse.rs,
    assembly.rs, boundary.rs, solver.rs, errors.rs, lib.rs, main.rs
  tests/convergence.rs  -- integration test
  Cargo.toml
```

## How to run

### Python

```bash
cd python
pip install -r requirements.txt
python run_convergence.py     # prints the table, writes convergence_plot.png
python -m pytest tests/ -v    # unit tests
```

### Rust

```bash
cd rust
cargo run --release   # prints the same table
cargo test             # unit + integration tests
```

Both need no data files and no network access. The Rust build uses no
external crates at all (see "Design decisions" below).

## Results

Both implementations produce the same numbers (to displayed precision)
for `n = 10, 20, 40, 80, 160` elements:

```
     n          h       L2 error   L2 rate       H1 error   H1 rate  CG iters
    10    0.10000   5.797685e-03         -   2.011864e-01         -         1
    20    0.05000   1.452801e-03     1.997   1.006967e-01     0.999         1
    40    0.02500   3.634119e-04     1.999   5.036130e-02     1.000         1
    80    0.01250   9.086622e-05     2.000   2.518227e-02     1.000         1
   160    0.00625   2.271738e-05     2.000   1.259134e-02     1.000         1
```

![convergence plot](python/convergence_plot.png)

**Does this match theory?** Yes. Standard a priori error estimates for
P1 finite elements give

* `||u - u_h||_L2 = O(h^2)`
* `||u - u_h||_H1 = O(h^1)` (one order worse, because differentiating a
  piecewise-linear interpolant discards an order of accuracy)

The observed rates above are 2.00 and 1.00 respectively -- essentially
exact agreement (the small deviations at coarse `n` are higher-order
terms that die out as `h -> 0`, exactly as expected).

### Optional extra: CG iteration count

The optional extra asks how the CG iteration count grows with mesh
refinement. The honest, slightly surprising answer for *this specific
problem* is: **it doesn't grow -- it stays at 1 iteration for every
mesh size tested.**

That's a genuine result, not a bug, and it has a clean explanation.
The assembled stiffness matrix is the standard tridiagonal 1D discrete
Laplacian, whose eigenvectors are *exactly* `sin(k*pi*x_i)` for
`k = 1, ..., n-1` (same eigenvectors as the continuous operator,
independent of mesh size). Our forcing term is `f(x) = pi^2 sin(pi x)`
-- itself a single mode -- so the assembled load vector is almost
exactly proportional to the `k=1` eigenvector. Conjugate gradients
converges in at most `k` iterations whenever the right-hand side lies
in a `k`-dimensional invariant subspace of the matrix; here `k = 1`, so
CG converges (to `1e-10` relative tolerance) in essentially one step,
regardless of `n`.

That's a real property of this particular problem, but it's not
representative of CG's typical behaviour, so to show the "expected"
growth in iteration count, the driver also runs the same solver with a
generic right-hand side, `f(x) = 1`, which excites many eigenmodes at
once:

```
Bonus: CG iteration count for a generic RHS f(x) = 1
     n  CG iters
    10         5
    20        10
    40        20
    80        40
   160        80
```

Here the iteration count grows linearly with `n` (doubling each time
`n` doubles), which matches the standard estimate for unpreconditioned
CG: the condition number of the 1D stiffness matrix grows like
`O(n^2)` (its smallest eigenvalue shrinks like `O(h^2)` while the
largest stays `O(1)`), and CG's iteration count to reach a fixed
relative tolerance scales like `O(sqrt(kappa)) = O(n)`.

## Design decisions

**Local stiffness matrix.** On an element `[x1, x2]` of length `h`,
the two P1 "hat" shape functions are `phi_1(x) = (x2-x)/h` and
`phi_2(x) = (x-x1)/h`, with constant derivatives `-1/h` and `1/h`. The
weak form of `-u'' = f` is `integral u' v' dx = integral f v dx`, so
the local stiffness entries are
`K_ij = integral_{x1}^{x2} phi_i' phi_j' dx`, which (since the
derivatives are constant) is just `(derivative_i * derivative_j) * h`.
Working this out for all four `(i,j)` pairs gives exactly the matrix
quoted in the brief, `(1/h) * [[1,-1],[-1,1]]`.

**Local load vector / quadrature choice.** `f` is a smooth
transcendental function (`pi^2 sin(pi x)`), so there's no reason to
integrate it by hand. We used 2-point Gauss-Legendre quadrature
(exact for polynomials up to degree 3) mapped onto each element. This
is more than accurate enough that quadrature error is negligible next
to the method's own `O(h^2)` discretisation error, while being simple
and cheap. The same quadrature rule is reused to compute the L2/H1
error norms, evaluating the piecewise-linear FE solution and the exact
solution at the same quadrature points.

**Assembly.** Both implementations write the scatter-add loop by
hand, as requested: for each element, compute its local 2x2 stiffness
matrix and local 2-vector load, then push `(row, col, value)` triplets
/ accumulate into the load vector at the element's two global node
indices. Because interior nodes are shared by two elements,
contributions to the same `(row, col)` legitimately arrive twice; both
implementations rely on the sparse-matrix constructor to *sum*
duplicate triplets (`scipy.sparse.coo_matrix` in Python, a
hand-written `HashMap`-based accumulator in Rust) rather than writing
in place, which would silently overwrite instead of add.

**Boundary conditions.** Both implementations use *symmetric*
elimination rather than simply overwriting the boundary rows: for each
boundary dof with prescribed value `g`, the dof's contribution is first
moved onto the right-hand side of every other equation
(`F_j -= K[j,i]*g`), then the row and column are zeroed and the
diagonal entry pinned to 1. This keeps the reduced matrix symmetric
positive definite, which matters for the CG solver (CG requires SPD)
and is generally better practice than the simpler row-overwrite trick,
which would leave the matrix non-symmetric.

**Direct solve.** After boundary elimination the matrix is still
exactly tridiagonal, since 1D P1 elements only ever couple a node to
its immediate neighbours. Python uses `scipy.sparse.linalg.spsolve`
(a general sparse LU); Rust uses the Thomas algorithm, a specialised
`O(n)` direct solve for tridiagonal systems, implemented by hand rather
than reaching for a general linear-algebra crate.

**Iterative solve (optional extra).** Python uses
`scipy.sparse.linalg.cg`; Rust implements a small unpreconditioned
conjugate-gradient solver by hand, operating only through the sparse
matrix's matrix-vector product, so it works unmodified against the
same assembled system.

**No external Rust crates.** `rust/Cargo.toml` has no dependencies at
all. The sparse matrix, assembly loop, tridiagonal solver, and CG
solver are all written from scratch, in keeping with the brief's
emphasis on being able to implement/adapt the underlying algorithms
rather than just calling a library.

## Testing

Both implementations are tested at three levels:

1. **Unit tests** on individual pieces: the local stiffness matrix
   matches the brief's formula exactly and has zero row/column sums
   (constants are in its null space); the local load vector is exact
   for a constant forcing term (which 2-point Gauss quadrature
   integrates exactly); duplicate triplets are summed, not overwritten,
   during assembly.
2. **Structural tests**: the globally assembled (pre-BC) stiffness
   matrix is symmetric and singular with the constant vector in its
   null space; after boundary elimination it remains symmetric and the
   solution satisfies `u(0) = u(1) = 0` to machine precision.
3. **End-to-end tests**: the direct and CG solves agree with each
   other to within `1e-8`; the L2 error decreases monotonically under
   mesh refinement and its observed convergence rate lands in
   `(1.9, 2.1)`, close to the theoretical rate of 2.

Run `python -m pytest tests/ -v` (from `python/`) and `cargo test`
(from `rust/`) to reproduce.