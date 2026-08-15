//! 1D P1 finite-element solver for -u'' = f on (0,1), u(0)=u(1)=0.
//!
//! Split into small modules that mirror the Python implementation in
//! `python/fem1d/` one-to-one, so the two can be read side by side:
//!
//!   mesh      -- uniform mesh generation
//!   problem   -- f, exact solution, exact derivative
//!   element   -- local stiffness matrix + local load vector
//!   sparse    -- hand-rolled triplet -> sparse matrix, matvec
//!   assembly  -- global scatter-add assembly loop
//!   boundary  -- Dirichlet BC via symmetric elimination
//!   solver    -- direct (Thomas) and iterative (CG) solves
//!   errors    -- L2 / H1 error norms against the exact solution

pub mod assembly;
pub mod boundary;
pub mod element;
pub mod errors;
pub mod mesh;
pub mod problem;
pub mod solver;
pub mod sparse;
