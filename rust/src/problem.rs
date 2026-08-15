//! The boundary value problem being solved:
//!
//! ```text
//! -u''(x) = f(x)      on (0, 1)
//! u(0) = u(1) = 0
//! ```
//!
//! with f(x) = pi^2 sin(pi x), whose exact solution is u(x) = sin(pi x).
//! Mirrors `python/fem1d/problem.py`.

pub const DOMAIN: (f64, f64) = (0.0, 1.0);

pub fn f(x: f64) -> f64 {
    std::f64::consts::PI.powi(2) * (std::f64::consts::PI * x).sin()
}

pub fn u_exact(x: f64) -> f64 {
    (std::f64::consts::PI * x).sin()
}

pub fn du_exact(x: f64) -> f64 {
    std::f64::consts::PI * (std::f64::consts::PI * x).cos()
}
