//! Mesh generation: a uniform partition of \[a, b\] into `n_elements`
//! elements, giving `n_elements + 1` nodes. Mirrors `python/fem1d/mesh.py`.

pub struct Mesh {
    pub nodes: Vec<f64>,
}

impl Mesh {
    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    pub fn n_elements(&self) -> usize {
        self.nodes.len() - 1
    }
}

/// Build a uniform mesh of `n_elements` elements on `[a, b]`.
pub fn uniform_mesh(a: f64, b: f64, n_elements: usize) -> Mesh {
    assert!(n_elements >= 1, "n_elements must be >= 1");
    let n_nodes = n_elements + 1;
    let h = (b - a) / (n_elements as f64);
    let nodes: Vec<f64> = (0..n_nodes).map(|i| a + (i as f64) * h).collect();
    Mesh { nodes }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mesh_has_n_plus_1_nodes() {
        let mesh = uniform_mesh(0.0, 1.0, 7);
        assert_eq!(mesh.n_nodes(), 8);
        assert_eq!(mesh.n_elements(), 7);
        assert!((mesh.nodes[0] - 0.0).abs() < 1e-12);
        assert!((mesh.nodes[7] - 1.0).abs() < 1e-12);
    }
}
