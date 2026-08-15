"""
Mesh generation for the 1D finite element solver.

We only need a uniform partition of (0, 1) into `n` elements for this
exercise, but the mesh is returned as an explicit array of node
coordinates (rather than just `n` and `h`) so that the rest of the code
does not need to assume uniformity. This makes it trivial to swap in a
non-uniform mesh later without touching the assembly routine.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class Mesh:
    """A 1D mesh: a strictly increasing array of node coordinates.

    Element `e` (for e = 0, ..., n_elements - 1) connects node `e` to
    node `e + 1`. This "nodes[e], nodes[e+1]" convention is what the
    assembly loop relies on.
    """

    nodes: np.ndarray  # shape (n_nodes,)

    @property
    def n_nodes(self) -> int:
        return self.nodes.shape[0]

    @property
    def n_elements(self) -> int:
        return self.n_nodes - 1

    def element_length(self, e: int) -> float:
        return self.nodes[e + 1] - self.nodes[e]


def uniform_mesh(a: float, b: float, n_elements: int) -> Mesh:
    """Build a uniform mesh of `n_elements` elements on [a, b].

    Gives n_elements + 1 nodes, as required by the brief.
    """
    if n_elements < 1:
        raise ValueError("n_elements must be >= 1")
    nodes = np.linspace(a, b, n_elements + 1)
    return Mesh(nodes=nodes)
