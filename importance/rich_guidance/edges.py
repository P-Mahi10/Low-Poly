"""Per-edge soft guidance derived from existing geometric and structural cues."""

from typing import Dict, Tuple

import numpy as np

from importance.rich_guidance.types import EdgeGuidance, TopologyConstraints


def _normalized_dihedral(
    edge_vertex_indices: np.ndarray,
    dihedral_angles: Dict[Tuple[int, int], float],
) -> np.ndarray:
    """Map radians to a bounded [0, 1] edge-sharpness signal."""
    values = np.zeros(len(edge_vertex_indices), dtype=np.float64)
    for edge_index, (u, v) in enumerate(edge_vertex_indices):
        angle = dihedral_angles.get((int(u), int(v)), 0.0)
        values[edge_index] = np.clip(float(angle) / np.pi, 0.0, 1.0)
    return values


def compute_edge_guidance(
    edge_vertex_indices: np.ndarray,
    constraints: TopologyConstraints,
    dihedral_angles: Dict[Tuple[int, int], float],
) -> EdgeGuidance:
    """Compute advisory edge scores without performing a mesh operation.

    Preserve importance considers edge geometry (dihedral angle), feature-curve
    membership, boundaries, non-manifold incidence, and feature-graph junctions.
    It intentionally does not use endpoint vertex importance as its sole or
    dominant signal, allowing low-curvature structural edges to remain visible.
    """
    dihedral = _normalized_dihedral(edge_vertex_indices, dihedral_angles)
    feature = constraints.feature_curve_edges
    boundary = constraints.edge_incident_face_count == 1
    non_manifold = constraints.edge_incident_face_count > 2

    junction = np.asarray(
        [
            constraints.junction_vertices[u] or constraints.junction_vertices[v]
            for u, v in edge_vertex_indices
        ],
        dtype=bool,
    )
    structural_score = np.maximum.reduce(
        [
            0.65 * junction.astype(np.float64),
            0.85 * boundary.astype(np.float64),
            1.00 * non_manifold.astype(np.float64),
        ]
    )
    preserve_score = np.maximum.reduce(
        [
            dihedral,
            0.90 * feature.astype(np.float64),
            structural_score,
        ]
    )
    collapse_suitability = 1.0 - preserve_score

    return EdgeGuidance(
        edge_vertex_indices=edge_vertex_indices,
        preserve_score=np.clip(preserve_score, 0.0, 1.0),
        collapse_suitability=np.clip(collapse_suitability, 0.0, 1.0),
        structural_score=np.clip(structural_score, 0.0, 1.0),
        feature_edge_flags=feature.copy(),
        boundary_edge_flags=boundary,
        non_manifold_edge_flags=non_manifold,
        junction_edge_flags=junction,
    )
