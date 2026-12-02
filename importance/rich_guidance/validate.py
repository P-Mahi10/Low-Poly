"""Validation for the standalone rich-guidance interface."""

import numpy as np

from importance.rich_guidance.types import RichGuidancePackage


def validate_rich_guidance(
    guidance: RichGuidancePackage,
    num_vertices: int,
) -> None:
    """Raise ValueError when a package is inconsistent with mesh indexing."""
    def check_vertex_array(name: str, values: np.ndarray) -> None:
        if values is None:
            raise ValueError(f"{name} is required and cannot be None.")
        if values.shape != (num_vertices,):
            raise ValueError(f"{name} must have shape ({num_vertices},), got {values.shape}.")

    check_vertex_array("vertex_importance", guidance.vertex_importance)
    check_vertex_array("vertex_confidence", guidance.vertex_confidence)
    check_vertex_array("target_edge_length", guidance.target_edge_length)
    if not np.all(np.isfinite(guidance.vertex_importance)) or not np.all((guidance.vertex_importance >= 0) & (guidance.vertex_importance <= 1)):
        raise ValueError("vertex_importance must be finite and in [0, 1].")
    if not np.all(np.isfinite(guidance.vertex_confidence)) or not np.all((guidance.vertex_confidence >= 0) & (guidance.vertex_confidence <= 1)):
        raise ValueError("vertex_confidence must be finite and in [0, 1].")
    if not np.all(np.isfinite(guidance.target_edge_length)) or np.any(guidance.target_edge_length <= 0):
        raise ValueError("target_edge_length must be finite and positive.")

    edges = guidance.edges
    if edges is None:
        raise ValueError("edges is required and cannot be None.")
    num_edges = len(edges.edge_vertex_indices)
    if edges.edge_vertex_indices.shape != (num_edges, 2):
        raise ValueError("edge_vertex_indices must have shape (E, 2).")
    if np.any(edges.edge_vertex_indices < 0) or np.any(edges.edge_vertex_indices >= num_vertices):
        raise ValueError("edge_vertex_indices contains an invalid vertex ID.")
    if np.any(edges.edge_vertex_indices[:, 0] >= edges.edge_vertex_indices[:, 1]):
        raise ValueError("edge_vertex_indices must use sorted, non-degenerate pairs.")

    for name in ("preserve_score", "collapse_suitability", "structural_score"):
        values = getattr(edges, name)
        if values.shape != (num_edges,) or not np.all(np.isfinite(values)) or not np.all((values >= 0) & (values <= 1)):
            raise ValueError(f"{name} must be finite, shape (E,), and in [0, 1].")
    for name in ("feature_edge_flags", "boundary_edge_flags", "non_manifold_edge_flags", "junction_edge_flags"):
        if getattr(edges, name).shape != (num_edges,):
            raise ValueError(f"{name} must have shape (E,).")

    constraints = guidance.constraints
    for name in ("boundary_vertices", "junction_vertices", "primary_feature_curve_id"):
        check_vertex_array(f"constraints.{name}", getattr(constraints, name))
    if len(constraints.feature_curve_memberships) != num_vertices:
        raise ValueError("feature_curve_memberships must contain one entry per vertex.")
    for name in ("edge_incident_face_count", "feature_curve_edges", "hard_protected_edges"):
        if getattr(constraints, name).shape != (num_edges,):
            raise ValueError(f"constraints.{name} must have shape (E,).")
    if guidance.orientation_available or guidance.orientation_field is not None:
        raise ValueError("Orientation guidance is intentionally unavailable in this package.")
