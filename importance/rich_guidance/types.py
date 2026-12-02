"""Data contracts for multiview-informed mesh guidance.

All vertex-indexed arrays use the input mesh's vertex IDs.  All edge-indexed
arrays use ``edge_vertex_indices``: sorted, unique pairs ``(min(u, v), max(u, v))``.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class TopologyConstraints:
    """Topology and feature constraints derived from mesh connectivity.

    ``hard_protected_edges`` is a conservative advisory flag for downstream
    consumers.  It is not a topology-preservation guarantee and does not
    execute or reject any mesh operation.
    """

    boundary_vertices: np.ndarray  # (V,) bool
    junction_vertices: np.ndarray  # (V,) bool
    feature_curve_memberships: Tuple[Tuple[int, ...], ...]  # V entries
    primary_feature_curve_id: np.ndarray  # (V,) int64, -1 when absent
    edge_incident_face_count: np.ndarray  # (E,) int32
    feature_curve_edges: np.ndarray  # (E,) bool
    hard_protected_edges: np.ndarray  # (E,) bool


@dataclass(frozen=True)
class EdgeGuidance:
    """Per-edge soft guidance scores and edge classifications.

    ``collapse_suitability`` is guidance only: larger values mean that the
    current cues consider an edge less important to preserve.  It must be
    interpreted by a downstream operation; this package never collapses edges.
    """

    edge_vertex_indices: np.ndarray  # (E, 2) int64, sorted canonical pairs
    preserve_score: np.ndarray  # (E,) float64 in [0, 1]
    collapse_suitability: np.ndarray  # (E,) float64 in [0, 1]
    structural_score: np.ndarray  # (E,) float64 in [0, 1]
    feature_edge_flags: np.ndarray  # (E,) bool
    boundary_edge_flags: np.ndarray  # (E,) bool
    non_manifold_edge_flags: np.ndarray  # (E,) bool
    junction_edge_flags: np.ndarray  # (E,) bool


@dataclass(frozen=True)
class RichGuidancePackage:
    """Complete guidance interface for independent downstream consumers.

    The orientation field is intentionally unavailable until an existing
    implementation is identified or a separately approved provider is added.
    """

    vertex_importance: np.ndarray  # (V,) float64 in [0, 1]
    vertex_confidence: np.ndarray  # (V,) float64 in [0, 1]
    target_edge_length: np.ndarray  # (V,) float64, positive
    edges: EdgeGuidance
    constraints: TopologyConstraints
    orientation_field: Optional[np.ndarray] = None
    orientation_available: bool = False
