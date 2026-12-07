"""Connectivity-derived feature and topology constraints.

The functions here classify existing mesh relationships.  They do not modify
the mesh or make simplification, remeshing, or retopology decisions.
"""

from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

from importance.mesh_prep import build_edge_to_faces
from importance.rich_guidance.types import TopologyConstraints


Edge = Tuple[int, int]


def _canonical_edge(u: int, v: int) -> Edge:
    return (min(int(u), int(v)), max(int(u), int(v)))


def build_canonical_edges(faces: np.ndarray) -> Tuple[np.ndarray, Dict[Edge, int], np.ndarray]:
    """Return sorted mesh edges, an edge-to-row map, and incident-face counts."""
    edge_to_faces = build_edge_to_faces(faces)
    ordered_edges = sorted(edge_to_faces)
    edges = np.asarray(ordered_edges, dtype=np.int64).reshape((-1, 2))
    edge_to_index = {edge: idx for idx, edge in enumerate(ordered_edges)}
    incidence = np.asarray(
        [len(edge_to_faces[edge]) for edge in ordered_edges], dtype=np.int32
    )
    return edges, edge_to_index, incidence


def derive_topology_constraints(
    num_vertices: int,
    faces: np.ndarray,
    feature_curves: Sequence[Sequence[int]],
) -> Tuple[np.ndarray, TopologyConstraints]:
    """Build constraint labels aligned to the mesh's canonical edge ordering."""
    edges, edge_to_index, incidence = build_canonical_edges(faces)
    num_edges = len(edges)

    memberships: List[Set[int]] = [set() for _ in range(num_vertices)]
    feature_neighbors: List[Set[int]] = [set() for _ in range(num_vertices)]
    feature_edge_flags = np.zeros(num_edges, dtype=bool)

    for curve_id, curve in enumerate(feature_curves):
        for vertex_id in curve:
            v = int(vertex_id)
            if v < 0 or v >= num_vertices:
                raise ValueError(f"Feature curve {curve_id} contains invalid vertex ID {v}.")
            memberships[v].add(curve_id)
        for u, v in zip(curve, curve[1:]):
            u_i, v_i = int(u), int(v)
            edge = _canonical_edge(u_i, v_i)
            edge_index = edge_to_index.get(edge)
            if edge_index is not None:
                feature_edge_flags[edge_index] = True
                feature_neighbors[u_i].add(v_i)
                feature_neighbors[v_i].add(u_i)

    boundary_edge_flags = incidence == 1
    non_manifold_edge_flags = incidence > 2
    boundary_vertices = np.zeros(num_vertices, dtype=bool)
    for u, v in edges[boundary_edge_flags]:
        boundary_vertices[u] = True
        boundary_vertices[v] = True

    # A junction is a branch in the feature graph or an intersection of curves.
    junction_vertices = np.asarray(
        [len(memberships[v]) > 1 or len(feature_neighbors[v]) >= 3 for v in range(num_vertices)],
        dtype=bool,
    )
    primary_curve_id = np.asarray(
        [min(ids) if ids else -1 for ids in memberships], dtype=np.int64
    )
    membership_tuple = tuple(tuple(sorted(ids)) for ids in memberships)

    junction_edge_flags = np.zeros(num_edges, dtype=bool)
    for edge_index, (u, v) in enumerate(edges):
        junction_edge_flags[edge_index] = junction_vertices[u] or junction_vertices[v]

    # Conservative hard constraints are labels for consumers, not enforced actions.
    hard_protected = (
        feature_edge_flags
        | boundary_edge_flags
        | non_manifold_edge_flags
        | junction_edge_flags
    )
    constraints = TopologyConstraints(
        boundary_vertices=boundary_vertices,
        junction_vertices=junction_vertices,
        feature_curve_memberships=membership_tuple,
        primary_feature_curve_id=primary_curve_id,
        edge_incident_face_count=incidence,
        feature_curve_edges=feature_edge_flags,
        hard_protected_edges=hard_protected,
    )
    return edges, constraints
