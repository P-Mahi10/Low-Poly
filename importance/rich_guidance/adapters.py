"""Adapters from existing guidance outputs to the standalone rich interface."""

import numpy as np

from importance.cues_3d import Cues3DOutput
from importance.guidance import GuidanceOutput
from importance.rich_guidance.constraints import derive_topology_constraints
from importance.rich_guidance.edges import compute_edge_guidance
from importance.rich_guidance.types import RichGuidancePackage
from importance.rich_guidance.validate import validate_rich_guidance


def build_rich_guidance(
    vertices: np.ndarray,
    faces: np.ndarray,
    guidance: GuidanceOutput,
    cues_3d: Cues3DOutput,
) -> RichGuidancePackage:
    """Adapt existing fused outputs into a richer, mesh-indexed interface.

    This function preserves existing fusion and sizing results exactly.  It
    only derives additional edge and connectivity labels from the supplied mesh
    and already-computed 3D cue output.
    """
    num_vertices = len(vertices)
    if guidance.sizing_field is None:
        raise ValueError("Existing GuidanceOutput must provide sizing_field.")

    edge_indices, constraints = derive_topology_constraints(
        num_vertices=num_vertices,
        faces=faces,
        feature_curves=guidance.feature_curves,
    )
    edges = compute_edge_guidance(
        edge_vertex_indices=edge_indices,
        constraints=constraints,
        dihedral_angles=cues_3d.dihedral_angles,
    )
    package = RichGuidancePackage(
        vertex_importance=np.asarray(guidance.importance, dtype=np.float64).copy(),
        vertex_confidence=np.asarray(guidance.confidence, dtype=np.float64).copy(),
        target_edge_length=np.asarray(guidance.sizing_field, dtype=np.float64).copy(),
        edges=edges,
        constraints=constraints,
        orientation_field=None,
        orientation_available=False,
    )
    validate_rich_guidance(package, num_vertices)
    return package
