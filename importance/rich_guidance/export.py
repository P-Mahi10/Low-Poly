"""Structured, lossless export for standalone rich-guidance packages."""

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np

from importance.rich_guidance.types import RichGuidancePackage
from importance.rich_guidance.validate import validate_rich_guidance


def _scalar_statistics(values: np.ndarray) -> Dict[str, Optional[float]]:
    """Return JSON-native summary statistics, or nulls for an empty array."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"min": None, "max": None, "mean": None, "std": None}
    return {
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
    }


def _membership_strings(memberships: tuple[tuple[int, ...], ...]) -> np.ndarray:
    """Safely store variable-length curve memberships in an NPZ string array."""
    return np.asarray([json.dumps(list(ids)) for ids in memberships], dtype=np.str_)


def export_rich_guidance(
    rich_guidance: RichGuidancePackage,
    output_dir: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate and export all rich guidance data for downstream consumers.

    Vertex arrays are saved losslessly as NPY files.  Canonically ordered edge
    arrays and topology arrays are saved together as NPZ archives.  Variable
    length feature-curve memberships are JSON strings, one per vertex, so the
    archive can be loaded without pickle support.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    vertices = np.asarray(vertices)
    faces = np.asarray(faces)
    validate_rich_guidance(rich_guidance, len(vertices))

    vertex_importance_path = output_dir / "vertex_importance.npy"
    vertex_confidence_path = output_dir / "vertex_confidence.npy"
    target_edge_length_path = output_dir / "target_edge_length.npy"
    edge_guidance_path = output_dir / "edge_guidance.npz"
    topology_constraints_path = output_dir / "topology_constraints.npz"
    report_path = output_dir / "guidance_report.json"

    np.save(vertex_importance_path, rich_guidance.vertex_importance)
    np.save(vertex_confidence_path, rich_guidance.vertex_confidence)
    np.save(target_edge_length_path, rich_guidance.target_edge_length)

    edges = rich_guidance.edges
    np.savez_compressed(
        edge_guidance_path,
        edge_vertex_indices=edges.edge_vertex_indices,
        preserve_score=edges.preserve_score,
        collapse_suitability=edges.collapse_suitability,
        structural_score=edges.structural_score,
        feature_edge_flags=edges.feature_edge_flags,
        boundary_edge_flags=edges.boundary_edge_flags,
        non_manifold_edge_flags=edges.non_manifold_edge_flags,
        junction_edge_flags=edges.junction_edge_flags,
    )

    constraints = rich_guidance.constraints
    np.savez_compressed(
        topology_constraints_path,
        boundary_vertices=constraints.boundary_vertices,
        junction_vertices=constraints.junction_vertices,
        feature_curve_memberships=_membership_strings(constraints.feature_curve_memberships),
        primary_feature_curve_id=constraints.primary_feature_curve_id,
        edge_incident_face_count=constraints.edge_incident_face_count,
        feature_curve_edges=constraints.feature_curve_edges,
        hard_protected_edges=constraints.hard_protected_edges,
    )

    run_metadata = dict(metadata) if metadata else {}
    report: Dict[str, Any] = {
        "mesh": {
            "vertex_count": int(len(vertices)),
            "face_count": int(len(faces)),
            "edge_count": int(len(edges.edge_vertex_indices)),
        },
        "feature_curve_count": int(
            len({curve_id for ids in constraints.feature_curve_memberships for curve_id in ids})
        ),
        "constraint_counts": {
            "boundary_vertices": int(np.count_nonzero(constraints.boundary_vertices)),
            "junction_vertices": int(np.count_nonzero(constraints.junction_vertices)),
            "boundary_edges": int(np.count_nonzero(edges.boundary_edge_flags)),
            "non_manifold_edges": int(np.count_nonzero(edges.non_manifold_edge_flags)),
            "feature_curve_edges": int(np.count_nonzero(constraints.feature_curve_edges)),
            "protected_edges": int(np.count_nonzero(constraints.hard_protected_edges)),
        },
        "vertex_guidance_statistics": {
            "importance": _scalar_statistics(rich_guidance.vertex_importance),
            "confidence": _scalar_statistics(rich_guidance.vertex_confidence),
            "target_edge_length": _scalar_statistics(rich_guidance.target_edge_length),
        },
        "edge_guidance_statistics": {
            "preserve_score": _scalar_statistics(edges.preserve_score),
            "collapse_suitability": _scalar_statistics(edges.collapse_suitability),
            "structural_score": _scalar_statistics(edges.structural_score),
        },
        "orientation": {
            "available": bool(rich_guidance.orientation_available),
            "status": "unavailable" if not rich_guidance.orientation_available else "available",
        },
        "execution_mode": run_metadata.get("execution_mode"),
        "multiview_image_data_used": run_metadata.get("multiview_image_data_used"),
        "successfully_processed_views": run_metadata.get("successfully_processed_views"),
        "validation": {"valid": True},
    }
    if run_metadata:
        report["run"] = run_metadata
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "vertex_importance": vertex_importance_path,
        "vertex_confidence": vertex_confidence_path,
        "target_edge_length": target_edge_length_path,
        "edge_guidance": edge_guidance_path,
        "topology_constraints": topology_constraints_path,
        "report": report_path,
        "report_data": report,
    }
