import json

import numpy as np
import pytest

from importance.rich_guidance.export import export_rich_guidance
from importance.rich_guidance.types import EdgeGuidance, RichGuidancePackage, TopologyConstraints


def _guidance_package(sizing_field=None):
    edges = EdgeGuidance(
        edge_vertex_indices=np.array([[0, 1], [1, 2], [0, 2]], dtype=np.int64),
        preserve_score=np.array([0.2, 0.8, 1.0]),
        collapse_suitability=np.array([0.8, 0.2, 0.0]),
        structural_score=np.array([0.0, 0.4, 1.0]),
        feature_edge_flags=np.array([False, True, True]),
        boundary_edge_flags=np.array([True, False, True]),
        non_manifold_edge_flags=np.array([False, False, False]),
        junction_edge_flags=np.array([False, True, True]),
    )
    constraints = TopologyConstraints(
        boundary_vertices=np.array([True, True, True]),
        junction_vertices=np.array([False, True, False]),
        feature_curve_memberships=((), (0, 1), (1,)),
        primary_feature_curve_id=np.array([-1, 0, 1], dtype=np.int64),
        edge_incident_face_count=np.array([1, 2, 1], dtype=np.int32),
        feature_curve_edges=np.array([False, True, True]),
        hard_protected_edges=np.array([True, True, True]),
    )
    return RichGuidancePackage(
        vertex_importance=np.array([0.1, 0.5, 0.9]),
        vertex_confidence=np.array([0.4, 0.6, 0.8]),
        target_edge_length=(np.array([0.2, 0.1, 0.05]) if sizing_field is None else sizing_field),
        edges=edges,
        constraints=constraints,
    )


def _mesh():
    return (
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        np.array([[0, 1, 2]], dtype=np.int64),
    )


def test_export_preserves_arrays_and_writes_report(tmp_path):
    package = _guidance_package()
    vertices, faces = _mesh()
    result = export_rich_guidance(
        package,
        tmp_path,
        vertices,
        faces,
        metadata={"execution_mode": "3d_only", "multiview_image_data_used": False, "successfully_processed_views": 0},
    )

    assert np.array_equal(np.load(result["vertex_importance"]), package.vertex_importance)
    assert np.array_equal(np.load(result["vertex_confidence"]), package.vertex_confidence)
    assert np.array_equal(np.load(result["target_edge_length"]), package.target_edge_length)
    with np.load(result["edge_guidance"]) as edges:
        assert np.array_equal(edges["edge_vertex_indices"], package.edges.edge_vertex_indices)
        assert np.array_equal(edges["preserve_score"], package.edges.preserve_score)
        assert len(edges["collapse_suitability"]) == len(edges["edge_vertex_indices"])
    with np.load(result["topology_constraints"]) as constraints:
        assert np.array_equal(constraints["hard_protected_edges"], package.constraints.hard_protected_edges)
        assert [json.loads(value) for value in constraints["feature_curve_memberships"]] == [[], [0, 1], [1]]
    report = json.loads(result["report"].read_text(encoding="utf-8"))
    assert report["orientation"]["available"] is False
    assert report["run"]["execution_mode"] == "3d_only"
    assert report["validation"]["valid"] is True


def test_export_reports_multiview_metadata(tmp_path):
    vertices, faces = _mesh()
    result = export_rich_guidance(
        _guidance_package(),
        tmp_path,
        vertices,
        faces,
        metadata={"execution_mode": "multiview", "multiview_image_data_used": True, "successfully_processed_views": 2},
    )
    assert result["report_data"]["run"]["execution_mode"] == "multiview"
    assert result["report_data"]["run"]["successfully_processed_views"] == 2


@pytest.mark.parametrize("sizing", [None, np.array([0.2, 0.1]), np.array([0.2, 0.0, 0.1])])
def test_export_rejects_missing_or_invalid_sizing_field(tmp_path, sizing):
    vertices, faces = _mesh()
    if sizing is None:
        package = _guidance_package(sizing_field=np.array([0.2, 0.1, 0.05]))
        object.__setattr__(package, "target_edge_length", None)
    else:
        package = _guidance_package(sizing_field=sizing)
    with pytest.raises(ValueError):
        export_rich_guidance(package, tmp_path, vertices, faces)
