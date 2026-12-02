import numpy as np

from importance.cues_3d import compute_3d_cues
from importance.fusion import fuse_and_package_guidance
from importance.io_utils import create_synthetic_cube
from importance.rich_guidance import build_rich_guidance
from importance.rich_guidance.constraints import derive_topology_constraints


def test_rich_guidance_reuses_existing_vertex_and_sizing_outputs():
    vertices, faces = create_synthetic_cube()
    cues = compute_3d_cues(vertices, faces)
    zeros = np.zeros(len(vertices), dtype=np.float64)
    guidance = fuse_and_package_guidance(vertices, faces, cues, zeros, zeros)

    package = build_rich_guidance(vertices, faces, guidance, cues)

    assert np.array_equal(package.vertex_importance, guidance.importance)
    assert np.array_equal(package.vertex_confidence, guidance.confidence)
    assert np.array_equal(package.target_edge_length, guidance.sizing_field)
    assert package.orientation_field is None
    assert package.orientation_available is False
    assert package.edges.edge_vertex_indices.shape[1] == 2
    assert np.all(package.edges.edge_vertex_indices[:, 0] < package.edges.edge_vertex_indices[:, 1])
    assert np.all((package.edges.preserve_score >= 0) & (package.edges.preserve_score <= 1))
    assert np.all((package.edges.collapse_suitability >= 0) & (package.edges.collapse_suitability <= 1))
    assert np.allclose(package.edges.preserve_score + package.edges.collapse_suitability, 1.0)


def test_boundary_edges_are_exposed_as_constraints():
    vertices = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
    )
    faces = np.array([[0, 1, 2]], dtype=np.int64)

    edges, constraints = derive_topology_constraints(len(vertices), faces, [])

    assert edges.shape == (3, 2)
    assert np.all(constraints.edge_incident_face_count == 1)
    assert np.all(constraints.boundary_vertices)
    assert np.all(constraints.hard_protected_edges)


def test_feature_branch_marks_junction_and_adjacent_edges():
    vertices = np.array(
        [
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0],
        ], dtype=np.float64,
    )
    faces = np.array(
        [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]], dtype=np.int64
    )
    curves = [[1, 0, 2], [3, 0, 4]]

    edges, constraints = derive_topology_constraints(len(vertices), faces, curves)

    assert constraints.junction_vertices[0]
    assert constraints.feature_curve_memberships[0] == (0, 1)
    center_edge_rows = np.any(edges == 0, axis=1)
    assert np.all(constraints.hard_protected_edges[center_edge_rows])
