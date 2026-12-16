import numpy as np
import pytest

from alphasurf.protein.create_operators import wire_laplacian_block, wire_triangles
from alphasurf.protein.create_surface import (
    filter_components_with_wire,
    untuft_with_wire,
    wire_joins_components,
    wire_neck_widths,
)


def segment():
    verts = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [9.0, 0.0, 0.0]])
    return verts, np.array([[0, 1], [1, 2]])


def test_unit_width_is_the_p1_segment():
    verts, wires = segment()
    L, mass = wire_laplacian_block(verts, wires)
    np.testing.assert_allclose(
        L.toarray(), [[0.25, -0.25, 0.0], [-0.25, 0.45, -0.2], [0.0, -0.2, 0.2]]
    )
    np.testing.assert_allclose(mass, [2.0, 4.5, 2.5])


@pytest.mark.parametrize("scale_mass", [True, False])
def test_widths_scale_stiffness_and_optionally_mass(scale_mass):
    verts, wires = segment()
    L, mass = wire_laplacian_block(verts, wires, np.array([2.0, 3.0]), scale_mass=scale_mass)
    np.testing.assert_allclose(
        L.toarray(), [[0.5, -0.5, 0.0], [-0.5, 1.1, -0.6], [0.0, -0.6, 0.6]]
    )
    expected = [4.0, 11.5, 7.5] if scale_mass else [2.0, 4.5, 2.5]
    np.testing.assert_allclose(mass, expected)


def test_zero_length_wire_is_dropped_with_its_width():
    verts = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    L, mass = wire_laplacian_block(verts, np.array([[0, 1], [1, 2]]), np.array([5.0, 3.0]))
    np.testing.assert_allclose(L.toarray()[1, 2], -1.5)
    np.testing.assert_allclose(mass, [0.0, 3.0, 3.0])


def test_neck_circle_lies_on_both_inflated_spheres():
    atom_pos = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    atom_radius = np.array([1.0, 1.5])
    # Vertices numbered apart from atoms, as tufting does.
    verts = atom_pos[[1, 0]]
    width = wire_neck_widths(verts, np.array([[1, 0]]), atom_pos, atom_radius, probe_radius=1.4)
    rho = width[0] / (2 * np.pi)
    along = np.sqrt(2.4**2 - rho**2)
    assert np.hypot(4.0 - along, rho) == pytest.approx(2.9)


def test_component_filter_keeps_widths_with_their_wires():
    verts = np.arange(27, dtype=float).reshape(9, 3)
    faces = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    wires = np.array([[2, 3], [6, 7]])
    _, faces_out, wires_out, widths_out, n_kept = filter_components_with_wire(
        verts, faces, wires, np.array([7.0, 9.0]), min_fraction=0.9
    )
    assert n_kept == 1
    np.testing.assert_array_equal(faces_out, [[0, 1, 2], [3, 4, 5]])
    np.testing.assert_array_equal(wires_out, [[2, 3]])
    np.testing.assert_allclose(widths_out, [7.0])


def test_neck_mask_keeps_only_wires_linking_two_components():
    # A quad (0-3), a separate triangle (4-6) and a vertex 7 with no triangle.
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6]])
    wires = np.array([[1, 3], [2, 4], [6, 7]])
    np.testing.assert_array_equal(
        wire_joins_components(8, faces, wires), [False, True, False]
    )


def test_untufting_merges_copies_and_their_repeated_faces_and_wires():
    # Vertex 3 is a tufted copy of vertex 0, so faces 0 and 1 and both wires
    # collapse onto the same simplices once it is merged.
    verts = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [5, 5, 5], [6, 6, 6]])
    faces = np.array([[0, 1, 2], [3, 2, 1], [3, 2, 4]])
    wires = np.array([[0, 5], [3, 5]])
    verts_out, faces_out, wires_out, widths_out = untuft_with_wire(
        verts, faces, wires, np.array([7.0, 9.0])
    )
    np.testing.assert_array_equal(verts_out, verts[[0, 1, 2, 4, 5]])
    np.testing.assert_array_equal(faces_out, [[0, 1, 2], [0, 2, 3]])
    np.testing.assert_array_equal(wires_out, [[0, 4]])
    np.testing.assert_allclose(widths_out, [7.0])


def test_followed_chains_keep_necks_through_lone_vertices_only():
    # Components A = {0, 1, 2} and B = {3, 4, 5}; vertices 6-10 have no triangle.
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    wires = np.array(
        [
            [2, 6], [6, 7], [7, 3],  # A - 6 - 7 - B: a neck through two lone vertices
            [7, 8],  # a branch off that neck ending at 8
            [5, 9],  # a dead end
            [0, 10], [10, 1],  # a chain returning to A
            [1, 4],  # a direct link
        ]
    )
    expected = [True, True, True, False, False, False, False, True]
    np.testing.assert_array_equal(
        wire_joins_components(11, faces, wires), expected
    )
    np.testing.assert_array_equal(
        wire_joins_components(11, faces, wires, follow_chains=False), [False] * 7 + [True]
    )


def test_wire_triangles_places_apex_at_rho_height():
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [4.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    wires = np.array([[1, 3]], dtype=np.int64)
    rho = 1.25
    widths = np.array([2.0 * np.pi * rho])

    tri_verts, tri_faces = wire_triangles(verts, faces, wires, wire_widths=widths)
    assert tri_verts.shape == (5, 3)
    assert tri_faces.shape == (2, 3)
    np.testing.assert_array_equal(tri_faces[1], [1, 3, 4])

    midpoint = 0.5 * (verts[1] + verts[3])
    offset = tri_verts[4] - midpoint
    assert np.dot(offset, verts[3] - verts[1]) == pytest.approx(0.0, abs=1e-6)
    assert np.linalg.norm(offset) == pytest.approx(rho, rel=1e-6)


def test_wire_triangles_supports_2w_float_and_drops_zero_length():
    verts = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=np.float64)
    faces = np.empty((0, 3), dtype=np.int32)
    wires = np.array([[0, 1], [1, 2]], dtype=np.int64)
    widths = np.array([5.0, 2.0])

    v_2w, f_2w = wire_triangles(verts, faces, wires, wire_widths=widths, height="2w")
    assert v_2w.shape == (4, 3)
    assert f_2w.shape == (1, 3)
    assert np.linalg.norm(v_2w[3] - 0.5 * (verts[1] + verts[2])) == pytest.approx(4.0)

    v_flt, f_flt = wire_triangles(verts, faces, wires, height=0.5)
    assert v_flt.shape == (4, 3)
    assert np.linalg.norm(v_flt[3] - 0.5 * (verts[1] + verts[2])) == pytest.approx(0.5)

    v_empty, f_empty = wire_triangles(verts, faces, np.empty((0, 2), dtype=np.int64), widths[:0])
    assert v_empty.shape == verts.shape
    assert f_empty.shape == faces.shape


def test_surface_from_verts_faces_default_wire_triangles_rho():
    from alphasurf.protein.surfaces import SurfaceObject

    tet1 = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.732, 0.0], [1.0, 0.577, 1.633]],
        dtype=np.float32,
    )
    tet2 = tet1 + np.array([6.0, 0.0, 0.0], dtype=np.float32)
    verts = np.vstack([tet1, tet2])
    faces = np.array(
        [
            [0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3],
            [4, 6, 5], [4, 5, 7], [5, 6, 7], [6, 4, 7],
        ],
        dtype=np.int32,
    )
    wires = np.array([[1, 4]], dtype=np.int64)
    widths = np.array([2.0 * np.pi * 1.1])

    surf = SurfaceObject.from_verts_faces(
        verts=verts,
        faces=faces,
        surface_method="alpha_complex_wire",
        tufting=True,
        wire_edges=wires,
        wire_widths=widths,
    )
    assert surf.verts.shape == (9, 3)
    assert surf.faces.shape == (9, 3)
    assert surf.L.shape == (9, 9)
    assert surf.mass.shape == (9, 9)
    assert surf.evecs.shape[0] == 9
    assert getattr(surf, "wire_mask", None) is None
    assert not np.isnan(surf.vnormals).any()
    assert not np.isnan(surf.evecs).any()

    mass_diag = surf.mass.diagonal()
    gram = surf.evecs.T @ (mass_diag[:, None] * surf.evecs)
    np.testing.assert_allclose(gram, np.eye(surf.evecs.shape[1]), atol=1e-4)

    surf.add_geom_feats()
    geom_feats = surf.features.named_features["geom_feats"]
    assert geom_feats.shape == (9, 22)
    assert not np.isnan(geom_feats).any()

