import numpy as np
import pytest

from alphasurf.protein.create_operators import wire_laplacian_block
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
