import importlib.util
from pathlib import Path

import numpy as np
import pytest

from alphasurf.protein.patch_operators import (
    build_patch_operators,
    extract_patch_graph,
)


BINDING_DIRECTORY = (
    Path(__file__).resolve().parents[1] / "cgal_alpha_bindings" / "build_py310"
)
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("cgal_patch_graph") is None
    and not any(BINDING_DIRECTORY.glob("cgal_patch_graph*.so")),
    reason="cgal_patch_graph has not been built",
)


def test_single_sphere_area_and_empty_adjacency():
    graph = extract_patch_graph(
        np.array([[0.0, 0.0, 0.0]], dtype=np.float32),
        np.array([1.0], dtype=np.float32),
        alpha=0.0,
        probe_radius=0.0,
        binding_dir=BINDING_DIRECTORY,
    )

    assert graph.num_patches == 1
    assert graph.num_edges == 0
    assert graph.integrated_conormal.shape == (2, 0, 3)
    np.testing.assert_allclose(graph.patch_area, [4.0 * np.pi], rtol=1e-12)
    np.testing.assert_array_equal(graph.patch_atom_index, [0])


def test_two_overlapping_spheres_have_exact_shared_circle():
    graph = extract_patch_graph(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32),
        np.ones(2, dtype=np.float32),
        alpha=0.0,
        probe_radius=0.0,
        binding_dir=BINDING_DIRECTORY,
    )

    expected_patch_area = 3.0 * np.pi
    expected_arc_length = 2.0 * np.pi * np.sqrt(3.0 / 4.0)
    assert graph.num_patches == 2
    assert graph.num_edges == 1
    np.testing.assert_allclose(graph.patch_area, expected_patch_area, rtol=1e-12)
    np.testing.assert_allclose(graph.shared_arc_length, expected_arc_length, rtol=1e-12)
    np.testing.assert_array_equal(graph.arc_count, [1])

    expected_conormal = 1.5 * np.pi
    for atom, direction in ((0, 1.0), (1, -1.0)):
        patch = np.flatnonzero(graph.patch_atom_index == atom)[0]
        endpoint = np.flatnonzero(graph.edge_index[:, 0] == patch)[0]
        np.testing.assert_allclose(
            graph.integrated_conormal[endpoint, 0],
            [direction * expected_conormal, 0.0, 0.0],
            atol=1e-12,
        )

    operators = build_patch_operators(graph, k_eig=2)
    np.testing.assert_allclose(operators.stiffness @ np.ones(2), 0.0, atol=1e-12)


def test_one_atom_can_own_multiple_disconnected_patches():
    angles = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
    ring = np.column_stack((2.0 * np.cos(angles), 2.0 * np.sin(angles), np.zeros(6)))
    positions = np.vstack(([0.0, 0.0, 0.0], ring)).astype(np.float32)
    radii = np.array([3.0] + [2.0] * 6, dtype=np.float32)

    graph = extract_patch_graph(
        positions,
        radii,
        alpha=0.0,
        probe_radius=0.0,
        binding_dir=BINDING_DIRECTORY,
    )

    assert np.count_nonzero(graph.patch_atom_index == 0) == 2
    operators = build_patch_operators(graph, k_eig=graph.num_patches)
    assert np.min(operators.patch_distance) > 0.0
    assert np.min(operators.eigenvalues) >= 0.0


def canonical_patches(graph):
    """Patch order by parent atom, then decreasing area."""
    order = np.lexsort((-graph.patch_area, graph.patch_atom_index))
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    edges = np.sort(rank[graph.edge_index], axis=0)
    edge_order = np.lexsort((edges[1], edges[0]))
    return order, edges[:, edge_order], graph.shared_arc_length[edge_order]


def test_direct_extraction_matches_exact_path():
    rng = np.random.default_rng(0)
    positions = rng.uniform(0.0, 12.0, size=(150, 3)).astype(np.float32)
    radii = rng.uniform(1.5, 1.9, size=150).astype(np.float32)
    direct, exact = (
        extract_patch_graph(
            positions, radii, alpha=0.0, binding_dir=BINDING_DIRECTORY, exact=mode
        )
        for mode in (False, True)
    )

    assert direct.num_patches == exact.num_patches
    direct_order, direct_edges, direct_lengths = canonical_patches(direct)
    exact_order, exact_edges, exact_lengths = canonical_patches(exact)
    np.testing.assert_array_equal(
        direct.patch_atom_index[direct_order], exact.patch_atom_index[exact_order]
    )
    np.testing.assert_allclose(
        direct.patch_area[direct_order], exact.patch_area[exact_order], atol=1e-8
    )
    np.testing.assert_allclose(
        direct.patch_normal[direct_order], exact.patch_normal[exact_order], atol=1e-6
    )
    np.testing.assert_array_equal(direct_edges, exact_edges)
    np.testing.assert_allclose(direct_lengths, exact_lengths, atol=1e-8)


def test_direct_extraction_of_full_circle_and_isolated_spheres():
    positions = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0],
         [0.0, 0.0, 10.0]],
        dtype=np.float32,
    )
    graph = extract_patch_graph(
        positions,
        np.ones(5, dtype=np.float32),
        alpha=0.0,
        probe_radius=0.0,
        binding_dir=BINDING_DIRECTORY,
    )

    order = np.argsort(graph.patch_atom_index)
    np.testing.assert_allclose(
        graph.patch_area[order], [3.0 * np.pi] * 2 + [4.0 * np.pi] * 3, rtol=1e-12
    )
    np.testing.assert_array_equal(graph.edge_index, np.sort(order[:2])[:, None])
    np.testing.assert_allclose(
        graph.shared_arc_length, [2.0 * np.pi * np.sqrt(3.0 / 4.0)], rtol=1e-12
    )


# Atoms of 1NJF chain A within 6 A of the one whose SAS patch is a sliver of
# about 3.19e-12 A^2 (row 13): x, y, z, radius.
SLIVER_NEIGHBORHOOD = np.array(
    [
        [-19.154, 29.205, 54.946, 1.87], [-20.039, 28.232, 55.719, 1.76],
        [-20.167, 28.339, 56.933, 1.4], [-17.766, 28.573, 54.810, 1.87],
        [-17.021, 28.491, 56.105, 1.76], [-17.135, 27.635, 57.148, 1.76],
        [-20.629, 27.277, 55.004, 1.65], [-21.464, 26.256, 55.621, 1.87],
        [-20.762, 24.913, 55.380, 1.76], [-20.176, 24.687, 54.315, 1.4],
        [-22.879, 26.284, 55.019, 1.87], [-23.538, 27.668, 55.130, 1.87],
        [-24.989, 27.694, 54.670, 1.76], [-20.797, 24.011, 56.380, 1.65],
        [-20.162, 22.688, 56.309, 1.87], [-20.331, 21.950, 54.994, 1.76],
        [-19.349, 21.544, 54.364, 1.4], [-20.797, 21.932, 57.475, 1.87],
        [-20.991, 23.007, 58.488, 1.87], [-21.546, 24.159, 57.644, 1.87],
        [-21.582, 21.782, 54.586, 1.65], [-21.899, 21.062, 53.371, 1.87],
        [-21.229, 21.683, 52.163, 1.76], [-20.664, 20.983, 51.321, 1.4],
        [-23.413, 21.040, 53.153, 1.87], [-21.315, 23.001, 52.068, 1.65],
        [-20.711, 23.700, 50.951, 1.87], [-19.240, 23.281, 50.795, 1.76],
        [-20.834, 25.203, 51.156, 1.87], [-18.481, 23.289, 51.886, 1.65],
        [-17.065, 22.911, 51.836, 1.87], [-16.392, 23.182, 53.189, 1.87],
        [-16.514, 24.647, 53.633, 1.87], [-15.683, 24.898, 54.877, 1.87],
        [-24.323, 23.990, 52.668, 1.4],
    ],
    dtype=np.float32,
)


@pytest.mark.parametrize("exact", [False, True])
def test_sliver_patch_keeps_its_area(exact):
    graph = extract_patch_graph(
        SLIVER_NEIGHBORHOOD[:, :3],
        SLIVER_NEIGHBORHOOD[:, 3],
        alpha=0.0,
        binding_dir=BINDING_DIRECTORY,
        exact=exact,
    )

    np.testing.assert_allclose(
        graph.patch_area[graph.patch_atom_index == 13], [3.19e-12], rtol=1e-2
    )


def test_split_borders_conserves_area_moment_and_border_length():
    rng = np.random.default_rng(0)
    positions = rng.uniform(0.0, 14.0, size=(60, 3)).astype(np.float32)
    radii = rng.uniform(1.5, 1.9, size=60).astype(np.float32)
    extract_patch_graph(positions, radii, alpha=0.0, binding_dir=BINDING_DIRECTORY)
    binding = importlib.import_module("cgal_patch_graph")
    plain = binding.compute_patch_graph_from_atoms(positions, radii, 0.0, 1.4)
    split = binding.compute_patch_graph_from_atoms(
        positions, radii, 0.0, 1.4, split_borders=True
    )
    multi = plain["patch_cycle_count"] >= 2
    assert multi.any()

    parent = split["patch_parent"]
    count = len(plain["patch_area"])
    assert np.array_equal(np.bincount(parent, minlength=count) > 1, multi)
    np.testing.assert_allclose(
        np.bincount(parent, split["patch_area"], count), plain["patch_area"], atol=1e-9
    )

    def moment(graph):
        return (graph["patch_area_centroid"] - graph["patch_sphere_center"]) * (
            graph["patch_area"] / graph["patch_radius"]
        )[:, None]

    pieces = moment(split)
    np.testing.assert_allclose(
        np.stack([np.bincount(parent, pieces[:, k], count) for k in range(3)], 1),
        moment(plain),
        atol=1e-9,
    )
    cut = parent[split["edge_index"][0]] == parent[split["edge_index"][1]]
    np.testing.assert_allclose(
        split["shared_arc_length"][~cut].sum(), plain["shared_arc_length"].sum(), rtol=1e-12
    )
    assert np.all(split["patch_cycle_count"][np.isin(parent, np.flatnonzero(multi))] == 1)
