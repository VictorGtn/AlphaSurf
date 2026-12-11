import importlib.util
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse
import torch
import torch.nn as nn

from alphasurf.network_utils.misc_arch.cellular import CellularDiffusionBlock
from alphasurf.protein.patch_cells import patch_cell_complex
from alphasurf.protein.patch_operators import extract_patch_graph
from alphasurf.protein.surfaces import SurfaceBatch, SurfaceObject


BINDING_DIRECTORY = (
    Path(__file__).resolve().parents[1] / "cgal_alpha_bindings" / "build_py310"
)
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("cgal_patch_graph") is None
    and not any(BINDING_DIRECTORY.glob("cgal_patch_graph*.so")),
    reason="cgal_patch_graph has not been built",
)
CELL_KEYS = (
    "arc_patch_index",
    "arc_corner_index",
    "arc_pair_index",
    "arc_pair_corner",
    "arc_attr",
    "corner_attr",
)


def random_atoms(seed, count=60):
    rng = np.random.default_rng(seed)
    positions = rng.uniform(0.0, 14.0, size=(count, 3)).astype(np.float32)
    radii = rng.uniform(1.5, 1.9, size=count).astype(np.float32)
    return positions, radii


def euler_characteristic(graph):
    """Corners - open arcs + patches; a closed arc adds a corner and an arc."""
    cells = graph.cells
    closed = cells["arc_corner"][0] < 0
    # Each patch is a sphere region with one boundary loop per component of its
    # arc graph, so its interior counts 2 - loops.
    loops = 0
    for patch in range(graph.num_patches):
        mine = (cells["arc_patch"] == patch).any(axis=0)
        ends = np.where(
            closed[mine],
            len(cells["corner_point"]) + np.flatnonzero(mine),
            cells["arc_corner"][:, mine],
        )
        nodes, inverse = np.unique(ends, return_inverse=True)
        inverse = inverse.reshape(ends.shape)
        adjacency = scipy.sparse.coo_matrix(
            (np.ones(inverse.shape[1]), (inverse[0], inverse[1])),
            shape=(len(nodes), len(nodes)),
        )
        if len(nodes):
            loops += scipy.sparse.csgraph.connected_components(adjacency)[0]
    corners = len(cells["corner_point"])
    return corners - np.count_nonzero(~closed) + 2 * graph.num_patches - loops


# A far, isolated sphere makes the triangulation three-dimensional, which the
# direct construction that exports the cells needs.
FAR_ATOM = [0.0, 0.0, 10.0]


def test_three_spheres_meet_at_two_corners():
    side = 1.5
    positions = np.array(
        [[0.0, 0.0, 0.0], [side, 0.0, 0.0], [side / 2, side * np.sqrt(3) / 2, 0.0],
         FAR_ATOM],
        dtype=np.float32,
    )
    graph = extract_patch_graph(
        positions, np.ones(4, dtype=np.float32), alpha=0.0, probe_radius=0.0,
        binding_dir=BINDING_DIRECTORY,
    )
    complex_ = patch_cell_complex(graph)

    assert complex_["arc_attr"].shape == (3, 7)
    assert complex_["corner_attr"].shape == (2, 6)
    assert complex_["arc_corner_index"].shape == (2, 6)
    assert complex_["arc_pair_index"].shape == (2, 12)
    np.testing.assert_array_equal(np.bincount(complex_["arc_corner_index"][1]), [3, 3])
    # The corners sit above and below the plane of the centres, on all spheres.
    corners = graph.cells["corner_point"]
    np.testing.assert_allclose(
        np.linalg.norm(corners[:, None] - positions[None, :3], axis=2), 1.0, atol=1e-5
    )
    np.testing.assert_allclose(corners[:, 2], -corners[::-1, 2], atol=1e-6)
    arcs = complex_["arc_attr"]
    np.testing.assert_allclose(arcs[:, 2], np.sqrt(1.0 - (side / 2) ** 2), rtol=1e-5)
    np.testing.assert_allclose(arcs[:, 3], (2.0 - side**2) / 2.0, rtol=1e-5)
    np.testing.assert_array_equal(arcs[:, 5:], 0.0)
    corner = complex_["corner_attr"]
    np.testing.assert_array_equal(corner[:, :2], [[1.0, 0.0], [1.0, 0.0]])
    np.testing.assert_allclose(corner[0, 2:], corner[1, 2:], rtol=1e-5)
    np.testing.assert_allclose(corner[:, 3:], corner[:, 3:4].repeat(3, axis=1), rtol=1e-5)


def test_two_spheres_share_one_closed_arc():
    graph = extract_patch_graph(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 5.0, 0.0], FAR_ATOM],
                 dtype=np.float32),
        np.ones(4, dtype=np.float32), alpha=0.0, probe_radius=0.0,
        binding_dir=BINDING_DIRECTORY,
    )
    complex_ = patch_cell_complex(graph)

    assert complex_["corner_attr"].shape == (0, 6)
    assert complex_["arc_corner_index"].shape == (2, 0)
    assert complex_["arc_pair_index"].shape == (2, 0)
    np.testing.assert_allclose(
        complex_["arc_attr"][0],
        [np.log(2 * np.pi * np.sqrt(0.75)), 2 * np.pi, np.sqrt(0.75), 0.5, np.pi, 1.0, 0.0],
        rtol=1e-5, atol=1e-6,
    )


@pytest.mark.parametrize("seed", [0, 1])
def test_split_arcs_and_corners_tile_the_same_surface(seed):
    positions, radii = random_atoms(seed)
    plain, split = (
        extract_patch_graph(
            positions, radii, alpha=0.0, split_borders=split_borders,
            binding_dir=BINDING_DIRECTORY,
        )
        for split_borders in (False, True)
    )

    for graph in (plain, split):
        cells = graph.cells
        edge = {tuple(pair): i for i, pair in enumerate(graph.edge_index.T)}
        index = [edge[tuple(pair)] for pair in np.sort(cells["arc_patch"], axis=0).T]
        np.testing.assert_allclose(
            np.bincount(index, weights=cells["arc_length"], minlength=graph.num_edges),
            graph.shared_arc_length,
            rtol=1e-12,
        )
        for end in (0, 1):
            arcs = np.flatnonzero(cells["arc_corner"][end] >= 0)
            for side in (0, 1):
                patch = cells["arc_patch"][side, arcs]
                np.testing.assert_allclose(
                    np.linalg.norm(
                        cells["corner_point"][cells["arc_corner"][end, arcs]]
                        - graph.patch_sphere_center[patch],
                        axis=1,
                    ),
                    graph.patch_radius[patch],
                    atol=1e-9,
                )
    assert not plain.cells["arc_is_cut"].any()
    assert split.cells["arc_is_cut"].any()
    assert euler_characteristic(plain) == euler_characteristic(split)


def cell_surface(seed, C_width=8):
    positions, radii = random_atoms(seed)
    graph = extract_patch_graph(
        positions, radii, alpha=0.0, split_borders=True, binding_dir=BINDING_DIRECTORY
    )
    surface = SurfaceObject.from_patch_graph(graph, k_eig=16, cells=True)
    surface.expand_features(remove_feats=True, feature_keys="all", oh_keys="all")
    surface.x = torch.randn(
        graph.num_patches, C_width, generator=torch.Generator().manual_seed(seed)
    )
    return surface


def test_batching_offsets_cell_indices():
    surfaces = [cell_surface(0), cell_surface(1)]
    batch = SurfaceBatch.batch_from_data_list(surfaces)

    first = surfaces[0]
    patches, arcs, corners = len(first.x), len(first.arc_attr), len(first.corner_attr)
    expected = {
        "arc_patch_index": patches,
        "arc_corner_index": torch.tensor([[arcs], [corners]]),
        "arc_pair_index": arcs,
        "arc_pair_corner": corners,
    }
    for key, offset in expected.items():
        head, tail = getattr(surfaces[0], key), getattr(surfaces[1], key)
        torch.testing.assert_close(
            getattr(batch, key), torch.cat((head, tail + offset), dim=-1)
        )
    for original, separated in zip(surfaces, batch.to_data_list()):
        for key in CELL_KEYS:
            torch.testing.assert_close(getattr(separated, key), getattr(original, key))


def cellular_block(seed=0):
    torch.manual_seed(seed)
    return CellularDiffusionBlock(
        nn.Identity(), C_width=8, cell_width=4, embed_cells=True, dropout=0.0
    ).eval()


def test_block_starts_as_its_diffusion():
    surface = cell_surface(0)
    x = surface.x.clone()
    out = cellular_block()(surface)
    torch.testing.assert_close(out.x, x, rtol=0.0, atol=0.0)


def test_block_ignores_cell_order_and_batch_neighbours():
    block = cellular_block()
    nn.init.normal_(block.patch_update[-1].weight)
    surfaces = [cell_surface(0), cell_surface(1)]
    alone = [block(surface.clone()).x for surface in surfaces]

    batched = block(SurfaceBatch.batch_from_data_list([s.clone() for s in surfaces])).x
    torch.testing.assert_close(batched, torch.cat(alone))

    surface = surfaces[0].clone()
    arc_order = torch.randperm(len(surface.arc_attr))
    corner_order = torch.randperm(len(surface.corner_attr))
    new_arc = torch.argsort(arc_order)
    new_corner = torch.argsort(corner_order)
    surface.arc_attr = surface.arc_attr[arc_order]
    surface.arc_patch_index = surface.arc_patch_index[:, arc_order]
    surface.corner_attr = surface.corner_attr[corner_order]
    surface.arc_corner_index = torch.stack(
        (new_arc[surface.arc_corner_index[0]], new_corner[surface.arc_corner_index[1]])
    )
    surface.arc_pair_index = new_arc[surface.arc_pair_index]
    surface.arc_pair_corner = new_corner[surface.arc_pair_corner]
    torch.testing.assert_close(block(surface).x, alone[0])
