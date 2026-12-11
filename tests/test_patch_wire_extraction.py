import numpy as np

from alphasurf.protein.transforms import PatchExtractor

# Lobe A (indices 0-5) and lobe B (10-13) share no triangle and are joined only
# by a wire. Lobe C (6-9) sits far away so the radius crops it, which makes the
# surviving indices non-contiguous and the renumbering non-trivial.
LOBE_A = np.array(
    [[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0], [2, 1, 0]]
)
LOBE_C = np.array([[100.0, 0, 0], [101, 0, 0], [100, 1, 0], [101, 1, 0]])
LOBE_B = np.array([[10.0, 0, 0], [11, 0, 0], [10, 1, 0], [11, 1, 0]])

VERTS = np.vstack([LOBE_A, LOBE_C, LOBE_B])
FACES = np.array(
    [[0, 1, 2], [1, 3, 2], [1, 4, 3], [4, 5, 3], [6, 7, 8], [7, 9, 8], [10, 11, 12], [11, 13, 12]]
)
WIRES = np.array([[5, 10], [0, 6]])
WIDTHS = np.array([2.0, 7.0])


def extractor(tmp_path, **kwargs):
    np.savez(tmp_path / "pocket.npz", pkt_verts=LOBE_A)
    return PatchExtractor(patch_dir=str(tmp_path), min_verts=1, **kwargs)


def test_wire_keeps_a_lobe_that_shares_no_triangle():
    pe = PatchExtractor(patch_dir="unused", min_verts=1)
    mask = np.ones(len(VERTS), dtype=bool)

    without = pe._get_largest_wired_component(mask, FACES, np.empty((0, 2), dtype=np.int64))
    with_wire = pe._get_largest_wired_component(mask, FACES, WIRES[:1])

    # Triangle connectivity alone keeps only lobe A, the component with the most faces.
    assert without[:6].all() and not without[6:].any()
    # The wire makes lobe B part of the same component; lobe C stays out.
    assert with_wire[:6].all() and with_wire[10:].all() and not with_wire[6:10].any()


def test_extract_patch_returns_the_kept_mask_only_when_wires_are_given(tmp_path):
    pe = extractor(tmp_path, radius=20.0, max_radius=20.0)

    plain = pe.extract_patch(VERTS, FACES, "pocket")
    wired = pe.extract_patch(VERTS, FACES, "pocket", wire_edges=WIRES)

    assert len(plain) == 2
    assert len(wired) == 3
    mask = wired[2]
    assert mask[:6].all() and mask[10:].all() and not mask[6:10].any()


def test_renumbered_wires_point_at_the_same_vertices(tmp_path):
    pe = extractor(tmp_path, radius=20.0, max_radius=20.0)
    patch_verts, _, mask = pe.extract_patch(VERTS, FACES, "pocket", wire_edges=WIRES)

    # protein_loader.py crops and renumbers wires and widths with this mask.
    keep = mask[WIRES].all(axis=1)
    wires = (np.cumsum(mask) - 1)[WIRES[keep]]
    widths = WIDTHS[keep]

    # The wire into the cropped lobe C is gone, and took its width with it.
    np.testing.assert_array_equal(keep, [True, False])
    np.testing.assert_allclose(widths, [2.0])

    # Indices are inside the patch and still name the original endpoints.
    assert wires.min() >= 0 and wires.max() < len(patch_verts)
    np.testing.assert_allclose(patch_verts[wires[0]], VERTS[WIRES[0]])
