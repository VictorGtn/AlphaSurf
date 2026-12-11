"""Cell complex of a patch graph, for cellular message passing.

The SAS patches are the 0-cells, the boundary arcs between two patches the
1-cells, and the corners where arcs meet the 2-cells. A corner where three
spheres meet is a probe position touching three atoms, the apex of an SES
re-entrant face; corners on a cut join pieces of one split patch.
"""

from __future__ import annotations

import numpy as np

from alphasurf.protein.patch_operators import SurfacePatchGraph

Array = np.ndarray

ARC_FEATURES = 7
CORNER_FEATURES = 6


def arc_features(graph: SurfacePatchGraph) -> Array:
    """Log length, sweep, circle radius, crease cosine, normal angle, flags."""
    cells = graph.cells
    first, second = cells["arc_patch"]
    length = cells["arc_length"]
    sweep = cells["arc_sweep"]
    closed = cells["arc_corner"][0] < 0

    # A cut is a great circle of one sphere: zero distance, crease cosine 1.
    radius_first = graph.patch_radius[first]
    radius_second = graph.patch_radius[second]
    distance_squared = np.sum(
        (graph.patch_sphere_center[first] - graph.patch_sphere_center[second]) ** 2,
        axis=1,
    )
    distance = np.sqrt(distance_squared)
    along = np.divide(
        distance_squared + radius_first**2 - radius_second**2,
        2.0 * distance,
        out=np.zeros_like(distance),
        where=distance > 0.0,
    )
    circle_radius = np.sqrt(np.maximum(radius_first**2 - along**2, 0.0))
    # Cosine of the angle between the two sphere normals along the circle.
    crease = np.clip(
        (radius_first**2 + radius_second**2 - distance_squared)
        / (2.0 * radius_first * radius_second),
        -1.0,
        1.0,
    )

    # Signed angle between the patch normals, negative when concave, as in the
    # per-patch junction angle of SurfaceObject.from_patch_graph.
    normals = graph.patch_normal
    centers = graph.patch_center
    angle = np.arccos(
        np.clip(np.sum(normals[first] * normals[second], axis=1), -1.0, 1.0)
    )
    orientation = np.sum(
        (normals[second] - normals[first]) * (centers[second] - centers[first]), axis=1
    )
    angle = np.where(orientation < 0.0, -angle, angle)
    both_valid = graph.patch_normal_valid[first] & graph.patch_normal_valid[second]
    angle = np.where(both_valid, angle, 0.0)

    return np.column_stack(
        (
            np.log(np.maximum(length, 1e-6)),
            sweep,
            circle_radius,
            crease,
            angle,
            closed,
            cells["arc_is_cut"],
        )
    ).astype(np.float32)


def corner_features(graph: SurfacePatchGraph, incidence: Array) -> Array:
    """Triple-point and cut flags, re-entrant solid angle, sorted contact angles.

    ``incidence`` holds unique (arc, corner) pairs. The geometry uses the first
    three atoms around a corner by index; four-atom corners are rare.
    """
    cells = graph.cells
    corner_point = cells["corner_point"]
    corner_count = len(corner_point)
    arc, corner = incidence

    pairs = np.concatenate(
        [
            np.stack((corner, graph.patch_atom_index[cells["arc_patch"][side, arc]]))
            for side in (0, 1)
        ],
        axis=1,
    )
    pairs = np.unique(pairs, axis=1)
    atom_corner, atom = pairs
    patch_of_atom = np.zeros(int(graph.patch_atom_index.max()) + 1, dtype=np.int64)
    patch_of_atom[graph.patch_atom_index] = np.arange(graph.num_patches)
    atom_count = np.bincount(atom_corner, minlength=corner_count)
    start = np.concatenate(([0], np.cumsum(atom_count)[:-1]))
    rank = np.arange(len(atom_corner)) - start[atom_corner]

    # Unit vectors from each corner, a probe centre, towards its first three atoms.
    directions = np.zeros((corner_count, 3, 3))
    keep = rank < 3
    sphere = patch_of_atom[atom[keep]]
    directions[atom_corner[keep], rank[keep]] = (
        graph.patch_sphere_center[sphere] - corner_point[atom_corner[keep]]
    ) / graph.patch_radius[sphere, None]
    present = np.zeros((corner_count, 3), dtype=bool)
    present[atom_corner[keep], rank[keep]] = True

    u, v, w = directions[:, 0], directions[:, 1], directions[:, 2]
    triple = present.all(axis=1)
    # Van Oosterom-Strackee solid angle of the spherical triangle (u, v, w).
    solid_angle = 2.0 * np.arctan2(
        np.abs(np.einsum("ij,ij->i", u, np.cross(v, w))),
        1.0 + np.einsum("ij,ij->i", u, v) + np.einsum("ij,ij->i", v, w)
        + np.einsum("ij,ij->i", w, u),
    )
    solid_angle = np.where(triple, solid_angle, 0.0)
    contact_angles = []
    for a, b in ((0, 1), (1, 2), (0, 2)):
        cosine = np.clip(np.sum(directions[:, a] * directions[:, b], axis=1), -1.0, 1.0)
        contact_angles.append(
            np.where(present[:, a] & present[:, b], np.arccos(cosine), 0.0)
        )
    contact_angles = np.sort(np.stack(contact_angles, axis=1), axis=1)

    on_cut = np.zeros(corner_count, dtype=bool)
    on_cut[corner[cells["arc_is_cut"][arc]]] = True
    return np.column_stack(
        (atom_count == 3, on_cut, solid_angle, contact_angles)
    ).astype(np.float32)


def patch_cell_complex(graph: SurfacePatchGraph) -> dict[str, Array]:
    """Incidences and features of the arcs and corners of ``graph``.

    Returns ``arc_patch_index`` [2, A], ``arc_corner_index`` [2, I] of (arc,
    corner) pairs, ``arc_pair_index`` [2, P] of (source, target) arcs sharing
    the corner ``arc_pair_corner`` [P], ``arc_attr`` [A, ARC_FEATURES] and
    ``corner_attr`` [C, CORNER_FEATURES].
    """
    cells = graph.cells
    arc_corner = cells["arc_corner"]
    arc_ids = np.arange(arc_corner.shape[1])
    closed = arc_corner[0] < 0
    incidence = np.unique(
        np.concatenate(
            [np.stack((arc_ids[~closed], arc_corner[end, ~closed])) for end in (0, 1)],
            axis=1,
        ),
        axis=1,
    )
    # Sort by corner, then pair every incidence with the others of its corner.
    incidence = incidence[:, np.lexsort((incidence[0], incidence[1]))]
    arc, corner = incidence
    degree = np.bincount(corner, minlength=len(cells["corner_point"]))
    start = np.concatenate(([0], np.cumsum(degree)[:-1]))[corner]
    size = degree[corner]
    position = np.arange(len(corner)) - start
    sources, targets = [], []
    for offset in range(1, int(degree.max(initial=1))):
        valid = offset < size
        partner = start[valid] + (position[valid] + offset) % size[valid]
        sources.append(partner)
        targets.append(np.flatnonzero(valid))
    sources = np.concatenate(sources) if sources else np.zeros(0, dtype=np.int64)
    targets = np.concatenate(targets) if targets else np.zeros(0, dtype=np.int64)

    return {
        "arc_patch_index": cells["arc_patch"].astype(np.int64),
        "arc_corner_index": incidence.astype(np.int64),
        "arc_pair_index": np.stack((arc[sources], arc[targets])).astype(np.int64),
        "arc_pair_corner": corner[targets].astype(np.int64),
        "arc_attr": arc_features(graph),
        "corner_attr": corner_features(graph, incidence),
    }
