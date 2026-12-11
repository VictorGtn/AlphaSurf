"""
Molecular surface generation from a PDB: MSMS, CGAL alpha complex, EDTSurf and
NanoShaper backends, plus the mesh simplification and cleaning applied to all of
them.
"""

import os
import platform
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd
import trimesh

# CGAL_BINDINGS_DIR overrides the default build/ location of the bindings.
_cgal_bindings_dir = os.environ.get("CGAL_BINDINGS_DIR")
if _cgal_bindings_dir is None:
    _current_dir = Path(__file__).resolve().parent
    _cgal_bindings_path = _current_dir.parent.parent / "cgal_alpha_bindings" / "build"
    _cgal_bindings_dir = str(_cgal_bindings_path)

sys.path.insert(0, _cgal_bindings_dir)
print(f"[CGAL] Loading bindings from: {_cgal_bindings_dir}")
import cgal_alpha_algo2 as cgal_alpha  # ty:ignore[unresolved-import] # noqa: E402

print(f"[CGAL] Successfully loaded: {cgal_alpha.__file__}")

# Optional: the same algorithm plus the SINGULAR-edge 1-stratum. Built on
# request (`make cgal_alpha_algo2_wire`), so its absence only rules out
# surface_method="alpha_complex_wire".
try:
    import cgal_alpha_algo2_wire as cgal_alpha_wire  # ty:ignore[unresolved-import] # noqa: E402
except ImportError:
    cgal_alpha_wire = None

from alphasurf.protein.graphs import parse_pdb_path  # noqa: E402

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.realpath(__file__))
    sys.path.append(os.path.join(script_dir, "..", ".."))

from alphasurf.utils.python_utils import silentremove  # noqa: E402


def cluster_triangles_by_vertex_sharing(faces):
    """
    Cluster triangles that share ANY vertex (not just edges).

    More robust for alpha_complex surfaces with linkers/flexible regions.

    Args:
        faces: (N, 3) array of triangle vertex indices

    Returns:
        triangle_clusters: (N,) array of cluster IDs
        cluster_n_triangles: (K,) array of triangle counts per cluster
    """
    from collections import defaultdict

    n_faces = len(faces)

    vertex_to_faces = defaultdict(list)
    for face_idx, face in enumerate(faces):
        for vertex_idx in face:
            vertex_to_faces[vertex_idx].append(face_idx)

    # Union-Find data structure
    parent = list(range(n_faces))

    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])  # Path compression
        return parent[x]

    def union(x, y):
        root_x = find(x)
        root_y = find(y)
        if root_x != root_y:
            parent[root_x] = root_y

    for face_list in vertex_to_faces.values():
        if len(face_list) > 1:
            for i in range(1, len(face_list)):
                union(face_list[0], face_list[i])

    cluster_map = {}
    triangle_clusters = np.zeros(n_faces, dtype=np.int32)

    for face_idx in range(n_faces):
        root = find(face_idx)
        if root not in cluster_map:
            cluster_map[root] = len(cluster_map)
        triangle_clusters[face_idx] = cluster_map[root]

    n_clusters = len(cluster_map)
    cluster_n_triangles = np.zeros(n_clusters, dtype=np.int32)
    for cluster_id in triangle_clusters:
        cluster_n_triangles[cluster_id] += 1

    return triangle_clusters, cluster_n_triangles


def save_debug_ply(mesh, base_name, step_name):
    """
    Save a debug .ply file at a specific processing step for visualization and debugging.
    """
    debug_filename = f"{base_name}_{step_name}.ply"
    try:
        o3d.io.write_triangle_mesh(debug_filename, mesh)
        print(
            f"Debug: Saved {debug_filename} ({len(mesh.vertices)} verts, {len(mesh.triangles)} faces)"
        )
    except Exception as e:
        print(f"Warning: Failed to save debug file {debug_filename}: {e}")


def parse_verts(vert_file, face_file, keep_normals=False, keep_atom_idx=False):
    """
    Read the .vert and .face files written by MSMS into (verts, faces),
    followed by normals and by the zero-based index of the sphere each vertex
    sits on, when those are requested.
    """
    with open(vert_file, "r", errors="ignore") as f:
        # Parse the file and ensure it looks sound
        lines = f.readlines()
        n_vert = int(lines[2].split()[0])
        no_header = lines[3:]
        assert len(no_header) == n_vert

        # Parse the info to retrieve vertices and normals
        split_lines = [line.split() for line in no_header]
        coords = np.array([line[:6] for line in split_lines]).astype(np.float32)
        verts = coords[:, :3]
        if keep_normals:
            normals = coords[:, 3:6]
        if keep_atom_idx:
            atom_idx = np.array([line[7] for line in split_lines], dtype=np.int32)
            atom_idx -= 1

    with open(face_file, "r", errors="ignore") as f:
        # Parse the file and ensure it looks sound
        lines = f.readlines()
        n_faces = int(lines[2].split()[0])
        no_header = lines[3:]
        assert len(no_header) == n_faces

        # Parse the lines and remove 1 to get zero based indexing
        lines = [line.split() for line in no_header]
        lines = np.array(lines).astype(np.int32)
        faces = lines[:, :3]
        faces -= 1

    out = [verts, faces]
    if keep_normals:
        out.append(normals)
    if keep_atom_idx:
        out.append(atom_idx)
    return tuple(out)


def pdb_to_surf(
    pdb_path,
    out_name=None,
    density=1.0,
    remove_files=True,
    atom_pos=None,
    atom_radius=None,
    keep_atom_idx=False,
    probe_radius=None,
    all_components=False,
):
    """
    Run MSMS on a PDB (or on explicit atom_pos/atom_radius) and return
    (verts, faces), followed by each vertex's sphere index when keep_atom_idx is
    set. That index addresses rows of atom_pos when it is supplied, and rows of
    pdb_to_xyzr output otherwise. MSMS uses a probe radius of 1.5 when
    probe_radius is None. Intermediate files are written next to out_name.

    By default MSMS surfaces only its first component, which on a structure made
    of separate pieces can be a small fragment. With all_components every piece
    is surfaced and the pieces are returned together in one index space.
    """
    if out_name is None:
        out_name = os.path.join(
            tempfile.gettempdir(),
            f"{Path(pdb_path).stem}_{os.getpid()}_{uuid.uuid4().hex}",
        )
    out_name = str(Path(out_name).with_suffix(""))
    vert_file = out_name + ".vert"
    face_file = out_name + ".face"
    xyzr_name = f"{out_name}_temp.xyzr"
    log_name = f"{out_name}_msms.log"

    script_dir = os.path.dirname(os.path.realpath(__file__))
    binary_base_path = os.path.abspath(os.path.join(script_dir, "..", "..", "bin"))

    system = platform.system()
    if system == "Darwin":  # macOS
        platform_dir = "msms_macos"
    elif system == "Linux":
        platform_dir = "msms_linux"
    elif system == "Windows":
        platform_dir = "msms_windows"
    else:
        raise RuntimeError(f"Unsupported platform: {system}")

    binary_path = os.path.join(binary_base_path, platform_dir)
    msms_path = os.path.abspath(os.path.join(binary_path, "msms"))
    success = False
    try:
        with open(xyzr_name, "w") as f:
            if atom_pos is not None and atom_radius is not None:
                for pos, radius in zip(atom_pos, atom_radius):
                    f.write(
                        f"{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f} {float(radius):.6f}\n"
                    )
            else:
                pdb2xyzr_path = os.path.join(binary_path, "pdb_to_xyzr")
                subprocess.run(
                    [pdb2xyzr_path, pdb_path], stdout=f, cwd=binary_path, check=True
                )

        # Then run msms on this file
        msms_args = [
            msms_path,
            "-if",
            xyzr_name,
            "-of",
            out_name,
            "-density",
            str(density),
        ]
        if probe_radius is not None:
            msms_args += ["-probe_radius", str(probe_radius)]
        if all_components:
            msms_args.append("-all_components")
        with open(log_name, "w") as f:
            result = subprocess.run(
                msms_args, stdout=f, stderr=f, cwd=binary_path, timeout=300
            )
        if result.returncode != 0:
            print(
                f"*** An error occurred while executing the command: {' '.join(msms_args)}, see log file for details. *** "
            )
            raise RuntimeError(f"MSMS failed with return code {result.returncode}")
        # MSMS writes component k > 0 to <out_name>_<k>.vert/.face.
        component_files = [(vert_file, face_file)]
        while all_components and os.path.exists(
            f"{out_name}_{len(component_files)}.vert"
        ):
            k = len(component_files)
            component_files.append((f"{out_name}_{k}.vert", f"{out_name}_{k}.face"))
        pieces = [
            parse_verts(vert_file=v, face_file=f, keep_atom_idx=keep_atom_idx)
            for v, f in component_files
        ]
        offsets = [
            sum(len(piece[0]) for piece in pieces[:k]) for k in range(len(pieces))
        ]
        parsed = (
            np.vstack([piece[0] for piece in pieces]),
            np.vstack([piece[1] + offset for piece, offset in zip(pieces, offsets)]),
            *(
                np.concatenate(column)
                for column in zip(*(piece[2:] for piece in pieces))
            ),
        )
        success = True
    except Exception as e:
        raise e
    finally:
        # Only cleanup when successful; on failure keep artifacts for debugging
        if remove_files and success:
            silentremove(xyzr_name)
            silentremove(log_name)
            for v, f in component_files:
                silentremove(v)
                silentremove(f)
    return parsed


def pdb_to_surf_with_min(
    pdb_path,
    out_name=None,
    min_number=256,
    remove_files=True,
    atom_pos=None,
    atom_radius=None,
):
    """
    Rerun MSMS at increasing density until the mesh has at least min_number
    vertices, which DiffusionNet's operators require.
    """

    number_of_vertices = 0
    density = 1.0
    verts, faces = None, None
    while number_of_vertices < min_number:
        verts, faces = pdb_to_surf(
            pdb_path=pdb_path,
            out_name=out_name,
            density=density,
            remove_files=remove_files,
            atom_pos=atom_pos,
            atom_radius=atom_radius,
        )
        number_of_vertices = len(verts)
        density += 1
    return verts, faces


def pdb_to_alpha_complex(
    pdb_path,
    alpha_value=0.001,
    atom_pos=None,
    atom_radius=None,
):
    """Build the weighted alpha complex of a structure via the CGAL bindings."""
    pdb_path = os.path.abspath(pdb_path)
    from alphasurf.utils.timing_stats import Timer

    if atom_pos is None or atom_radius is None:
        with Timer("pdb_to_array"):
            parsed_data = parse_pdb_path(pdb_path, use_pqr=False)
        atom_pos = parsed_data[5]
        atom_radius = parsed_data[7]

    if atom_pos is None or atom_radius is None:
        raise RuntimeError(f"Could not parse atom positions or radii for {pdb_path}")

    # Check for NaN or Inf values to prevent C++ segmentation fault
    if np.isnan(atom_pos).any() or np.isinf(atom_pos).any():
        raise RuntimeError(
            f"pdb_to_alpha_complex failed for : {pdb_path} data must be finite, check for nan or inf values in atom_pos"
        )
    if np.isnan(atom_radius).any() or np.isinf(atom_radius).any():
        raise RuntimeError(
            f"pdb_to_alpha_complex failed for : {pdb_path} data must be finite, check for nan or inf values in atom_radius"
        )

    if len(atom_pos) == 0:
        raise RuntimeError(
            f"pdb_to_alpha_complex failed for : {pdb_path} - No atoms found (empty array)"
        )

    with Timer("sbl_alpha_complex"):
        verts, faces = cgal_alpha.compute_alpha_complex_algo2_from_atoms(
            atom_pos.astype(np.float32),
            atom_radius.astype(np.float32),
            float(alpha_value),
            1.4,
        )

    return verts, faces


def pdb_to_alpha_complex_wire(
    pdb_path,
    alpha_value=0.001,
    atom_pos=None,
    atom_radius=None,
):
    """Alpha-complex surface plus its SINGULAR edges, in one vertex index space.

    Same construction as pdb_to_alpha_complex, but the edges of the complex that
    carry no triangle are returned too. They hold the thin necks the 2-skeleton
    cannot represent, so keeping them is what stops a dumbbell-shaped molecule
    from splitting into two surfaces. Each wire also carries the width of its
    neck, from wire_neck_widths.

    Returns (verts, faces, wire_edges, wire_widths).
    """
    if cgal_alpha_wire is None:
        raise RuntimeError(
            "cgal_alpha_algo2_wire is not built; run "
            "`make cgal_alpha_algo2_wire` in cgal_alpha_bindings/build"
        )

    pdb_path = os.path.abspath(pdb_path)
    from alphasurf.utils.timing_stats import Timer

    if atom_pos is None or atom_radius is None:
        with Timer("pdb_to_array"):
            parsed_data = parse_pdb_path(pdb_path, use_pqr=False)
        atom_pos = parsed_data[5]
        atom_radius = parsed_data[7]

    if atom_pos is None or atom_radius is None:
        raise RuntimeError(f"Could not parse atom positions or radii for {pdb_path}")
    if np.isnan(atom_pos).any() or np.isinf(atom_pos).any():
        raise RuntimeError(
            f"pdb_to_alpha_complex_wire failed for : {pdb_path} data must be finite, check for nan or inf values in atom_pos"
        )
    if np.isnan(atom_radius).any() or np.isinf(atom_radius).any():
        raise RuntimeError(
            f"pdb_to_alpha_complex_wire failed for : {pdb_path} data must be finite, check for nan or inf values in atom_radius"
        )
    if len(atom_pos) == 0:
        raise RuntimeError(
            f"pdb_to_alpha_complex_wire failed for : {pdb_path} - No atoms found (empty array)"
        )

    probe_radius = 1.4
    with Timer("sbl_alpha_complex"):
        out = cgal_alpha_wire.compute_alpha_complex_algo2_wire_from_atoms(
            atom_pos.astype(np.float32),
            atom_radius.astype(np.float32),
            float(alpha_value),
            probe_radius,
        )

    wire_widths = wire_neck_widths(
        out["verts"], out["wire_edges"], atom_pos, atom_radius, probe_radius
    )
    return out["verts"], out["faces"], out["wire_edges"], wire_widths


def wire_neck_widths(verts, wire_edges, atom_pos, atom_radius, probe_radius=1.4):
    """Circumference 2 pi rho of the neck each wire edge carries.

    Alpha-complex vertices are atom centres. A SINGULAR edge joins two
    probe-inflated balls that overlap, and since no triangle of the complex
    contains it, no third ball reaches the circle where they meet: that circle,
    of radius rho, is a whole neck of the solvent accessible surface.
    """
    from scipy.spatial import cKDTree

    wire_edges = np.asarray(wire_edges, dtype=np.int64).reshape(-1, 2)
    _, atom = cKDTree(atom_pos).query(np.asarray(verts)[wire_edges.ravel()])
    a, b = atom.reshape(-1, 2).T
    pos = np.asarray(atom_pos, dtype=np.float64)
    radius = np.asarray(atom_radius, dtype=np.float64) + probe_radius
    d = np.linalg.norm(pos[a] - pos[b], axis=1)
    d_a = (d**2 + radius[a] ** 2 - radius[b] ** 2) / (2 * d)
    return 2 * np.pi * np.sqrt(np.maximum(radius[a] ** 2 - d_a**2, 0.0))


def wire_joins_components(n_verts, faces, wire_edges, follow_chains=True):
    """Mask of the wires that link different triangle components.

    A wire links two components when its two ends lie on triangles of different
    components; a wire between two vertices that triangles already connect is a
    shortcut. A vertex with no triangle is lone: a wire through lone vertices is
    kept when it lies on a chain of wires joining two different components,
    while dead-end chains and chains returning to their own component are masked
    out. Without follow_chains every wire touching a lone vertex is masked out.
    """
    import scipy.sparse
    from scipy.sparse.csgraph import connected_components

    def components(n, edges):
        adjacency = scipy.sparse.coo_matrix(
            (np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)
        )
        return connected_components(adjacency, directed=False)[1]

    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    wire_edges = np.asarray(wire_edges, dtype=np.int64).reshape(-1, 2)
    tri_edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    labels = components(n_verts, tri_edges)
    on_face = np.zeros(n_verts, dtype=bool)
    on_face[faces.ravel()] = True
    on_face_ends = on_face[wire_edges].all(axis=1)
    linking = on_face_ends & (labels[wire_edges[:, 0]] != labels[wire_edges[:, 1]])
    if not follow_chains or on_face_ends.all():
        return linking

    # Contract every triangle component to one node; lone vertices keep their own.
    n_comp = labels.max() + 1
    n_nodes = n_comp + n_verts
    node = np.where(on_face, labels, n_comp + np.arange(n_verts))
    ends = node[wire_edges]
    lone = np.arange(n_nodes) >= n_comp
    chain = ~on_face_ends & (ends[:, 0] != ends[:, 1])
    # Strip dead ends: a lone vertex left with a single chain wire leads nowhere.
    while True:
        degree = np.bincount(ends[chain].ravel(), minlength=n_nodes)
        dead = chain & (lone & (degree == 1))[ends].any(axis=1)
        if not dead.any():
            break
        chain &= ~dead

    # A cluster of lone vertices bridges when its chains reach two components.
    cluster = components(n_nodes, ends[chain & lone[ends].all(axis=1)])
    lone_end = np.where(lone[ends[:, 0]], ends[:, 0], ends[:, 1])
    comp_end = np.where(lone[ends[:, 0]], ends[:, 1], ends[:, 0])
    attach = chain & ~lone[ends].all(axis=1)
    pairs = np.unique(
        np.stack([cluster[lone_end[attach]], comp_end[attach]], axis=1), axis=0
    )
    bridging = np.bincount(pairs[:, 0], minlength=n_nodes) >= 2
    return linking | (chain & bridging[cluster[lone_end]])


def untuft_with_wire(verts, faces, wire_edges, wire_widths=None):
    """Merge vertices sharing a position, as the untufted mesh_simplification does.

    Faces and wires are renumbered onto the merged vertices, which keep the
    order of their first copy. Degenerate faces and wires are removed, and of
    the faces repeating the same three vertices or the wires repeating the same
    pair, only the first is kept; wire_widths, when given, follows its wires.
    """
    verts = np.asarray(verts)
    _, first, inverse = np.unique(verts, axis=0, return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=np.int64)
    rank[np.argsort(first)] = np.arange(len(first))
    old_to_new = rank[inverse.ravel()]

    def dedupe(simplices):
        simplices = old_to_new[np.asarray(simplices, dtype=np.int64)]
        ordered = np.sort(simplices, axis=1)
        valid = np.flatnonzero((np.diff(ordered, axis=1) != 0).all(axis=1))
        _, first_copy = np.unique(ordered[valid], axis=0, return_index=True)
        keep = valid[np.sort(first_copy)]
        return simplices[keep], keep

    faces_out, _ = dedupe(np.asarray(faces).reshape(-1, 3))
    wires_out, keep_wire = dedupe(np.asarray(wire_edges).reshape(-1, 2))
    if wire_widths is not None:
        wire_widths = np.asarray(wire_widths)[keep_wire]
    return verts[np.sort(first)], faces_out, wires_out, wire_widths


def filter_components_with_wire(
    verts, faces, wire_edges, wire_widths=None, min_fraction=0.01
):
    """Drop small components, counting wire edges as connections.

    cluster_triangles_by_vertex_sharing groups triangles, so a neck made of wire
    edges is invisible to it and the lobes it joins look like separate surfaces.
    Here the union-find runs over vertices with triangle edges and wire edges
    both, then components below min_fraction of the largest are removed and the
    arrays are reindexed together; wire_widths, when given, follows its wires.
    """
    import scipy.sparse
    from scipy.sparse.csgraph import connected_components

    faces = np.asarray(faces)
    wire_edges = np.asarray(wire_edges).reshape(-1, 2)
    n_verts = len(verts)

    tri_edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    all_edges = np.vstack([tri_edges, wire_edges]) if len(wire_edges) else tri_edges
    adjacency = scipy.sparse.coo_matrix(
        (np.ones(len(all_edges)), (all_edges[:, 0], all_edges[:, 1])),
        shape=(n_verts, n_verts),
    )
    n_comp, labels = connected_components(adjacency, directed=False)

    # Isolated vertices are their own components; size is counted over vertices
    # a face or a wire actually uses.
    used = np.zeros(n_verts, dtype=bool)
    used[all_edges.ravel()] = True
    sizes = np.bincount(labels[used], minlength=n_comp)
    cutoff = max(1, int(min_fraction * sizes.max()))
    keep_label = sizes >= cutoff

    keep_vert = used & keep_label[labels]
    old_to_new = np.full(n_verts, -1, dtype=np.int64)
    old_to_new[keep_vert] = np.arange(keep_vert.sum())

    faces_out = old_to_new[faces[keep_vert[faces].all(axis=1)]]
    if len(wire_edges):
        keep_wire = keep_vert[wire_edges].all(axis=1)
        wire_out = old_to_new[wire_edges[keep_wire]]
    else:
        keep_wire = np.zeros(0, dtype=bool)
        wire_out = np.zeros((0, 2), dtype=np.int64)
    if wire_widths is not None:
        wire_widths = np.asarray(wire_widths)[keep_wire]

    return verts[keep_vert], faces_out, wire_out, wire_widths, int(keep_label.sum())


def remove_abnormal_triangles(verts, faces):
    """Remove abnormal triangles (angles ~180 or ~0) in the mesh

    Returns:
        (verts, faces) with the abnormal faces dropped
    """
    v1 = verts[faces[:, 0]]
    v2 = verts[faces[:, 1]]
    v3 = verts[faces[:, 2]]
    e1 = v3 - v2
    e2 = v1 - v3
    e3 = v2 - v1
    L1 = np.linalg.norm(e1, axis=1)
    L2 = np.linalg.norm(e2, axis=1)
    L3 = np.linalg.norm(e3, axis=1)
    cos1 = np.einsum("ij,ij->i", -e2, e3) / (L2 * L3)
    cos2 = np.einsum("ij,ij->i", e1, -e3) / (L1 * L3)
    cos3 = np.einsum("ij,ij->i", -e1, e2) / (L1 * L2)
    cos123 = np.concatenate(
        (cos1.reshape(-1, 1), cos2.reshape(-1, 1), cos3.reshape(-1, 1)), axis=-1
    )
    valid_faces = np.where(np.all(1 - cos123**2 > 1e-5, axis=-1))[0]
    faces_new = faces[valid_faces]
    return verts, faces_new


def check_mesh_validity(mesh, check_triangles=False):
    """Check if a mesh is valid by following criteria

    1) disconnected
    2) has isolated vertex
    3) face has duplicated vertices (same vertex on a face)
    4) has triangles with angle ~0 or ~180

    Returns
        four-tuple of bool: above criteria

    """
    mesh.enable_connectivity()
    verts, faces = mesh.vertices, mesh.faces

    # check if a manifold is all-connected using BFS
    visited = np.zeros(len(verts)).astype(bool)
    groups = []
    for ivert in range(len(verts)):
        if visited[ivert]:
            continue
        old_visited = visited.copy()
        queue = [ivert]
        visited[ivert] = True
        while queue:
            curr = queue.pop(0)
            for nbr in mesh.get_vertex_adjacent_vertices(curr):
                if not visited[nbr]:
                    queue.append(nbr)
                    visited[nbr] = True
        groups.append(np.where(np.logical_xor(old_visited, visited))[0])
    groups = sorted(groups, key=lambda x: len(x), reverse=True)
    assert sum(len(ig) for ig in groups) == sum(visited) == len(verts)
    disconnected = len(groups) > 1

    # check for isolated vertices
    valid_verts = np.unique(faces)
    has_isolated_verts = verts.shape[0] != len(valid_verts)

    # check for faces with duplicate vertices
    df = pd.DataFrame(faces)
    df = df[df.nunique(axis=1) == 3]
    has_duplicate_verts = df.shape[0] != mesh.num_faces

    # check for abnormal triangles
    if check_triangles:
        v1 = verts[faces[:, 0]]
        v2 = verts[faces[:, 1]]
        v3 = verts[faces[:, 2]]
        e1 = v3 - v2
        e2 = v1 - v3
        e3 = v2 - v1
        L1 = np.linalg.norm(e1, axis=1)
        L2 = np.linalg.norm(e2, axis=1)
        L3 = np.linalg.norm(e3, axis=1)
        cos1 = np.einsum("ij,ij->i", -e2, e3) / (L2 * L3)
        cos2 = np.einsum("ij,ij->i", e1, -e3) / (L1 * L3)
        cos3 = np.einsum("ij,ij->i", -e1, e2) / (L1 * L2)
        cos123 = np.concatenate(
            (cos1.reshape(-1, 1), cos2.reshape(-1, 1), cos3.reshape(-1, 1)), axis=-1
        )
        valid_faces = np.where(np.all(1 - cos123**2 >= 1e-5, axis=-1))[0]
        has_abnormal_triangles = faces.shape[0] != len(valid_faces)
    else:
        has_abnormal_triangles = False

    return disconnected, has_isolated_verts, has_duplicate_verts, has_abnormal_triangles


def mesh_simplification(
    verts,
    faces,
    out_ply,
    face_reduction_rate=1.0,
    min_vert_number=140,
    max_vert_number=100000,
    use_pymesh=True,
    surface_method="msms",
    obj_name=None,
    tufting=False,
    allow_multiple_components=False,
):
    """
    Simplify and clean a mesh.
    Simplification is based on coarsening with iterative quadratic decimation
    Cleaning involves discarding small disconnected components, unreferenced faces and vertices...

    Most of the computation time resides in the coarsening.
    """

    # remeshing to have a target number of vertices
    faces_num = max(min_vert_number * 2 + 1, int(face_reduction_rate * len(faces)))
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(verts), o3d.utility.Vector3iVector(faces)
    )
    if surface_method != "alpha_complex":
        mesh.remove_non_manifold_edges()
    if not tufting:
        mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    if not tufting:
        mesh.remove_duplicated_triangles()

    mesh.remove_unreferenced_vertices()
    if face_reduction_rate < 1.0:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=faces_num)

    verts_out = np.asarray(mesh.vertices)
    faces_out = np.asarray(mesh.triangles)

    drop_ratio = 0.0
    drop_ratio_vertex = 0.0

    if not use_pymesh:
        use_vertex_clustering = surface_method != "msms"

        if use_vertex_clustering:
            vc_clusters, vc_cluster_n = cluster_triangles_by_vertex_sharing(
                np.asarray(mesh.triangles)
            )
            vc_clusters = np.asarray(vc_clusters)
            vc_cluster_n = np.asarray(vc_cluster_n)

            largest_cluster_size = np.max(vc_cluster_n)
            cutoff = int(0.01 * largest_cluster_size)
            if not allow_multiple_components:
                assert (vc_cluster_n >= cutoff).sum() == 1, (
                    f"Multi-cluster ({surface_method}): {vc_cluster_n} (cutoff={cutoff})"
                )

            triangles_to_remove = vc_cluster_n[vc_clusters] < cutoff
            dropped_faces = np.sum(triangles_to_remove)
            total_faces = len(vc_clusters)
            drop_ratio = dropped_faces / total_faces if total_faces > 0 else 0.0
            mesh.remove_triangles_by_mask(triangles_to_remove)
            mesh.remove_unreferenced_vertices()
            mesh.remove_degenerate_triangles()
        else:
            triangle_clusters, cluster_n_triangles, _ = (
                mesh.cluster_connected_triangles()
            )
            triangle_clusters = np.asarray(triangle_clusters)
            cluster_n_triangles = np.asarray(cluster_n_triangles)

            largest_cluster_size = np.max(cluster_n_triangles)
            cutoff = int(0.01 * largest_cluster_size)
            if not allow_multiple_components:
                assert (cluster_n_triangles >= cutoff).sum() == 1, (
                    f"Multi-cluster ({surface_method}): {cluster_n_triangles} (cutoff={cutoff})"
                )

            triangles_to_remove = cluster_n_triangles[triangle_clusters] < cutoff
            dropped_faces = np.sum(triangles_to_remove)
            total_faces = len(triangle_clusters)
            drop_ratio = dropped_faces / total_faces if total_faces > 0 else 0.0
            mesh.remove_triangles_by_mask(triangles_to_remove)
            mesh.remove_unreferenced_vertices()
            mesh.remove_degenerate_triangles()

        if drop_ratio > 0.1:
            msg = f"WARNING: Dropped {drop_ratio:.1%} of faces in component filtering"
            if obj_name:
                msg += f" for {obj_name}"
        verts_out = np.asarray(mesh.vertices).astype(np.float32)
        faces_out = np.asarray(mesh.triangles).astype(np.int32)

    if use_pymesh:
        import pymesh

        # cleaning the mesh with Pymesh
        mesh_py = pymesh.form_mesh(verts_out, faces_out)
        disconnected, isolated_verts, duplicate_verts, abnormal_triangles = (
            check_mesh_validity(mesh_py, check_triangles=True)
        )
        _ = not (
            disconnected or isolated_verts or duplicate_verts or abnormal_triangles
        )

        mesh_py, _ = pymesh.remove_duplicated_vertices(mesh_py, 1e-6)  # duplicate
        mesh_py, _ = pymesh.remove_degenerated_triangles(
            mesh_py, 100
        )  # colinear vertices

        num_verts = mesh_py.num_vertices
        iteration = 0
        while iteration < 10:
            mesh_py, _ = pymesh.collapse_short_edges(mesh_py, rel_threshold=0.1)
            mesh_py, _ = pymesh.remove_obtuse_triangles(mesh_py, 170.0, 100)
            if abs(mesh_py.num_vertices - num_verts) < 20:
                break
            num_verts = mesh_py.num_vertices
            iteration += 1

        mesh_py = pymesh.resolve_self_intersection(mesh_py)
        mesh_py, _ = pymesh.remove_duplicated_faces(mesh_py)  # easy
        mesh_py, _ = pymesh.remove_obtuse_triangles(mesh_py, 179.0, 100)
        mesh_py = pymesh.form_mesh(
            *remove_abnormal_triangles(mesh_py.vertices, mesh_py.faces)
        )
        mesh_py, _ = pymesh.remove_isolated_vertices(
            mesh_py
        )  # vertices not in faces, easy with index
        verts_py, faces_py = (
            np.array(mesh_py.vertices, dtype=np.float32),
            np.array(mesh_py.faces, dtype=np.int32),
        )

        disconnected, isolated_verts, duplicate_verts, abnormal_triangles = (
            check_mesh_validity(mesh_py, check_triangles=True)
        )
        is_valid_mesh = not (
            disconnected or isolated_verts or duplicate_verts or abnormal_triangles
        )

        if not is_valid_mesh:
            raise ValueError("Mesh is not valid")
        verts_out = verts_py
        faces_out = faces_py

    if verts_out.shape[0] > max_vert_number:
        raise ValueError(f"Too many vertices in the mesh: {verts_out.shape[0]}")
    if verts_out.shape[0] < min_vert_number:
        raise ValueError(f"Not enough vertices in the mesh: {verts_out.shape[0]}")

    if out_ply is not None:
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(verts_out), o3d.utility.Vector3iVector(faces_out)
        )
        o3d.io.write_triangle_mesh(out_ply, mesh, write_vertex_normals=True)

    verts_out = verts_out.astype(np.float32)
    faces_out = faces_out.astype(np.int32)
    # trimesh's own processing merges duplicate vertices, which tufting needs kept.
    mesh = trimesh.Trimesh(vertices=verts_out, faces=faces_out, process=not tufting)
    if not tufting:
        mesh.update_faces(mesh.unique_faces())
        mesh.remove_unreferenced_vertices()
    verts_out = np.array(mesh.vertices).astype(np.float32)
    faces_out = np.array(mesh.faces).astype(np.int32)

    return verts_out, faces_out, drop_ratio, drop_ratio_vertex


def pdb_to_edtsurf(pdb_path, grid_scale=0.5, surface_type=3):
    """Generate the outer surface (no internal cavities) using EDTSurf: the molecular
    surface by default, the solvent-accessible surface with surface_type=2."""
    EDTSURF_BIN = str(Path(__file__).resolve().parents[3] / "EDTSurf" / "EDTSurf")
    out_base = os.path.join(tempfile.gettempdir(), f"edtsurf_{os.getpid()}")
    ply_file = out_base + ".ply"

    try:
        result = subprocess.run(
            [
                EDTSURF_BIN,
                "-i",
                pdb_path,
                "-o",
                out_base,
                "-s",
                str(surface_type),
                "-p",
                "1.4",
                "-f",
                str(grid_scale),
                "-h",
                "2",
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if not os.path.exists(ply_file):
            rc = result.returncode
            if rc < 0:
                import signal as _sig_mod

                try:
                    sname = _sig_mod.Signals(-rc).name
                    exit_desc = f"crashed with {sname} (rc={rc})"
                except (ValueError, RuntimeError):
                    exit_desc = f"crashed with signal {-rc} (rc={rc})"
            elif rc > 0:
                exit_desc = f"exited with error (rc={rc})"
            else:
                exit_desc = "exited cleanly but produced no output"
            stderr_tail = (result.stderr or "").strip().splitlines()
            stderr_last = stderr_tail[-1][:140] if stderr_tail else ""
            if stderr_last:
                exit_desc += f": {stderr_last}"
            raise RuntimeError(f"EDTSurf {exit_desc}")

        mesh = trimesh.load(ply_file, process=False)
        verts = np.array(mesh.vertices, dtype=np.float32)
        faces = np.array(mesh.faces, dtype=np.int32)
        return verts, faces
    finally:
        silentremove(ply_file)
        silentremove(out_base + ".asa")
        silentremove(out_base + "-cav.pdb")


def _parse_off(off_path):
    with open(off_path, "r") as f:
        line = f.readline()
        if line.startswith("OFF"):
            line = f.readline()
        while line.startswith("#") or line.strip() == "":
            line = f.readline()
        n_verts, n_faces, _ = map(int, line.split())
        verts = np.loadtxt(
            f, max_rows=n_verts, dtype=np.float32, usecols=(0, 1, 2), ndmin=2
        )
        faces = np.loadtxt(
            f, max_rows=n_faces, dtype=np.int32, usecols=(1, 2, 3), ndmin=2
        )
    return verts, faces


def pdb_to_nanoshaper(
    pdb_path,
    probe_radius=1.4,
    grid_scale=0.3,
    atom_pos=None,
    atom_radius=None,
):
    """Generate SES molecular surface using NanoShaper."""
    NANOSHAPER_BIN = str(
        Path(__file__).resolve().parents[3]
        / "nanoshaper-master"
        / "build"
        / "NanoShaper"
    )

    work_dir = tempfile.mkdtemp(prefix="nanoshaper_")
    xyzr_file = os.path.join(work_dir, "atoms.xyzr")
    conf_file = os.path.join(work_dir, "conf.prm")
    off_file = os.path.join(work_dir, "triangulatedSurf.off")

    try:
        if atom_pos is None or atom_radius is None:
            parsed_data = parse_pdb_path(pdb_path, use_pqr=False)
            atom_pos = parsed_data[5]
            atom_radius = parsed_data[7]

        if atom_pos is None or atom_radius is None:
            raise RuntimeError(
                f"Could not parse atom positions or radii for {pdb_path}"
            )

        with open(xyzr_file, "w") as f:
            for i in range(len(atom_pos)):
                f.write(
                    f"{atom_pos[i, 0]:.6f} {atom_pos[i, 1]:.6f} "
                    f"{atom_pos[i, 2]:.6f} {atom_radius[i]:.6f}\n"
                )

        conf = (
            f"Compute_Vertex_Normals = true\n"
            f"Save_Mesh_MSMS_Format = false\n"
            f"Load_Balancing = true\n"
            f"Grid_scale = {grid_scale}\n"
            f"Grid_perfil = 80.0\n"
            f"XYZR_FileName = {xyzr_file}\n"
            f"Build_epsilon_maps = false\n"
            f"Build_status_map = true\n"
            f"Tri2Balls = false\n"
            f"Surface = ses\n"
            f"Smooth_Mesh = true\n"
            f"Number_thread = 1\n"
            f"Skin_Surface_Parameter = 0.45\n"
            f"Blobbyness = -2.5\n"
            f"Skip_Mem_CleanUp = true\n"
            f"Patch_Based_Algorithm = true\n"
            f"Analytical_Ray_Vs_Torus_Intersection = true\n"
            f"Force_Serial_Build = false\n"
            f"Max_Num_Atoms = -1\n"
            f"Domain_Shrinkage = 1.0\n"
            f"Optimize_Grids = true\n"
            f"Cavity_Detection_Filling = true\n"
            f"Conditional_Volume_Filling_Value = 99999.0\n"
            f"Keep_Water_Shaped_Cavities = false\n"
            f"Probe_Radius = {probe_radius}\n"
            f"Max_Probes_Self_Intersections = 100\n"
            f"Self_Intersections_Grid_Coefficient = 1.5\n"
            f"Accurate_Triangulation = true\n"
            f"Triangulation = true\n"
            f"Check_duplicated_vertices = true\n"
            f"Save_Status_map = false\n"
            f"Save_PovRay = false\n"
        )
        with open(conf_file, "w") as f:
            f.write(conf)

        result = subprocess.run(
            [NANOSHAPER_BIN, conf_file],
            cwd=work_dir,
            capture_output=True,
            text=True,
            timeout=300,
        )

        if not os.path.exists(off_file):
            rc = result.returncode
            if rc < 0:
                import signal as _sig_mod

                try:
                    sname = _sig_mod.Signals(-rc).name
                    exit_desc = f"crashed with {sname} (rc={rc})"
                except (ValueError, RuntimeError):
                    exit_desc = f"crashed with signal {-rc} (rc={rc})"
            elif rc > 0:
                exit_desc = f"exited with error (rc={rc})"
            else:
                exit_desc = "exited cleanly but produced no output"
            stderr_tail = (result.stderr or "").strip().splitlines()
            stderr_last = stderr_tail[-1][:140] if stderr_tail else ""
            if stderr_last:
                exit_desc += f": {stderr_last}"
            raise RuntimeError(f"NanoShaper {exit_desc}")

        verts, faces = _parse_off(off_file)
        return verts, faces
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def get_surface(
    pdb_path="../../data/example_files/4kt3.pdb",
    out_ply_path=None,
    face_reduction_rate=1.0,
    min_vert_number=140,
    max_vert_number=100000,
    use_pymesh=True,
    surface_method="msms",
    alpha_value=0.1,
    edtsurf_grid_scale=0.5,
):
    if surface_method == "msms":
        verts, faces = pdb_to_surf_with_min(pdb_path, min_number=min_vert_number)
    elif surface_method == "alpha_complex":
        verts, faces = pdb_to_alpha_complex(pdb_path, alpha_value=alpha_value)
    elif surface_method == "edtsurf":
        verts, faces = pdb_to_edtsurf(pdb_path, grid_scale=edtsurf_grid_scale)
    elif surface_method == "nanoshaper":
        verts, faces = pdb_to_nanoshaper(pdb_path)
    else:
        raise ValueError(f"Unknown surface method: {surface_method}")

    verts, faces, drop_ratio, _ = mesh_simplification(
        verts=verts,
        faces=faces,
        out_ply=out_ply_path,
        face_reduction_rate=face_reduction_rate,
        min_vert_number=min_vert_number,
        max_vert_number=max_vert_number,
        use_pymesh=use_pymesh,
        surface_method=surface_method,
    )
    return verts, faces


def read_vertices_and_triangles(ply_file):
    """Read a .ply into (verts float32, faces int32)."""
    mesh = o3d.io.read_triangle_mesh(filename=ply_file)
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.triangles, dtype=np.int32)
    return vertices, faces


def add_normal_noise(verts, faces, sigma=0.3, normals=None, clip_sigma=3.0, seed=None):
    """
    Displace vertices along their normals with Gaussian noise.

    This is the recommended noise type for protein surfaces as it:
    - Preserves surface topology better than isotropic noise
    - Mimics physical uncertainty in atomic radii
    - Maintains local shape features (valleys stay valleys, ridges stay ridges)

    Args:
        verts: (N, 3) array of vertex positions
        faces: (M, 3) array of face indices
        sigma: Standard deviation of displacement in Angstroms (default: 0.3)
               Recommended values: 0.1-0.3 (conservative), 0.3-0.5 (moderate), 0.5-1.0 (aggressive)
        normals: (N, 3) array of pre-computed vertex normals (auto-computed if None)
        clip_sigma: Clip noise to ±clip_sigma*sigma to prevent extreme outliers (None to disable)
        seed: Random seed for reproducibility (useful for creating fixed augmented views)

    Returns:
        verts_noisy: (N, 3) array of displaced vertex positions
    """
    rng = np.random.default_rng(seed)

    if normals is None:
        from alphasurf.protein.create_operators import vertex_normals

        # Wire-only vertices belong to no triangle, so they get a zero normal
        # and stay in place, as the operators treat them.
        no_face = np.ones(len(verts), dtype=bool)
        no_face[faces.ravel()] = False
        normals = vertex_normals(verts, faces, wire_mask=no_face)

    noise = rng.standard_normal((len(verts), 1)) * sigma

    if clip_sigma is not None:
        noise = np.clip(noise, -clip_sigma * sigma, clip_sigma * sigma)

    verts_noisy = verts + normals * noise

    return verts_noisy.astype(np.float32)


if __name__ == "__main__":
    verts, faces = get_surface(
        pdb_path="../../data/example_files/4kt3.pdb",
        out_ply_path="../../data/example_files/example_mesh_msms.ply",
        min_vert_number=140,
        use_pymesh=False,
        face_reduction_rate=0.1,
        surface_method="msms",
    )
