"""
Spectral operators for meshes: cotan Laplacian, mass matrix, eigenbasis,
tangent frames and gradient matrices, plus the PoissonNet operator set.
"""

import os
import os.path
import sys

import numpy as np
import potpourri3d as pp3d
import scipy
import scipy.sparse.linalg as sla
import scipy.spatial
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

script_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(script_dir, "..", ".."))

import alphasurf.utils.torch_utils as diff_utils  # noqa: E402


class TriMesh(object):
    def __init__(self, verts, faces):
        self.verts = verts
        self.faces = faces
        self.stiffness = None
        self.eigen_vals = None
        self.eigen_vecs = None
        self.mass = None

    def LB_decomposition(self, k=None):
        self.stiffness = self.compute_stiffness_matrix()
        self.mass = self.compute_fem_mass_matrix()
        # Laplace-Beltrami basis; eigenvectors are stored column-wise.
        self.eigen_vals, self.eigen_vecs = eigsh(
            A=self.stiffness, k=k, M=self.mass, sigma=-0.01
        )
        self.eigen_vals[0] = 0

    def compute_stiffness_matrix(self):
        verts = self.verts
        faces = self.faces
        v1 = verts[faces[:, 0]]
        v2 = verts[faces[:, 1]]
        v3 = verts[faces[:, 2]]

        e1 = v3 - v2
        e2 = v1 - v3
        e3 = v2 - v1

        # compute cosine alpha/beta
        L1 = np.linalg.norm(e1, axis=1)
        L2 = np.linalg.norm(e2, axis=1)
        L3 = np.linalg.norm(e3, axis=1)
        cos1 = np.einsum("ij,ij->i", -e2, e3) / (L2 * L3)
        cos2 = np.einsum("ij,ij->i", e1, -e3) / (L1 * L3)
        cos3 = np.einsum("ij,ij->i", -e1, e2) / (L1 * L2)

        # cot(arccos(x)) = x/sqrt(1-x^2)
        I = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])  # noqa: E741
        J = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
        S = np.concatenate([cos3, cos1, cos2])
        S = 0.5 * S / np.sqrt(1 - S**2)

        In = np.concatenate([I, J, I, J])
        Jn = np.concatenate([J, I, I, J])
        Sn = np.concatenate([-S, -S, S, S])

        N = verts.shape[0]
        stiffness = coo_matrix((Sn, (In, Jn)), shape=(N, N)).tocsc()
        return stiffness

    def compute_fem_mass_matrix(self):
        verts = self.verts
        faces = self.faces
        v1 = verts[faces[:, 0]]
        v2 = verts[faces[:, 1]]
        v3 = verts[faces[:, 2]]
        face_areas = 0.5 * np.linalg.norm(np.cross(v2 - v1, v3 - v1), axis=1)

        I = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])  # noqa: E741
        J = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
        S = np.concatenate([face_areas, face_areas, face_areas])

        In = np.concatenate([I, J, I])
        Jn = np.concatenate([J, I, I])
        Sn = 1.0 / 12.0 * np.concatenate([S, S, 2 * S])

        N = verts.shape[0]
        mass = coo_matrix((Sn, (In, Jn)), shape=(N, N)).tocsc()
        return mass


def fem_decomp(verts, faces, max_eigen_val=5, k=128):
    trimesh = TriMesh(verts=verts, faces=faces.astype(int))

    trimesh.LB_decomposition(k=k)  # scipy eigsh must have k < N
    eigen_vals = trimesh.eigen_vals
    eigen_vecs = trimesh.eigen_vecs

    eigen_vals = eigen_vals.astype(np.float32)
    eigen_vecs = eigen_vecs.astype(np.float32)
    mass = trimesh.mass.astype(np.float32)
    return eigen_vals, eigen_vecs, mass


def normalize(x, divide_eps=1e-6):
    """
    Scale an array of vectors to unit length along the last dimension.
    Given (..., d), returns (..., d).
    """
    if len(x.shape) == 1:
        raise ValueError(
            f"called normalize() on single vector of dim {x.shape} are you sure?"
        )
    return x / (np.linalg.norm(x, axis=len(x.shape) - 1) + divide_eps)[..., None]


def dot(vec_A, vec_B):
    return np.sum(vec_A * vec_B, axis=-1)


def project_to_tangent(vecs, unit_normals):
    # Given (..., 3) vectors and normals, projects out any components of vecs
    # which lies in the direction of normals. Normals are assumed to be unit.
    dots = dot(vecs, unit_normals)
    return vecs - unit_normals * dots[..., None]


def face_normals(verts, faces, normalized=True):
    coords = verts[faces]
    vec_A = coords[:, 1, :] - coords[:, 0, :]
    vec_B = coords[:, 2, :] - coords[:, 0, :]
    raw_normal = np.cross(vec_A, vec_B)
    if normalized:
        return normalize(raw_normal)
    return raw_normal


def mesh_vertex_normals(verts, faces):
    # normalized=False leads to mesh vertex normals that are area-weighted
    face_n = face_normals(verts, faces, normalized=False)
    vertex_normals = np.zeros_like(verts)
    for i in range(3):
        np.add.at(vertex_normals, faces[:, i], face_n)
    norm = np.linalg.norm(vertex_normals, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore"):
        vertex_normals = vertex_normals / norm
    return vertex_normals


def vertex_normals(verts, faces, permissive=False, use_igl=False, name="",
                   wire_mask=None):
    if use_igl:
        import igl

        return igl.per_vertex_normals(verts, faces)

    normals = mesh_vertex_normals(verts, faces)

    # A vertex carried only by a wire has no incident triangle, so it has no
    # normal to compute. Zero it before the diagnosis below, which would
    # otherwise see a NaN it cannot repair from face normals.
    if wire_mask is not None:
        normals[wire_mask] = 0.0

    # if any are NaN, diagnose and attempt fix
    bad_normals_mask = np.isnan(normals).any(axis=1, keepdims=True)
    bad_normals = bad_normals_mask.any()
    if bad_normals:
        # Accumulate face normals per vertex (area-weighted)
        face_n = face_normals(verts, faces, normalized=False)
        raw_vn = np.zeros_like(verts)
        for i in range(3):
            np.add.at(raw_vn, faces[:, i], face_n)
        raw_vn_norms = np.linalg.norm(raw_vn, axis=1)

        # Fix: cancellation
        cancel_mask = raw_vn_norms < 1e-10
        bad_flat = np.isnan(normals).any(axis=1)
        fix_mask = cancel_mask & bad_flat
        unfixable = (~cancel_mask) & bad_flat
        if unfixable.any():
            uidxs = np.where(unfixable)[0]
            print(
                f"[NORMALS]{name} {len(uidxs)} unfixable normals out of {bad_flat.sum()} total NaN"
            )
            for idx in uidxs[:5]:
                face_of_vert = np.where((faces == idx).any(axis=1))[0]
                print(
                    f"  vert {idx}: coord={verts[idx]} accum={raw_vn[idx]} norm={raw_vn_norms[idx]:.2e} adj_faces={len(face_of_vert)}"
                )
            raise ValueError(f"Unfixable normals for {len(uidxs)} vertices{name}")
        if fix_mask.any():
            flat_verts = faces.ravel()
            flat_normals = np.repeat(
                face_n / np.linalg.norm(face_n, axis=-1, keepdims=True).clip(min=1e-12),
                3,
                axis=0,
            )
            mask = fix_mask[flat_verts]
            normals[flat_verts[mask]] = flat_normals[mask]
            bad_normals_mask = np.isnan(normals).any(axis=1, keepdims=True)
            bad_normals = bad_normals_mask.any()
        if bad_normals:
            if not permissive:
                raise ValueError("Issue with some normals")

            bbox = np.amax(verts, axis=0) - np.amin(verts, axis=0)
            scale = np.linalg.norm(bbox) * 1e-4
            wiggle = (np.random.RandomState(seed=777).rand(*verts.shape) - 0.5) * scale
            wiggle_verts = verts + bad_normals_mask * wiggle
            normals = mesh_vertex_normals(wiggle_verts, faces)

    # if still NaN assign random normals (probably means unreferenced verts in mesh)
    bad_normals_mask = np.isnan(normals).any(axis=1)
    if bad_normals_mask.any():
        normals[bad_normals_mask, :] = (
            np.random.RandomState(seed=777).rand(*verts.shape) - 0.5
        )[bad_normals_mask, :]
        normals = normals / np.linalg.norm(normals, axis=-1)[:, np.newaxis]
    if np.any(np.isnan(normals)):
        raise ValueError("NaN normals :(")
    return normals


def build_tangent_frames(verts, faces, normals=None):
    """
    Build a per-vertex orthonormal frame (basisX, basisY, normal) approximating
    the local tangent plane. Returns (V, 3, 3).
    """
    V = verts.shape[0]
    dtype = verts.dtype

    if normals is None:
        vert_normals = vertex_normals(verts, faces)  # (V,3)
    else:
        vert_normals = normals

    # = find an orthogonal basis
    basis_cand1 = np.tile(np.array([1, 0, 0]).astype(dtype=dtype)[None, :], (V, 1))
    basis_cand2 = np.tile(np.array([0, 1, 0]).astype(dtype=dtype)[None, :], (V, 1))
    basis_1_far = np.abs(dot(vert_normals, basis_cand1)) < 0.9
    basisX = np.where(basis_1_far[:, None], basis_cand1, basis_cand2)
    basisX = project_to_tangent(basisX, vert_normals)
    basisX = normalize(basisX)
    basisY = np.cross(vert_normals, basisX)
    frames = np.stack((basisX, basisY, vert_normals), axis=-2)
    if np.any(np.isnan(frames)):
        raise ValueError("NaN coordinate frame! Must be very degenerate")
    return frames


def edge_tangent_vectors(verts, frames, edges):
    """
    Express each edge vector in the (basisX, basisY) frame of its tail vertex.
    Returns (E, 2).
    """
    edge_vecs = verts[edges[1, :], :] - verts[edges[0, :], :]
    basisX = frames[edges[0, :], 0, :]
    basisY = frames[edges[0, :], 1, :]
    compX = dot(edge_vecs, basisX)
    compY = dot(edge_vecs, basisY)
    edge_tangent = np.stack((compX, compY), axis=-1)
    return edge_tangent


def build_grad(verts, edges, edge_tangent_vectors):
    """
    Build a (V, V) complex sparse matrix grad operator. Given real inputs at vertices, produces a complex (vector value)
     at vertices giving the gradient.
    All values pointwise.
    - edges: (2, E)
    """
    # TODO find a way to do this in pure numpy?

    # Build outgoing neighbor lists
    N = verts.shape[0]
    vert_edge_outgoing = [[] for i in range(N)]
    for iE in range(edges.shape[1]):
        tail_ind = edges[0, iE]
        tip_ind = edges[1, iE]
        if tip_ind != tail_ind:
            vert_edge_outgoing[tail_ind].append(iE)

    # Build local inversion matrix for each vertex
    row_inds = []
    col_inds = []
    data_vals = []
    eps_reg = 1e-5
    for iV in range(N):
        n_neigh = len(vert_edge_outgoing[iV])

        lhs_mat = np.zeros((n_neigh, 2))
        rhs_mat = np.zeros((n_neigh, n_neigh + 1))
        ind_lookup = [iV]
        for i_neigh in range(n_neigh):
            iE = vert_edge_outgoing[iV][i_neigh]
            jV = edges[1, iE]
            ind_lookup.append(jV)

            edge_vec = edge_tangent_vectors[iE][:]
            w_e = 1.0

            lhs_mat[i_neigh][:] = w_e * edge_vec
            rhs_mat[i_neigh][0] = w_e * (-1)
            rhs_mat[i_neigh][i_neigh + 1] = w_e * 1

        lhs_T = lhs_mat.T
        lhs_inv = np.linalg.inv(lhs_T @ lhs_mat + eps_reg * np.identity(2)) @ lhs_T

        sol_mat = lhs_inv @ rhs_mat
        sol_coefs = (sol_mat[0, :] + 1j * sol_mat[1, :]).T

        for i_neigh in range(n_neigh + 1):
            i_glob = ind_lookup[i_neigh]

            row_inds.append(iV)
            col_inds.append(i_glob)
            data_vals.append(sol_coefs[i_neigh])

    row_inds = np.array(row_inds, dtype=np.int32)
    col_inds = np.array(col_inds, dtype=np.int32)
    data_vals = np.array(data_vals)

    mat = scipy.sparse.coo_matrix(
        (data_vals, (row_inds, col_inds)), shape=(N, N)
    ).tocsc()

    return mat


def compute_operators(
    verts,
    faces,
    k_eig=128,
    normals=None,
    use_fem_decomp=False,
    wire_edges=None,
    wire_widths=None,
):
    """
    Builds spectral operators for a mesh/point cloud. Constructs mass matrix, eigenvalues/vectors for Laplacian, and gradient matrix.
    See get_operators() for a similar routine that wraps this one with a layer of caching.
    Torch in / torch out.
    Arguments:
      - vertices: (V,3) vertex positions
      - faces: (F,3) list of triangular faces. If empty, assumed to be a point cloud.
      - k_eig: number of eigenvectors to use
    Returns:
      - frames: (V,3,3) X/Y/Z coordinate frame at each vertex. Z coordinate is normal (e.g. [:,2,:] for normals)
      - massvec: (V) real diagonal of lumped mass matrix
      - L: (VxV) real sparse matrix of (weak) Laplacian
      - evals: (k) list of eigenvalues of the Laplacian
      - evecs: (V,k) list of eigenvectors of the Laplacian
      - gradX: (VxV) sparse matrix which gives X-component of gradient in the local basis at the vertex
      - gradY: same as gradX but for Y-component of gradient
    PyTorch doesn't seem to like complex sparse matrices, so we store the "real" and "imaginary" (aka X and Y) gradient matrices separately,
    rather than as one complex sparse matrix.
    Note: for a generalized eigenvalue problem, the mass matrix matters! The eigenvectors are only orthonormal with respect to the mass matrix,
    like v^H M v, so the mass (given as the diagonal vector massvec) needs to be used in projections, etc.
    """
    massvec, L, evals, evecs = laplacian_eigenbasis(
        verts,
        faces,
        k_eig,
        use_fem_decomp,
        wire_edges=wire_edges,
        wire_widths=wire_widths,
    )

    # Read off neighbors & rotations from the Laplacian
    L_coo = L.tocoo()
    inds_row = L_coo.row
    inds_col = L_coo.col

    # For meshes, we use the same edges as were used to build the Laplacian.
    frames = build_tangent_frames(verts, faces, normals=normals)
    edges = np.stack((inds_row, inds_col), axis=0)
    edge_vecs = edge_tangent_vectors(verts, frames, edges)
    grad_mat = build_grad(verts, edges, edge_vecs)

    # Split complex gradient in to two real sparse mats (torch doesn't like complex sparse matrices)
    gradX = np.real(grad_mat).astype(np.float32)
    gradY = np.imag(grad_mat).astype(np.float32)
    return frames, massvec, L, evals, evecs, gradX, gradY


def wire_triangles(verts, faces, wire_edges, wire_widths=None, height="rho"):
    """Replace each wire edge (a, b) with an isosceles triangle (a, b, apex).

    The apex sits `height` angstrom over the wire midpoint along a unit vector
    orthogonal to the wire: neck radius rho = width / (2*pi) for "rho" (default),
    2 * width for "2w", or a fixed float height. Returns (tri_verts, tri_faces)
    with N + E_kept vertices and F + E_kept faces.
    """
    verts_arr = np.asarray(verts)
    faces_arr = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
    if wire_edges is None:
        return verts_arr, faces_arr

    edges = np.asarray(wire_edges, dtype=np.int64).reshape(-1, 2)
    if len(edges) == 0:
        return verts_arr, faces_arr

    a = verts_arr[edges[:, 0]].astype(np.float64)
    b = verts_arr[edges[:, 1]].astype(np.float64)
    d = b - a
    lengths = np.linalg.norm(d, axis=1)
    keep = lengths > 1e-10
    if not keep.any():
        return verts_arr, faces_arr

    edges = edges[keep]
    a, b, d, lengths = a[keep], b[keep], d[keep], lengths[keep]

    if height == "rho":
        if wire_widths is None:
            raise ValueError("wire_widths is required when height='rho'")
        h = np.asarray(wire_widths, dtype=np.float64)[keep] / (2.0 * np.pi)
    elif height == "2w":
        if wire_widths is None:
            raise ValueError("wire_widths is required when height='2w'")
        h = 2.0 * np.asarray(wire_widths, dtype=np.float64)[keep]
    else:
        h = np.full(len(edges), float(height), dtype=np.float64)

    # Guard against degenerate zero-height wires (e.g. barely tangent spheres).
    h = np.maximum(h, 1e-4)

    helper = np.where(
        np.abs(d[:, :1]) < 0.9 * lengths[:, None],
        [[1.0, 0.0, 0.0]],
        [[0.0, 1.0, 0.0]],
    )
    normal = np.cross(d, helper)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)

    apexes = (0.5 * (a + b) + h[:, None] * normal).astype(verts_arr.dtype)
    n_orig = len(verts_arr)
    tri_verts = np.vstack([verts_arr, apexes])
    new_faces = np.stack(
        [edges[:, 0], edges[:, 1], n_orig + np.arange(len(edges), dtype=np.int64)],
        axis=1,
    ).astype(np.int32)
    tri_faces = np.vstack([faces_arr, new_faces]) if len(faces_arr) > 0 else new_faces
    return tri_verts, tri_faces


def wire_laplacian_block(verts, wire_edges, wire_widths=None, scale_mass=True):
    """Stiffness and lumped mass of the 1-dimensional stratum.

    A wire edge carries no triangle, so it has no cotangent weight. Its P1
    finite-element stiffness on a segment of length l is (1/l)[[1,-1],[-1,1]],
    the 1D analogue of the cotan weight, and its lumped mass is l/2 at each
    endpoint. Assembling both into the mesh operators makes heat flow along
    necks that the 2-skeleton alone leaves disconnected.

    With wire_widths, each wire stands for a strip of surface as wide as the neck
    it carries: its stiffness becomes width/l, dimensionless like a cotan weight,
    and with scale_mass its mass width*l/2 at each endpoint, an area.

    Returns (L_wire, mass_wire) with L_wire symmetric positive semi-definite.
    """
    edges = np.asarray(wire_edges, dtype=np.int64).reshape(-1, 2)
    n_verts = verts.shape[0]
    lengths = np.linalg.norm(verts[edges[:, 0]] - verts[edges[:, 1]], axis=1)
    if wire_widths is None:
        widths = np.ones(len(edges))
    else:
        widths = np.asarray(wire_widths, dtype=np.float64)

    # A zero-length wire would give an infinite weight; duplicated atom centres
    # are the only way to produce one and they carry no connectivity.
    keep = lengths > 1e-10
    edges, lengths, widths = edges[keep], lengths[keep], widths[keep]

    mass_wire = np.zeros(n_verts)
    if len(edges) == 0:
        return scipy.sparse.csc_matrix((n_verts, n_verts)), mass_wire

    w = widths / lengths
    i, j = edges[:, 0], edges[:, 1]
    rows = np.concatenate([i, j, i, j])
    cols = np.concatenate([i, j, j, i])
    vals = np.concatenate([w, w, -w, -w])
    L_wire = scipy.sparse.coo_matrix(
        (vals, (rows, cols)), shape=(n_verts, n_verts)
    ).tocsc()

    half_mass = (widths if scale_mass else 1.0) * lengths / 2
    np.add.at(mass_wire, i, half_mass)
    np.add.at(mass_wire, j, half_mass)
    return L_wire, mass_wire


def laplacian_eigenbasis(
    verts,
    faces,
    k_eig=128,
    use_fem_decomp=False,
    wire_edges=None,
    wire_widths=None,
    scale_wire_mass=True,
):
    """Cotan Laplacian, lumped mass and Laplacian eigenpairs of a mesh.

    When wire_edges is given, the mixed-dimensional operator of the surface
    plus its 1-dimensional stratum is used instead of the pure cotan one;
    wire_widths and scale_wire_mass are passed to wire_laplacian_block.

    Returns (massvec, L, evals, evecs) as used by compute_operators.
    """
    eps = 1e-8

    # Clamp k_eig for small meshes (eigsh requires k < n_verts)
    n_verts = verts.shape[0]
    k_eig = min(k_eig, int((n_verts - 1) / 3))
    if k_eig < 1:
        raise ValueError(
            f"Mesh too small: {n_verts}, need at least {k_eig} eigenvectors"
        )
    L = pp3d.cotan_laplacian(verts, faces, denom_eps=1e-10)

    if np.isnan(L.data).any():
        raise RuntimeError("NaN Laplace matrix")

    # Make L csc just out of coherence with the rest; arrays are the same since L is symmetric
    L = L.tocsc()

    mass_wire = None
    if wire_edges is not None and len(wire_edges) > 0:
        L_wire, mass_wire = wire_laplacian_block(
            verts, wire_edges, wire_widths, scale_wire_mass
        )
        L = (L + L_wire).tocsc()

    if not use_fem_decomp:
        massvec = pp3d.vertex_areas(verts, faces)
        if mass_wire is not None:
            massvec = massvec + mass_wire
        massvec += eps * np.mean(massvec)
        if np.isnan(massvec).any():
            raise RuntimeError("NaN mass matrix")
        massvec = scipy.sparse.diags(massvec)
        M_mat = massvec

        L_eigsh = (L + scipy.sparse.identity(L.shape[0]) * eps).tocsc()
        eigs_sigma = eps

        failcount = 0
        while True:
            try:
                evals, evecs = sla.eigsh(L_eigsh, k=k_eig, M=M_mat, sigma=eigs_sigma)

                # Clip off any eigenvalues that end up slightly negative due to numerical weirdness
                evals = np.clip(evals, a_min=0.0, a_max=float("inf"))
                break
            except Exception as e:
                print(e)
                if failcount > 3:
                    raise ValueError("failed to compute eigendecomp")
                failcount += 1
                print("--- decomp failed; adding eps ===> count: " + str(failcount))
                L_eigsh = L_eigsh + scipy.sparse.identity(L.shape[0]) * (
                    eps * 10**failcount
                )
    else:
        evals, evecs, massvec = fem_decomp(verts=verts, faces=faces)

    evals = evals.astype(np.float32)
    evecs = evecs.astype(np.float32)
    if scipy.sparse.issparse(massvec):
        massvec = massvec.tocsc().astype(np.float32)
    else:
        # It's a numpy array (diagonal elements)
        massvec = massvec.astype(np.float32)
    return massvec, L, evals, evecs


def get_operators(
    npz_path,
    verts,
    faces,
    k_eig=128,
    normals=None,
    recompute=False,
    use_fem_decomp=False,
):
    """
    Compute the operators of a mesh and cache them at `npz_path`. Does nothing
    if that file already exists, unless `recompute` is set.
    """
    if not os.path.exists(npz_path) or recompute:
        frames, mass, L, evals, evecs, gradX, gradY = compute_operators(
            verts,
            faces,
            k_eig,
            normals=normals,
            use_fem_decomp=use_fem_decomp,
        )

        np.savez(
            npz_path,
            verts=verts,
            faces=faces,
            k_eig=k_eig,
            mass_data=mass.data,
            mass_indices=mass.indices,
            mass_indptr=mass.indptr,
            mass_shape=mass.shape,
            L_data=L.data,
            L_indices=L.indices,
            L_indptr=L.indptr,
            L_shape=L.shape,
            evals=evals,
            evecs=evecs,
            gradX_data=gradX.data,
            gradX_indices=gradX.indices,
            gradX_indptr=gradX.indptr,
            gradX_shape=gradX.shape,
            gradY_data=gradY.data,
            gradY_indices=gradY.indices,
            gradY_indptr=gradY.indptr,
            gradY_shape=gradY.shape,
        )


def compute_poisson_operators(verts, faces, high_precision=True):
    """
    Builds PoissonNet operators for a mesh using torch_mesh_ops CUDA kernels.
    Numpy in / torch out.
    Arguments:
      - verts: (V,3) vertex positions (numpy or torch)
      - faces: (F,3) face indices (numpy or torch)
      - high_precision: use float64 intermediates for operator construction
    Returns:
      - poisson_vert_mass: (1, V) lumped vertex masses
      - poisson_L: sparse COO Laplacian tensor (picklable, for deferred solver construction)
      - poisson_G: (1, 2F, V) intrinsic gradient operator
      - poisson_M: (1, 2F) interleaved face areas
    """
    import torch_mesh_ops as TMO

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    operator_dtype = torch.float64 if high_precision else torch.float32
    V = torch.as_tensor(verts, dtype=operator_dtype).to(device)
    F = torch.as_tensor(faces, dtype=torch.long).to(device)
    V = V.unsqueeze(0).contiguous()
    F = F.unsqueeze(0).contiguous()

    vert_mass = TMO.vertex_mass_batched(V, F, 1e-8).float()
    face_areas = TMO.face_areas_batched(V, F).float()
    edge_lengths = TMO.edge_lengths_batched(V, F)
    G = TMO.intrinsic_gradient_batched(edge_lengths, F).float()
    M = torch.repeat_interleave(face_areas, 2, dim=-1)

    L = TMO.cotangent_laplacian_batched(V, F, 1e-10).float()
    L = L[0].cpu().coalesce()

    return vert_mass.cpu(), L, G.cpu(), M.cpu()


def build_poisson_solver(L, device=None):
    """Reconstruct CholeskySolverF from a sparse COO Laplacian."""
    import cholespy

    if device is not None:
        L = L.to(device)
    nV = L.shape[-1]
    eps = 1e-6

    # Cotangent Laplacians have a constant nullspace.
    sparse_eps_diag = torch.sparse.spdiags(
        eps * torch.ones(nV, dtype=L.dtype),
        torch.zeros(1, dtype=torch.long),
        (nV, nV),
    ).to(L.device)
    L = (L + sparse_eps_diag).coalesce()

    for _ in range(5):
        L = L.coalesce()
        try:
            return cholespy.CholeskySolverF(
                n_rows=L.shape[-1],
                ii=L.indices()[0],
                jj=L.indices()[1],
                x=L.values(),
                type=cholespy.MatrixType.COO,
            )
        except Exception:
            eps *= 10.0
            sparse_eps_diag = torch.sparse.spdiags(
                eps * torch.ones(nV, dtype=L.dtype),
                torch.zeros(1, dtype=torch.long),
                (nV, nV),
            ).to(L.device)
            L = (L + sparse_eps_diag).coalesce()
    raise RuntimeError("Failed to create Cholesky solver")


def load_operators(npz_file):
    """
    Read back a cache written by get_operators.
    Returns (mass, L, evals, evecs, vnormals, gradX, gradY).
    """
    if not isinstance(npz_file, np.lib.npyio.NpzFile):
        npz_file = np.load(npz_file, allow_pickle=True)
    mass = diff_utils.read_sp_mat(npz_file, "mass")
    L = diff_utils.read_sp_mat(npz_file, "L")
    evals = npz_file["evals"]
    evecs = npz_file["evecs"]
    vnormals = npz_file["vnormals"] if "vnormals" in npz_file else None
    gradX = diff_utils.read_sp_mat(npz_file, "gradX")
    gradY = diff_utils.read_sp_mat(npz_file, "gradY")
    return mass, L, evals, evecs, vnormals, gradX, gradY


if __name__ == "__main__":
    import open3d as o3d

    ply_file = "../../data/example_files/example_mesh.ply"
    mesh = o3d.io.read_triangle_mesh(filename=ply_file)
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.triangles, dtype=np.int32)

    operator_file = "../../data/example_files/example_operator.npz"
    get_operators(
        operator_file, vertices, faces, k_eig=128, recompute=True, use_fem_decomp=True
    )
    operators = load_operators(operator_file)
