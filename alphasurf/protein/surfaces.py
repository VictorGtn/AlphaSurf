import os
import sys

import igl
import numpy as np
import torch
from cpp_curvature.curvature_ext import principal_curvature as _principal_curvature
from torch_geometric.data import Batch, Data
from torch_sparse import SparseTensor

if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.realpath(__file__))
    sys.path.append(os.path.join(script_dir, "..", ".."))

import alphasurf.utils.torch_utils as diff_utils
from alphasurf.protein.features import Features, FeaturesHolder
from alphasurf.protein.patch_cells import patch_cell_complex
from alphasurf.protein.patch_operators import build_patch_operators, induced_patch_subgraph
from alphasurf.utils.python_utils import makedirs_path


def triangulation_edges(faces, wire_edges=None):
    """The mesh 1-ring as a symmetric edge_index, for `SurfaceGVPBlock`.

    Named `edge_index` on the surface so PyG offsets it per protein at collate;
    `faces` carries no such offset, so a batch cannot derive this itself. Wires
    join vertices the 2-skeleton leaves unconnected, so they belong in the edge
    set whenever the surface carries them.
    """
    faces = np.asarray(faces)
    pairs = np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0
    )
    if wire_edges is not None and len(wire_edges) > 0:
        pairs = np.concatenate([pairs, np.asarray(wire_edges)], axis=0)
    both = np.concatenate([pairs, pairs[:, ::-1]], axis=0)
    both = np.unique(both, axis=0)
    return torch.from_numpy(both.T.astype(np.int64))


def compute_HKS(evecs, evals, num_t, t_min=0.1, t_max=1000, scale=1000):
    evals = evals.flatten()
    assert evals[1] > 0
    assert np.min(evals) > -1e-6
    assert np.array_equal(evals, sorted(evals))

    t_list = np.geomspace(t_min, t_max, num_t, dtype=np.float32)
    phase = np.exp(-np.outer(t_list, evals[1:]))
    wphi = phase[:, None, :] * evecs[None, :, 1:]
    hks = np.einsum("tnk,nk->nt", wphi, evecs[:, 1:]) * scale
    heat_trace = np.sum(phase, axis=1)
    hks /= heat_trace
    return hks


def get_geom_feats(
    verts, faces, evecs, evals, vnormals, num_signatures=16, wire_mask=None
):
    if len(faces) == 0 or len(verts) == 0:
        return None

    try:
        _, _, k1, k2 = _principal_curvature(verts, faces, normals=vnormals)
    except Exception:
        return None
    gauss_curvs = (k1 * k2).reshape(-1, 1)
    mean_curvs = (0.5 * (k1 + k2)).reshape(-1, 1)

    # A vertex with no incident triangle leaves k1 == k2 == 0, making the shape
    # index 0/0. An umbilic point with k1 == k2 != 0 is a different case: the
    # ratio diverges and the shape index is legitimately +-1, so only the fully
    # degenerate one is forced to zero.
    denom = k1 - k2
    degenerate = denom == 0
    si = np.zeros_like(k1)
    np.divide(k1 + k2, denom, out=si, where=~degenerate)
    si = np.arctan(si) * (2 / np.pi)
    si[degenerate & (k1 > 0)] = 1.0
    si[degenerate & (k1 < 0)] = -1.0
    si = si.reshape(-1, 1)

    if evecs is None:
        # Without the eigenbasis the signature is undefined; its columns stay so
        # that the feature width does not depend on whether operators were built.
        hks = np.zeros((len(verts), num_signatures), dtype=gauss_curvs.dtype)
    else:
        hks = compute_HKS(evecs, evals, num_signatures)
    geom_feats = np.concatenate([gauss_curvs, mean_curvs, si, hks, vnormals], axis=-1)
    if wire_mask is not None:
        # HKS stays: it comes from the mixed-dimensional Laplacian and is the one
        # geometric signal that is meaningful along a wire.
        geom_feats[wire_mask, :3] = 0.0
        geom_feats[wire_mask, 3 + num_signatures :] = 0.0
    return geom_feats


class SurfaceObject(Data, FeaturesHolder):
    def __init__(
        self,
        features=None,
        verts=None,
        faces=None,
        mass=None,
        L=None,
        evals=None,
        evecs=None,
        gradX=None,
        gradY=None,
        vnormals=None,
        poisson_vert_mass=None,
        poisson_L=None,
        poisson_G=None,
        poisson_M=None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.verts = verts
        self.n_verts = len(self.verts) if verts is not None else 0
        self.faces = faces

        self.mass = mass
        self.L = L
        self.evals = evals
        self.evecs = evecs
        self.gradX = gradX
        self.gradY = gradY
        self.k_eig = len(evals) if evals is not None else 0
        self.set_vnormals(vnormals)

        self.poisson_vert_mass = poisson_vert_mass
        self.poisson_L = poisson_L
        self.poisson_G = poisson_G
        self.poisson_M = poisson_M

        if features is None:
            self.features = Features(num_nodes=self.n_verts)
        else:
            self.features = features

    def set_vnormals(self, vnormals=None, weighting="uniform", force=False):
        # Case 1: Directly set vnormals from the argument
        if vnormals is not None:
            self.vnormals = vnormals
            return

        # Case 2: Decide whether to compute/recompute normals
        # We compute if `force` is True, or if vnormals don't exist yet.
        should_compute = force or not (
            "vnormals" in self.keys() and self.vnormals is not None
        )

        if should_compute and "verts" in self.keys() and self.verts is not None:
            # Define weighting schemes
            weighting_map = {
                "uniform": igl.PER_VERTEX_NORMALS_WEIGHTING_TYPE_UNIFORM,
                "area": igl.PER_VERTEX_NORMALS_WEIGHTING_TYPE_AREA,
                "angle": igl.PER_VERTEX_NORMALS_WEIGHTING_TYPE_ANGLE,
            }
            if weighting not in weighting_map:
                raise ValueError(
                    f"Unknown weighting type: {weighting}. Available options are {list(weighting_map.keys())}"
                )

            # Compute normals with the specified weighting
            computed_vnormals = igl.per_vertex_normals(
                diff_utils.toNP(self.verts),
                diff_utils.toNP(self.faces),
                weighting_map[weighting],
            )

            # Assign the computed normals, converting to torch tensor if necessary
            self.vnormals = (
                computed_vnormals
                if isinstance(self.verts, np.ndarray)
                else diff_utils.safe_to_torch(computed_vnormals)
            )

        # Case 3: Cannot compute (e.g., no verts), and not already present
        elif "vnormals" not in self.keys() or self.vnormals is None:
            self.vnormals = None

    def from_numpy(self, device="cpu"):
        # A surface built without operators drops those keys entirely, PyG
        # deleting any attribute set to None.
        for attr_name in ["verts", "faces", "evals", "evecs", "vnormals"]:
            attr_value = getattr(self, attr_name, None)
            if attr_value is None:
                continue
            setattr(
                self, attr_name, diff_utils.safe_to_torch(attr_value).to(device=device)
            )

        for attr_name in ["L", "mass", "gradX", "gradY"]:
            attr_value = getattr(self, attr_name, None)
            if attr_value is None:
                continue
            setattr(
                self,
                attr_name,
                diff_utils.sparse_np_to_pyg(attr_value).to(device=device),
            )
        return self

    def numpy(self):
        for attr_name in ["verts", "faces", "evals", "evecs", "vnormals"]:
            attr_value = getattr(self, attr_name, None)
            if attr_value is None:
                continue
            setattr(self, attr_name, diff_utils.toNP(attr_value))

        for attr_name in ["L", "mass", "gradX", "gradY"]:
            attr_value = getattr(self, attr_name, None)
            if attr_value is None:
                continue
            setattr(self, attr_name, diff_utils.sparse_pyg_to_np(attr_value))
        return self

    def save(self, npz_path):
        self.numpy()
        np.savez(
            npz_path,
            verts=self.verts,
            faces=self.faces,
            mass_data=self.mass.data,
            mass_indices=self.mass.indices,
            mass_indptr=self.mass.indptr,
            mass_shape=self.mass.shape,
            L_data=self.L.data,
            L_indices=self.L.indices,
            L_indptr=self.L.indptr,
            L_shape=self.L.shape,
            evals=self.evals,
            evecs=self.evecs,
            vnormals=self.vnormals,
            gradX_data=self.gradX.data,
            gradX_indices=self.gradX.indices,
            gradX_indptr=self.gradX.indptr,
            gradX_shape=self.gradX.shape,
            gradY_data=self.gradY.data,
            gradY_indices=self.gradY.indices,
            gradY_indptr=self.gradY.indptr,
            gradY_shape=self.gradY.shape,
        )

    def save_torch(self, torch_path):
        self.from_numpy()
        makedirs_path(torch_path)
        torch.save(self, open(torch_path, "wb"))

    @classmethod
    def load(cls, npz_path):
        from alphasurf.protein.create_operators import load_operators

        npz_file = np.load(npz_path, allow_pickle=True)
        verts = npz_file["verts"]
        faces = npz_file["faces"]
        mass, L, evals, evecs, vnormals, gradX, gradY = load_operators(npz_file)

        return cls(
            verts=verts,
            faces=faces,
            mass=mass,
            L=L,
            evals=evals,
            evecs=evecs,
            vnormals=vnormals,
            gradX=gradX,
            gradY=gradY,
        )

    def add_geom_feats(self):
        from alphasurf.utils.timing_stats import Timer

        self.numpy()
        with Timer("geom_feats"):
            geom_feats = get_geom_feats(
                self.verts,
                self.faces,
                getattr(self, "evecs", None),
                getattr(self, "evals", None),
                self.vnormals,
                wire_mask=getattr(self, "wire_mask", None),
            )

        if geom_feats is None:
            raise RuntimeError("Curvature calculation failed for current protein.")

        self.features.add_named_features("geom_feats", geom_feats)

    def drop_normal_feats(self):
        """Drop the normal, the last three columns of ``geom_feats``.

        Its components depend on the coordinate frame of the input structure.
        """
        geom_feats = self.features.named_features["geom_feats"]
        self.features.add_named_features("geom_feats", geom_feats[:, :-3])

    @classmethod
    def from_verts_faces(
        cls,
        verts,
        faces,
        min_vert_number=140,
        max_vert_number=100000,
        face_reduction_rate=1.0,
        use_fem_decomp=False,
        use_pymesh=False,
        out_ply_path=None,
        surface_method="msms",
        obj_name=None,
        use_igl_normals=False,
        use_poisson=False,
        poisson_high_precision=True,
        tufting=False,
        wire_edges=None,
        wire_widths=None,
        skip_operators=False,
        mesh_edges=False,
    ):
        from alphasurf.protein.create_operators import compute_operators, vertex_normals
        from alphasurf.protein.create_surface import (
            filter_components_with_wire,
            mesh_simplification,
            untuft_with_wire,
        )
        from alphasurf.utils.timing_stats import Timer

        verts = diff_utils.toNP(verts)
        faces = diff_utils.toNP(faces).astype(np.int32)
        with Timer("mesh_processing"):
            if wire_edges is None:
                verts, faces, drop_ratio, drop_ratio_vertex = mesh_simplification(
                    verts=verts,
                    faces=faces,
                    out_ply=out_ply_path,
                    face_reduction_rate=face_reduction_rate,
                    min_vert_number=min_vert_number,
                    max_vert_number=max_vert_number,
                    use_pymesh=use_pymesh,
                    surface_method=surface_method,
                    obj_name=obj_name,
                    tufting=tufting,
                )
            else:
                # Open3d reindexes vertices without exposing the permutation and
                # deletes the wire-only ones, either of which would desynchronise
                # wire_edges. The wire path keeps the index space algo2 emitted
                # and only drops small components, counting wires as links.
                if not tufting:
                    verts, faces, wire_edges, wire_widths = untuft_with_wire(
                        verts, faces, wire_edges, wire_widths
                    )
                n_before = len(verts)
                verts, faces, wire_edges, wire_widths, _ = filter_components_with_wire(
                    verts, faces, wire_edges, wire_widths
                )
                faces = faces.astype(np.int32)
                drop_ratio = 0.0
                drop_ratio_vertex = (n_before - len(verts)) / max(n_before, 1)

        # Vertices carried only by a wire have no incident triangle, so neither
        # their normal nor their curvature is defined.
        wire_mask = None
        if wire_edges is not None:
            wire_mask = np.ones(len(verts), dtype=bool)
            wire_mask[np.unique(faces)] = False

        vnormals = vertex_normals(
            verts, faces, use_igl=use_igl_normals, name=f" {obj_name}",
            wire_mask=wire_mask,
        )

        if skip_operators:
            massvec = L = evals = evecs = gradX = gradY = None
        else:
            with Timer("compute_operators"):
                frames, massvec, L, evals, evecs, gradX, gradY = compute_operators(
                    verts,
                    faces,
                    normals=vnormals,
                    use_fem_decomp=use_fem_decomp,
                    wire_edges=wire_edges,
                    wire_widths=wire_widths,
                )

        poisson_kwargs = {}
        if use_poisson:
            from alphasurf.protein.create_operators import compute_poisson_operators

            with Timer("compute_poisson_operators"):
                p_vert_mass, p_L, p_G, p_M = compute_poisson_operators(
                    verts, faces, high_precision=poisson_high_precision
                )
            poisson_kwargs = {
                "poisson_vert_mass": p_vert_mass,
                "poisson_L": p_L,
                "poisson_G": p_G,
                "poisson_M": p_M,
            }

        surface = cls(
            verts=verts,
            faces=faces,
            mass=massvec,
            L=L,
            evals=evals,
            evecs=evecs,
            gradX=gradX,
            gradY=gradY,
            vnormals=vnormals,
            **poisson_kwargs,
        )
        surface.drop_ratio = drop_ratio
        surface.drop_ratio_vertex = drop_ratio_vertex
        surface.wire_mask = wire_mask
        if mesh_edges:
            surface.edge_index = triangulation_edges(faces, wire_edges)
        return surface

    @classmethod
    def from_patch_graph(
        cls,
        patch_graph,
        k_eig=128,
        min_area=0.0,
        cells=False,
        use_shape_feats=True,
        mesh_edges=False,
    ):
        """Surface with one node per spherical patch of ``patch_graph``.

        Patches smaller than ``min_area`` are Kron-reduced out of the operators and
        dropped. The geometry features are stored as ``geom_feats`` and each node's
        parent atom in ``vert_atom_ids``; features are left unexpanded. ``cells``
        attaches the arcs and corners of ``patch_cell_complex``. Set
        ``use_shape_feats=False`` to omit the four per-patch shape descriptors
        and keep only HKS and normals. ``mesh_edges`` stores the patch adjacency,
        both directions, as ``edge_index`` for `SurfaceGVPBlock`.
        """
        operators = build_patch_operators(patch_graph, k_eig=k_eig, min_area=min_area)
        if cells:
            if patch_graph.cells is None:
                raise ValueError("cells need a patch graph exported with its arcs")
            if operators.kept_patches.size < patch_graph.num_patches:
                raise ValueError("cells need min_area=0, which keeps every patch")
            cell_complex = patch_cell_complex(patch_graph)
        fields = operators.diffusionnet_fields()
        n_patches = patch_graph.num_patches

        patch_features = None
        if use_shape_feats:
            # Curvature is constant per atom type on spherical patches, so the
            # per-patch shape is described by its extent instead.
            area = patch_graph.patch_area
            exposed_fraction = area / (4.0 * np.pi * patch_graph.patch_radius**2)
            boundary_length = np.zeros(n_patches)
            np.add.at(
                boundary_length, patch_graph.edge_index[0], patch_graph.shared_arc_length
            )
            np.add.at(
                boundary_length, patch_graph.edge_index[1], patch_graph.shared_arc_length
            )
            # Areas and boundary ratios span several orders of magnitude.
            log_area = np.log(area)
            log_boundary_area_ratio = np.log(boundary_length / area)

            # Spherical patches are convex inside; concavity lives on the arcs where
            # the normal jumps. Signed dihedral angle per arc (negative = concave),
            # averaged over a patch's arcs weighted by arc length.
            source, target = patch_graph.edge_index
            normals = patch_graph.patch_normal
            centers = patch_graph.patch_center
            cos_angle = np.clip(
                np.sum(normals[source] * normals[target], axis=1), -1.0, 1.0
            )
            angle = np.arccos(cos_angle)
            orientation = np.sum(
                (normals[target] - normals[source]) * (centers[target] - centers[source]),
                axis=1,
            )
            angle = np.where(orientation < 0.0, -angle, angle)
            both_valid = (
                patch_graph.patch_normal_valid[source]
                & patch_graph.patch_normal_valid[target]
            )
            weighted_angle = np.where(
                both_valid, angle * patch_graph.shared_arc_length, 0.0
            )
            junction_angle = np.zeros(n_patches)
            np.add.at(junction_angle, source, weighted_angle)
            np.add.at(junction_angle, target, weighted_angle)
            junction_angle /= np.maximum(boundary_length, 1e-12)

            patch_features = np.column_stack(
                (log_area, exposed_fraction, log_boundary_area_ratio, junction_angle)
            )
        kept = operators.kept_patches
        if kept.size < n_patches:
            # Features describe each patch's own extent and arcs, so they are
            # measured on the full graph before the eliminated slivers are dropped.
            kept_mask = np.zeros(n_patches, dtype=bool)
            kept_mask[kept] = True
            patch_graph = induced_patch_subgraph(patch_graph, kept_mask)
            if patch_features is not None:
                patch_features = patch_features[kept]
        normals = patch_graph.patch_normal

        # compute_HKS skips one constant mode; drop the others of a disconnected graph.
        first_mode = max(int(np.count_nonzero(operators.eigenvalues < 1e-8)) - 1, 0)
        hks = compute_HKS(
            operators.eigenvectors[:, first_mode:], operators.eigenvalues[first_mode:], 16
        )

        feat_blocks = (
            (patch_features, hks, normals)
            if patch_features is not None
            else (hks, normals)
        )
        geometry_features = np.concatenate(feat_blocks, axis=1).astype(np.float32)

        surface = cls(
            verts=patch_graph.patch_center.astype(np.float32),
            faces=np.empty((0, 3), dtype=np.int64),
            mass=fields["mass"],
            L=fields["L"],
            evals=fields["evals"],
            evecs=fields["evecs"],
            gradX=fields["gradX"],
            gradY=fields["gradY"],
            vnormals=normals.astype(np.float32),
        )
        surface.features.add_named_features("geom_feats", geometry_features)
        surface.drop_ratio = 0.0
        surface.drop_ratio_vertex = 0.0
        surface.from_numpy()

        surface.vert_atom_ids = torch.from_numpy(patch_graph.patch_atom_index).long()
        surface.patch_area = torch.from_numpy(patch_graph.patch_area.astype(np.float32))
        surface.patch_radius = torch.from_numpy(
            patch_graph.patch_radius.astype(np.float32)
        )
        surface.patch_sphere_center = torch.from_numpy(
            patch_graph.patch_sphere_center.astype(np.float32)
        )
        surface.patch_area_centroid = torch.from_numpy(
            patch_graph.patch_area_centroid.astype(np.float32)
        )
        surface.patch_normal_valid = torch.from_numpy(patch_graph.patch_normal_valid)
        surface.patch_arc_count = torch.from_numpy(
            patch_graph.arc_count.astype(np.int64)
            if patch_graph.arc_count is not None
            else np.ones(patch_graph.num_edges, dtype=np.int64)
        )
        surface.patch_edge_index = torch.from_numpy(
            patch_graph.edge_index.astype(np.int64)
        )
        if mesh_edges:
            surface.edge_index = torch.cat(
                [surface.patch_edge_index, surface.patch_edge_index.flip(0)], dim=1
            )
        surface.shared_arc_length = torch.from_numpy(
            patch_graph.shared_arc_length.astype(np.float32)
        )
        if cells:
            for key, value in cell_complex.items():
                setattr(surface, key, torch.from_numpy(value))
        return surface

    @classmethod
    def from_pdb_path(cls, pdb_path, obj_name=None, **kwargs):
        """

        :param pdb_path:
        :param kwargs: see arguments for from_verts_faces. Also accepts:
            - atom_pos: Pre-parsed atom positions (for alpha_complex method)
            - atom_radius: Pre-parsed atom radii (for alpha_complex method)
        :return:
        """

        surface_method = kwargs.pop("surface_method", "msms")
        alpha_value = kwargs.pop("alpha_value", 0.1)
        atom_pos = kwargs.pop("atom_pos", None)
        atom_radius = kwargs.pop("atom_radius", None)
        tufting = kwargs.pop("tufting", False)

        from alphasurf.utils.timing_stats import Timer

        with Timer("surface_generation"):
            if surface_method == "msms":
                from alphasurf.protein.create_surface import pdb_to_surf_with_min

                verts, faces = pdb_to_surf_with_min(pdb_path)
            elif surface_method == "alpha_complex":
                from alphasurf.protein.create_surface import pdb_to_alpha_complex

                verts, faces = pdb_to_alpha_complex(
                    pdb_path,
                    alpha_value=alpha_value,
                    atom_pos=atom_pos,
                    atom_radius=atom_radius,
                )
            else:
                raise ValueError(f"Unknown surface method: {surface_method}")
        return cls.from_verts_faces(
            verts,
            faces,
            surface_method=surface_method,
            obj_name=obj_name,
            tufting=tufting,
            **kwargs,
        )

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key in ["mass", "L", "gradX", "gradY"]:
            return (0, 1)
        else:
            return Data.__cat_dim__(None, key, value, *args, **kwargs)

    def __inc__(self, key, value, *args, **kwargs):
        # Arc and corner indices count cells, not patches.
        if key == "arc_corner_index":
            return torch.tensor([[len(self.arc_attr)], [len(self.corner_attr)]])
        if key == "arc_pair_index":
            return len(self.arc_attr)
        if key == "arc_pair_corner":
            return len(self.corner_attr)
        return super().__inc__(key, value, *args, **kwargs)


class SurfaceBatch(Batch):
    """
    This class is useful for PyG Batching

    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    @classmethod
    def batch_from_data_list(cls, data_list):
        # Pad evecs/evals to match the maximum k_eig in the batch
        # This is needed for small meshes where k_eig < default (128)
        max_k_eig = 0
        for surface in data_list:
            if hasattr(surface, "evecs") and surface.evecs is not None:
                max_k_eig = max(max_k_eig, surface.evecs.shape[1])

        for surface in data_list:
            # Pad evecs (V, k) -> (V, max_k)
            if hasattr(surface, "evecs") and surface.evecs is not None:
                k = surface.evecs.shape[1]
                if k < max_k_eig:
                    pad_size = max_k_eig - k
                    if torch.is_tensor(surface.evecs):
                        surface.evecs = torch.nn.functional.pad(
                            surface.evecs, (0, pad_size)
                        )
                    else:
                        import numpy as np

                        surface.evecs = np.pad(surface.evecs, ((0, 0), (0, pad_size)))

            # Pad evals (k,) -> (max_k,)
            if hasattr(surface, "evals") and surface.evals is not None:
                k = surface.evals.shape[0]
                if k < max_k_eig:
                    pad_size = max_k_eig - k
                    if torch.is_tensor(surface.evals):
                        surface.evals = torch.nn.functional.pad(
                            surface.evals, (0, pad_size)
                        )
                    else:
                        import numpy as np

                        surface.evals = np.pad(surface.evals, (0, pad_size))

            # Convert sparse tensors to PyG format
            # This is needed for data that was created as torch sparse tensor (instead of pyg ones),
            # since they cannot be batched
            # Note: dmasif surfaces (point clouds) don't have spectral operators like mass, L, etc.
            for key in {"L", "mass", "gradX", "gradY"}:
                if hasattr(surface, key):
                    tensor_coo = getattr(surface, key)
                    if isinstance(tensor_coo, torch.Tensor):
                        pyg_tensor = SparseTensor.from_torch_sparse_coo_tensor(
                            tensor_coo
                        )
                    else:
                        pyg_tensor = tensor_coo
                    surface[key] = pyg_tensor

        # Extract poisson operators before batching (they have face-dependent
        # shapes that prevent torch.cat across surfaces)
        poisson_keys = ["poisson_vert_mass", "poisson_L", "poisson_G", "poisson_M"]
        poisson_ops = []
        for surface in data_list:
            ops = {}
            for key in poisson_keys:
                if hasattr(surface, key):
                    ops[key] = getattr(surface, key)
                    delattr(surface, key)
            poisson_ops.append(ops)

        batch = Batch.from_data_list(data_list)
        batch = batch.contiguous()

        # Reattach poisson operators as lists after contiguous() to avoid
        # calling .contiguous() on non-tensor objects (e.g. Cholesky solvers)
        for key in poisson_keys:
            values = [ops.get(key) for ops in poisson_ops if key in ops]
            if values:
                setattr(batch, key, values)
        surface_batch = cls()
        surface_batch.__dict__.update(batch.__dict__)
        return surface_batch

    def __cat_dim__(self, key, value, *args, **kwargs):
        return SurfaceObject.__cat_dim__(None, key, value, *args, **kwargs)

    def to_lists(self):
        if "cache" not in self.keys():
            surfaces = self.to_data_list()
            x_in = [mini_surface.x for mini_surface in surfaces]
            mass = [mini_surface.mass for mini_surface in surfaces]
            L = [mini_surface.L for mini_surface in surfaces]
            evals = [mini_surface.evals for mini_surface in surfaces]
            evecs = [mini_surface.evecs for mini_surface in surfaces]
            vnormals = [mini_surface.vnormals for mini_surface in surfaces]
            gradX = [mini_surface.gradX for mini_surface in surfaces]
            gradY = [mini_surface.gradY for mini_surface in surfaces]
            self.cache = mass, L, evals, evecs, vnormals, gradX, gradY
        else:
            mass, L, evals, evecs, vnormals, gradX, gradY = self.cache
            surface_sizes = list(self.n_verts.detach().cpu().numpy())
            x_in = torch.split(self.x, surface_sizes)
        return x_in, mass, L, evals, evecs, gradX, gradY


if __name__ == "__main__":
    pass
    surface_file = "../../data/example_files/example_operator.npz"
    surface = SurfaceObject.load(surface_file)
    surface = surface.from_numpy()
    surface = surface.numpy()
    surface.add_geom_feats()

    # Save as np
    surface_file_np = "../../data/example_files/example_surface.npz"
    surface.save(surface_file_np)
    # Save as torch, a bit heavier
    surface_file_torch = "../../data/example_files/example_surface.pt"
    surface.save_torch(surface_file_torch)

    # t0 = time.time()
    # for _ in range(100):
    #     surface = SurfaceObject.load(surface_file_np)
    # print('np', time.time() - t0)
    #
    # t0 = time.time()
    # for _ in range(100):
    #     surface = torch.load(surface_file_torch)
    # print('torch', time.time() - t0)
    # torch is MUCH faster : 4.34 vs 0.7...

    verts, faces = surface.verts, surface.faces
    surface_hmr = SurfaceObject.from_verts_faces(verts, faces, use_fem_decomp=False)

    surface_1ycr_large = SurfaceObject.from_pdb_path(
        "../../data/example_files/1ycr_A.pdb",
        use_fem_decomp=False,
        face_reduction_rate=1.0,
    )
    surface_file_torch = "../../data/example_files/1ycr_large.pt"
    surface_1ycr_large.save_torch(surface_file_torch)

    surface_1ycr_small = SurfaceObject.from_pdb_path(
        "../../data/example_files/1ycr_A.pdb",
        use_fem_decomp=False,
        face_reduction_rate=0.1,
    )
    surface_file_torch = "../../data/example_files/1ycr_small.pt"
    surface_1ycr_small.save_torch(surface_file_torch)
    a = 1
