"""
Modular transforms for protein data.

These transforms are applied during surface/graph generation so that computed
features (operators, edges, etc.) reflect the transformed geometry.

Transform order: parse the PDB into raw arrays, noise the atom positions with
`NoiseAugmentor.noise_arrays()` (all modes but `alpha` and `none`), generate the
mesh from those atoms, subset it to the binding site with
`PatchExtractor.extract_patch()`, displace vertices along their normals with
`add_normal_noise()` (under `independent`, `joint_mesh` and `alpha_joint_mesh`),
then compute operators and features on the resulting mesh. Every geometric
perturbation therefore precedes the spectral operators.
"""

import os
from typing import Optional, Tuple

import numpy as np
import torch


def random_rotations(n, device=None):
    """Uniform random rotation matrices, from normalised Gaussian quaternions."""
    q = torch.nn.functional.normalize(torch.randn(n, 4, device=device), dim=1)
    w, x, y, z = q.unbind(1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ],
        dim=1,
    ).view(n, 3, 3)


def rotate_normal_feats(surface):
    """Rotate each protein's normal features by its own random rotation.

    The normal is the last three columns of ``surface.x`` when ``geom_feats`` is
    the only surface feature. Every other surface and graph input is rotation
    invariant, so this presents each protein in a random orientation.
    """
    normals = surface.x[:, -3:]
    rotations = random_rotations(int(surface.batch.max()) + 1, normals.device)
    surface.x[:, -3:] = torch.einsum("nij,nj->ni", rotations[surface.batch], normals)


class NoiseAugmentor:
    """
    Handles noise augmentation for protein coordinates.

    Supports modes:
    - 'independent': noise graph coordinates (sigma_graph) and mesh vertices
                     (sigma_mesh) independently. The surface is built from clean
                     atoms; its vertices are displaced after patch extraction.
    - 'joint': noise atom coordinates once and use them for both mesh and graph,
               so the perturbation propagates to both representations.
    - 'joint_mesh': 'joint' plus vertex-normal mesh noise on top. Both
                    sigma_graph and sigma_mesh are used.
    - 'alpha': resample the alpha-complex parameter, no coordinate noise.
    - 'alpha_joint_mesh': 'joint_mesh' with the alpha parameter also resampled.
    - 'none': no noise augmentation (default).

    All operations create new arrays (no in-place modification).
    """

    def __init__(
        self,
        mode: str = "none",
        sigma_graph: float = 0.3,
        sigma_mesh: float = 0.3,
        clip_sigma: float = None,
        alpha_min: float = 0.0,
        alpha_max: float = 5.0,
    ):
        """
        Args:
            mode: 'none', 'independent', 'joint', 'joint_mesh', 'alpha' or
                'alpha_joint_mesh'
            sigma_graph: Noise sigma for atom/graph coordinates
            sigma_mesh: Noise sigma for mesh vertices ('independent',
                'joint_mesh' and 'alpha_joint_mesh' modes)
            clip_sigma: Clip noise to ±clip_sigma*sigma (None to disable)
            alpha_min: Lower bound of the resampled alpha value
            alpha_max: Upper bound of the resampled alpha value
        """
        self.mode = mode.lower()
        self.sigma_graph = sigma_graph
        self.sigma_mesh = sigma_mesh
        self.clip_sigma = clip_sigma
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max

        if self.mode not in (
            "none",
            "independent",
            "joint",
            "joint_mesh",
            "alpha",
            "alpha_joint_mesh",
        ):
            raise ValueError(
                f"Unknown noise mode: {mode}. Must be 'none', 'independent', 'joint', "
                "'joint_mesh', 'alpha', or 'alpha_joint_mesh'."
            )

    @property
    def enabled(self) -> bool:
        return self.mode != "none"

    def sample_alpha_value(self) -> float:
        """
        Draw an alpha value from U(alpha_min, alpha_max), or None in the modes
        that do not resample it.
        """
        if self.mode not in ("alpha", "alpha_joint_mesh"):
            return None
        return np.random.uniform(self.alpha_min, self.alpha_max)

    def noise_arrays(self, parsed_arrays: tuple) -> tuple:
        """
        Apply Gaussian noise to atom positions in parsed PDB arrays.

        Returns a new tuple holding a new atom_pos array; the input is never
        modified, since callers reuse the clean arrays for the other branch.

        Args:
            parsed_arrays: Tuple from parse_pdb_path containing:
                          (amino_types, atom_chain_id, atom_amino_id, atom_names,
                           atom_types, atom_pos, atom_charge, atom_radius, ...)

        Returns:
            New tuple with noised atom_pos at index 5
        """
        parsed_list = list(parsed_arrays)
        atom_pos = parsed_list[5].copy()

        noise = np.random.randn(*atom_pos.shape) * self.sigma_graph

        if self.clip_sigma is not None:
            np.clip(
                noise,
                -self.clip_sigma * self.sigma_graph,
                self.clip_sigma * self.sigma_graph,
                out=noise,
            )

        atom_pos = (atom_pos + noise).astype(np.float32)
        parsed_list[5] = atom_pos

        return tuple(parsed_list)

    def prepare_arrays(
        self, parsed_arrays: tuple
    ) -> Tuple[tuple, tuple, Optional[float]]:
        """
        Prepare arrays for surface and graph generation based on noise mode.

        Args:
            parsed_arrays: The original parsed PDB arrays (clean)

        Returns:
            Tuple of:
            - parsed_for_surface: Arrays to use for surface generation
            - parsed_for_graph: Arrays to use for graph generation
            - alpha_override: Alpha value under 'alpha' and 'alpha_joint_mesh',
              None otherwise
        """
        if self.mode == "alpha_joint_mesh":
            noised = self.noise_arrays(parsed_arrays)
            return noised, noised, self.sample_alpha_value()
        elif self.mode == "joint" or self.mode == "joint_mesh":
            noised = self.noise_arrays(parsed_arrays)
            return noised, noised, None
        elif self.mode == "independent":
            noised_graph = self.noise_arrays(parsed_arrays)
            return parsed_arrays, noised_graph, None
        elif self.mode == "alpha":
            return parsed_arrays, parsed_arrays, self.sample_alpha_value()
        else:
            return parsed_arrays, parsed_arrays, None

    def apply_mesh_noise(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        normals: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Apply normal-directed noise to mesh vertices. Fires in 'independent',
        'joint_mesh' and 'alpha_joint_mesh' modes; no-op otherwise.

        - 'independent': surface is generated from clean atoms, then verts are
          displaced along normals here.
        - 'joint_mesh': surface is generated from noised atoms (joint propagation)
          AND verts are additionally displaced along normals here.
        - 'alpha_joint_mesh': as 'joint_mesh', with the alpha-complex parameter
          also drawn per sample from U(alpha_min, alpha_max).
        - All other modes, or sigma_mesh == 0: verts returned unchanged.
        """
        if self.mode not in ("independent", "joint_mesh", "alpha_joint_mesh"):
            return verts
        # Normals are undefined on wire-only vertices, so sigma_mesh == 0 must
        # not reach add_normal_noise, which would fail on them.
        if self.sigma_mesh == 0:
            return verts
        from alphasurf.protein.create_surface import add_normal_noise

        return add_normal_noise(
            verts,
            faces,
            sigma=self.sigma_mesh,
            normals=normals,
            clip_sigma=self.clip_sigma,
        )


class PatchExtractor:
    """
    Extracts patch regions from full surfaces using reference patch data.

    Uses pkt_verts from dataset_MasifLigand/*.npz files to identify
    binding site regions, then subsets the generated mesh to only those
    vertices within a radius of the reference patch.

    This runs before the operators (mass, L, evals, evecs) are computed, so they
    cover only the patch (~1500 verts) rather than the full surface (~10000+).
    """

    def __init__(
        self,
        patch_dir: str,
        radius: float = 6.0,
        min_verts: int = 140,
        max_radius: Optional[float] = 12.0,
    ):
        """
        Args:
            patch_dir: Path to directory containing *.npz patch files
            radius: Initial distance threshold in Angstroms for including vertices
            min_verts: Minimum number of vertices required in patch
            max_radius: Maximum distance threshold when iterating. If None,
                expand until the full mesh has been considered.
        """
        self.patch_dir = patch_dir
        self.radius = radius
        self.min_verts = min_verts
        self.max_radius = max_radius

    def get_patch_vertices(self, pocket_name: str) -> Optional[np.ndarray]:
        """Load reference patch vertices from NPZ file."""
        import logging

        logger = logging.getLogger(__name__)

        npz_path = os.path.join(self.patch_dir, f"{pocket_name}.npz")
        if not os.path.exists(npz_path):
            logger.warning(
                "Patch extraction failed for %s: file %s not found",
                pocket_name,
                npz_path,
            )
            return None

        try:
            data = np.load(npz_path, allow_pickle=True)
            return data["pkt_verts"]
        except Exception as e:
            logger.warning(
                "Patch extraction failed for %s: error loading npz file: %s",
                pocket_name,
                e,
            )
            return None

    def extract_patch(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        pocket_name: str,
        wire_edges: Optional[np.ndarray] = None,
    ) -> Optional[Tuple[np.ndarray, ...]]:
        """
        Subset a mesh to just the patch region around the binding site.

        Args:
            verts: (N, 3) array of surface vertices
            faces: (M, 3) array of face indices
            pocket_name: Name like "1ABC_A_patch_0_HEM"
            wire_edges: optional (E, 2) singular-edge wires, counted as links
                when picking the connected patch

        Returns:
            Tuple of (patch_verts, patch_faces) with remapped indices, followed
            by the kept vertex mask when wire_edges is given, or None if
            extraction fails
        """
        ref_verts = self.get_patch_vertices(pocket_name)
        if ref_verts is None:
            return None

        try:
            from scipy.spatial import cKDTree
        except ImportError:
            return self._extract_patch_brute_force(verts, faces, ref_verts)

        tree = cKDTree(ref_verts)
        distances, _ = tree.query(verts, k=1)

        current_radius = self.radius
        while True:
            vertex_mask = distances <= current_radius

            if vertex_mask.sum() > 0:
                vertex_mask_cc = self._get_largest_component(
                    vertex_mask, verts, faces, wire_edges
                )

                if vertex_mask_cc.sum() >= self.min_verts:
                    result = self._subset_mesh(verts, faces, vertex_mask_cc)
                    if result is not None:
                        return result if wire_edges is None else (*result, vertex_mask_cc)

            if self.max_radius is not None and current_radius >= self.max_radius:
                break
            if vertex_mask.sum() == len(verts):
                break
            current_radius += 2.0

        import logging

        if self.max_radius is None:
            limit = "before the full mesh was exhausted"
        else:
            limit = f"within max_radius={self.max_radius:.1f}"
        logging.getLogger(__name__).warning(
            "Patch extraction failed for %s: no connected component reached min_verts=%d %s",
            pocket_name,
            self.min_verts,
            limit,
        )
        return None

    def _get_largest_component(
        self,
        vertex_mask: np.ndarray,
        verts: np.ndarray,
        faces: np.ndarray,
        wire_edges: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Extract largest connected component from masked mesh region.

        With wire_edges, wires count as links, so a lobe that only a wire joins to
        the rest of the patch stays in it.
        """
        if wire_edges is not None:
            return self._get_largest_wired_component(vertex_mask, faces, wire_edges)
        try:
            import open3d as o3d
        except ImportError:
            return vertex_mask

        masked_indices = np.where(vertex_mask)[0]
        if len(masked_indices) == 0:
            return vertex_mask

        old_to_new = {
            old_idx: new_idx for new_idx, old_idx in enumerate(masked_indices)
        }
        masked_verts = verts[masked_indices]

        masked_faces = []
        for face in faces:
            if all(int(v) in old_to_new for v in face):
                new_face = [old_to_new[int(v)] for v in face]
                masked_faces.append(new_face)

        if len(masked_faces) == 0:
            return vertex_mask

        masked_faces = np.array(masked_faces, dtype=np.int32)

        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(masked_verts)
        mesh.triangles = o3d.utility.Vector3iVector(masked_faces)

        triangle_clusters, cluster_n_triangles, _ = mesh.cluster_connected_triangles()
        triangle_clusters = np.asarray(triangle_clusters)
        cluster_n_triangles = np.asarray(cluster_n_triangles)

        if len(cluster_n_triangles) == 0:
            return vertex_mask

        largest_cluster_idx = np.argmax(cluster_n_triangles)
        largest_cluster_faces_mask = triangle_clusters == largest_cluster_idx
        largest_cluster_face_indices = np.where(largest_cluster_faces_mask)[0]

        vertices_in_largest = set()
        for face_idx in largest_cluster_face_indices:
            for v_idx in masked_faces[face_idx]:
                vertices_in_largest.add(v_idx)

        vertices_in_largest_original = {masked_indices[v] for v in vertices_in_largest}

        new_mask = np.zeros(len(verts), dtype=bool)
        new_mask[list(vertices_in_largest_original)] = True

        return new_mask

    def _get_largest_wired_component(
        self, vertex_mask: np.ndarray, faces: np.ndarray, wire_edges: np.ndarray
    ) -> np.ndarray:
        """Masked component with the most triangles, linked by triangle edges and wires."""
        import scipy.sparse
        from scipy.sparse.csgraph import connected_components

        faces = np.asarray(faces, dtype=np.int64)
        faces = faces[vertex_mask[faces].all(axis=1)]
        if len(faces) == 0:
            return vertex_mask
        wire_edges = np.asarray(wire_edges, dtype=np.int64).reshape(-1, 2)
        wire_edges = wire_edges[vertex_mask[wire_edges].all(axis=1)]
        edges = np.vstack(
            [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]], wire_edges]
        )
        n_verts = len(vertex_mask)
        adjacency = scipy.sparse.coo_matrix(
            (np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n_verts, n_verts)
        )
        labels = connected_components(adjacency, directed=False)[1]
        largest = np.bincount(labels[faces[:, 0]]).argmax()
        return vertex_mask & (labels == largest)

    def _extract_patch_brute_force(
        self, verts: np.ndarray, faces: np.ndarray, ref_verts: np.ndarray
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Fallback extraction without scipy."""
        min_dists = np.full(len(verts), np.inf)
        for i, v in enumerate(verts):
            dists = np.linalg.norm(ref_verts - v, axis=1)
            min_dists[i] = dists.min()

        vertex_mask = min_dists <= self.radius
        if vertex_mask.sum() == 0:
            return None

        return self._subset_mesh(verts, faces, vertex_mask)

    def _subset_mesh(
        self, verts: np.ndarray, faces: np.ndarray, vertex_mask: np.ndarray
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Create subset mesh with only masked vertices and valid faces."""
        kept_indices = np.where(vertex_mask)[0]
        old_to_new = np.full(len(verts), -1, dtype=np.int64)
        old_to_new[kept_indices] = np.arange(len(kept_indices))

        faces_int = faces.astype(np.int64)
        valid_face_mask = np.all(vertex_mask[faces_int], axis=1)
        kept_faces = faces_int[valid_face_mask]

        if len(kept_faces) == 0:
            return None

        remapped_faces = old_to_new[kept_faces]
        return verts[kept_indices].astype(np.float32), remapped_faces.astype(np.int64)
