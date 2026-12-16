"""
CATH datasets for the S3F-exact encoder.

`CATHDatasetS3FExact` reads precomputed dMaSIF point clouds.
`CATHDatasetS3FExactOnFly` parses PDBs and generates the surface on CPU in the
dataloader worker, or leaves it to `attach_surfaces`, which generates a whole
batch at once on the GPU.

The precomputed path reads .pt files produced by precompute_s3f_exact.py.
Each file contains:
  - sequence: str
  - ca_pos: (n_res, 3)
  - bb_pos: (n_res, 3, 3) — N/CA/C per residue
  - surf_pos: (M, 3)
  - surf_normals: (M, 3)
  - surf_feat: (M, 42) — HKS(32) + curvature(10)
  - res2surf: (n_res, 3, 21) full-protein correspondence

Per-epoch operations:
  - Random crop to [0, max_length) if longer
  - Keep the union of surface points referenced by cropped residues
  - Build Cα radius=10 graph + RBF(D_max=20) edges
  - Build surface kNN k=16 graph + RBF edges
  - Remap res2surf (63 NN per residue: released S3F's effective 21 × 3)
  - Sample masked residues (15%, 80/10/10 split)
  - Build torch_geometric Data with everything S3FPretrainNet needs

Masking (ESM tokens + residue_feature zero) is applied in the model forward,
not here — same convention as the AlphaSurf-pipeline CATHDataset.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.nn import knn_graph
from torch_geometric.utils import to_undirected

from alphasurf.tasks.s3f_pretrain.sampling import (
    masked_residue_count,
    split_like_s3f,
    worker_rng,
)


class S3FSurfaceData(Data):
    """Surface Data with batching-aware index attributes.

    PyG's default Batch only offsets well-known keys (edge_index, etc).
    Custom Long tensors like `res2surf` (indices into surface nodes) need
    an explicit `__inc__` so they get offset by num_nodes during batching.
    The sparse DiffusionNet operators batch block-diagonally, as in
    SurfaceObject.
    """

    def __inc__(self, key, value, *args, **kwargs):
        if key == "res2surf":
            return self.num_nodes
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key == "res2surf":
            return 0
        if key in ("mass", "gradX", "gradY"):
            return (0, 1)
        return super().__cat_dim__(key, value, *args, **kwargs)


logger = logging.getLogger(__name__)

MASK_TYPE_MASK = 0
MASK_TYPE_RANDOM = 1
MASK_TYPE_UNCHANGED = 2

RADIUS_CUTOFF = 10.0
RBF_D_MAX = 20.0
RBF_DIM = 16
SURF_KNN = 16
FUSION_K_PER_ATOM = 21
SURF_INIT_K = 3

# Class order of the s3f_exact residue head.
LETTER_TO_IDX = {
    "A": 0,
    "R": 1,
    "N": 2,
    "D": 3,
    "C": 4,
    "Q": 5,
    "E": 6,
    "G": 7,
    "H": 8,
    "I": 9,
    "L": 10,
    "K": 11,
    "M": 12,
    "F": 13,
    "P": 14,
    "S": 15,
    "T": 16,
    "W": 17,
    "Y": 18,
    "V": 19,
}


def _rbf(d, d_min=0.0, d_max=RBF_D_MAX, d_count=RBF_DIM):
    from alphasurf.network_utils.communication.passing_utils import _rbf as _impl

    return _impl(d, D_min=d_min, D_max=d_max, D_count=d_count)


def _radius_edges(pos, cutoff=RADIUS_CUTOFF):
    from scipy.spatial import cKDTree

    tree = cKDTree(pos.detach().cpu().numpy())
    pairs = tree.query_pairs(cutoff)
    if len(pairs) == 0:
        return torch.empty(2, 0, dtype=torch.long)
    edge_index = torch.tensor(list(pairs), dtype=torch.long).t()
    return to_undirected(edge_index, num_nodes=pos.shape[0])


def _edge_attr(pos, edge_index):
    src, dst = edge_index[0], edge_index[1]
    vec = pos[dst] - pos[src]
    dist = vec.norm(dim=-1)
    rbf = _rbf(dist)
    return rbf, vec.unsqueeze(-2)


def crop_faces(faces, kept_indices, n_points):
    """Faces whose three vertices are all kept, renumbered into the kept set."""
    new_index = torch.full((n_points,), -1, dtype=torch.long)
    new_index[kept_indices] = torch.arange(len(kept_indices))
    faces = new_index[faces.long()]
    return faces[(faces >= 0).all(dim=1)]


def add_operators(surface, operators):
    """Attach zero-padded DiffusionNet operators to `surface`."""
    from alphasurf.tasks.s3f_pretrain.precompute_alpha_s3f import DIFFUSION_K_EIG
    from alphasurf.utils.torch_utils import sparse_np_to_pyg

    evals = torch.as_tensor(operators["evals"]).float()
    pad = DIFFUSION_K_EIG - len(evals)
    surface.evals = torch.nn.functional.pad(evals, (0, pad))
    surface.evecs = torch.nn.functional.pad(
        torch.as_tensor(operators["evecs"]).float(), (0, pad)
    )
    for key in ("mass", "gradX", "gradY"):
        surface[key] = sparse_np_to_pyg(operators[key])
    return surface


def surface_operators(cache, surf_pos, surf_normals, kept_indices=None):
    """Return cached operators, or recompute them on the cropped face subset."""
    from alphasurf.tasks.s3f_pretrain.precompute_alpha_s3f import mesh_operators

    if kept_indices is None:
        return cache["operators"]
    faces = crop_faces(cache["faces"], kept_indices, len(cache["surf_pos"]))
    return mesh_operators(surf_pos.numpy(), surf_normals.numpy(), faces.numpy())


def build_surface_data(surf_pos, surf_normals, surf_feat, res2surf, batch=None):
    """Wrap a point cloud and its features in the Data the encoder expects.

    Builds the k=16 surface kNN graph and its RBF/vector edge attributes.
    `batch` assigns points to proteins so a whole batch can be built at once;
    knn_graph then keeps edges inside each protein.
    """
    surf_edges = knn_graph(surf_pos, k=SURF_KNN, loop=False, batch=batch)
    surf_rbf, surf_vec = _edge_attr(surf_pos, surf_edges)
    surface = S3FSurfaceData(
        verts=surf_pos,
        vnormals=surf_normals,
        x=surf_feat,
        pos=surf_pos,
        edge_index=surf_edges,
        edge_rbf=surf_rbf,
        edge_vec=surf_vec,
        res2surf=res2surf,
    )
    if batch is not None:
        surface.batch = batch
    return surface


class CATHDatasetS3FExact(Dataset):
    """CATH dataset backed by precomputed dMaSIF point clouds for the
    S3F-exact encoder.

    __getitem__ returns a torch_geometric Data with:
      - graph.x: placeholder ones (overwritten by ESM in model forward)
      - graph.node_pos: (n_res, 3) Cα
      - graph.edge_index, graph.edge_rbf, graph.edge_vec: precomputed
      - surface.verts, surface.vnormals, surface.x: (M, *) precomputed feats
      - surface.res2surf: (n_res, 63) fusion-pool indices
      - surface.edge_index, surface.edge_rbf, surface.edge_vec
      - surface.mass, evals, evecs, gradX, gradY with `operators`, from a
        cache written by `precompute_alpha_s3f.py --operators`
      - sequence: str
      - masked_positions, mask_types, target_residues, random_aa_indices
    """

    SPLIT_RATIOS = (0.97, 0.02, 0.01)

    def __init__(
        self,
        precompute_dir: str,
        split: str,
        mask_rate: float = 0.15,
        max_length: int = 250,
        seed: int = 0,
        operators: bool = False,
    ):
        super().__init__()
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be train/val/test, got {split}")
        self.precompute_dir = precompute_dir
        self.split = split
        self.mask_rate = mask_rate
        self.max_length = max_length
        self.operators = operators

        all_pts = sorted(f for f in os.listdir(precompute_dir) if f.endswith(".pt"))
        self.files = split_like_s3f(all_pts, split, self.SPLIT_RATIOS)

        self.seed = int(seed)
        self._rng = None
        self._rng_seed = None

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Optional[Data]:
        path = os.path.join(self.precompute_dir, self.files[idx])
        try:
            d = torch.load(path, weights_only=False, map_location="cpu")
        except Exception as e:
            logger.warning("Load failed for %s: %s", path, e)
            return None

        sequence = d["sequence"]
        ca_pos = d["ca_pos"].float()
        bb_pos = d["bb_pos"].float()
        surf_pos = d["surf_pos"].float()
        surf_normals = d["surf_normals"].float()
        surf_feat = d["surf_feat"].float()

        # Caches written before the exact-order fix used [curv(10), HKS(32)].
        # Upgrade them in memory so old preprocessing remains usable.
        if d.get("surf_feature_order") != "hks_curv":
            surf_feat = torch.cat([surf_feat[:, 10:], surf_feat[:, :10]], dim=-1)

        n_res = len(sequence)
        n_surf = surf_pos.shape[0]
        if n_res < 32 or n_surf < 64:
            return None

        full_res2surf = d.get("res2surf")
        if full_res2surf is None:
            # Backward compatibility for existing cache files.  Crucially this
            # is computed against the full protein, before residue cropping.
            full_res2surf = self._compute_res2surf(bb_pos, surf_pos, flatten=False)
        else:
            full_res2surf = full_res2surf.long()
            if full_res2surf.ndim == 2:
                full_res2surf = full_res2surf.view(n_res, 3, -1)

        kept_indices = None
        if self.max_length is not None and n_res > self.max_length:
            start = int(worker_rng(self).integers(0, n_res - self.max_length + 1))
            s, e = start, start + self.max_length
            sequence = sequence[s:e]
            ca_pos = ca_pos[s:e]
            bb_pos = bb_pos[s:e]
            n_res = e - s

            surf_pos, surf_normals, surf_feat, res2surf, kept_indices = (
                self._crop_surface(
                    surf_pos,
                    surf_normals,
                    surf_feat,
                    full_res2surf[s:e],
                )
            )
            n_surf = surf_pos.shape[0]
            if n_surf < 64:
                return None
        else:
            res2surf = full_res2surf.reshape(n_res, -1)

        surface = build_surface_data(surf_pos, surf_normals, surf_feat, res2surf)
        if self.operators:
            try:
                operators = surface_operators(d, surf_pos, surf_normals, kept_indices)
            except (ValueError, RuntimeError) as e:
                logger.warning("Operators failed for %s: %s", path, e)
                return None
            add_operators(surface, operators)
        item = self._build_sample(
            sequence, ca_pos, self.files[idx].replace(".pt", ""), surface
        )
        return None if item is None else Data(**item)

    @staticmethod
    def _compute_res2surf(bb_pos, surf_pos, flatten=True):
        """Reproduce released S3F's effective 21-NN backbone mapping."""
        n_res = bb_pos.shape[0]
        bb_flat = bb_pos.reshape(-1, 3)
        dists = torch.cdist(bb_flat, surf_pos)
        k = min(FUSION_K_PER_ATOM, surf_pos.shape[0])
        _, nn_idx = dists.topk(k, dim=1, largest=False)
        nn_idx = nn_idx.view(n_res, 3, k)
        return nn_idx.reshape(n_res, -1) if flatten else nn_idx

    @staticmethod
    def _crop_surface(surf_pos, surf_normals, surf_feat, crop_res2surf):
        """Apply S3F's correspondence-based surface crop and reindex it.

        Also returns the indices of the kept points in the uncropped surface.
        """
        kept_indices, inverse = torch.unique(
            crop_res2surf.reshape(-1), sorted=True, return_inverse=True
        )
        remapped = inverse.view_as(crop_res2surf).reshape(crop_res2surf.shape[0], -1)
        return (
            surf_pos[kept_indices],
            surf_normals[kept_indices],
            surf_feat[kept_indices],
            remapped,
            kept_indices,
        )

    @staticmethod
    def _compute_surf2res(surf_pos, ca_pos, k):
        dists = torch.cdist(surf_pos, ca_pos)
        k_eff = min(k, ca_pos.shape[0])
        _, nn_idx = dists.topk(k_eff, dim=1, largest=False)
        return nn_idx

    def _build_sample(self, sequence, ca_pos, protein_name, surface):
        """Assemble the item once residue coords and the surface are known.

        `surface` is None in the on-the-fly path; the batch hook fills it in
        after generating the point cloud for the whole batch at once.
        """
        n_res = len(sequence)
        res_edges = _radius_edges(ca_pos, RADIUS_CUTOFF)
        res_rbf, res_vec = _edge_attr(ca_pos, res_edges)

        masked_positions = self._sample_positions(n_res)
        mask_types, target_residues, random_aa_indices, valid = self._masking_plan(
            sequence, masked_positions
        )
        masked_positions = masked_positions[valid]
        if len(masked_positions) == 0:
            return None

        graph = Data(
            x=torch.ones(n_res, 1),
            node_pos=ca_pos,
            edge_index=res_edges,
            edge_rbf=res_rbf,
            edge_vec=res_vec,
        )
        item = dict(
            graph=graph,
            sequence=sequence,
            masked_positions=masked_positions,
            mask_types=mask_types[valid],
            target_residues=target_residues[valid],
            random_aa_indices=random_aa_indices[valid],
            protein_name=protein_name,
        )
        if surface is not None:
            item["surface"] = surface
        return item

    def _sample_positions(self, n_res: int) -> torch.Tensor:
        n_mask = masked_residue_count(n_res, self.mask_rate)
        positions = worker_rng(self).choice(n_res, size=n_mask, replace=False)
        return torch.from_numpy(positions).long()

    def _masking_plan(self, sequence, positions):
        n_mask = len(positions)
        rng = worker_rng(self)
        r = rng.random(n_mask)
        mask_types = np.where(
            r < 0.8,
            MASK_TYPE_MASK,
            np.where(r < 0.9, MASK_TYPE_RANDOM, MASK_TYPE_UNCHANGED),
        )

        target_residues = np.full(n_mask, -1, dtype=np.int64)
        for i, pos in enumerate(positions):
            letter = sequence[int(pos)]
            target_residues[i] = LETTER_TO_IDX.get(letter, -1)

        valid = target_residues >= 0
        random_aa = rng.choice(20, size=n_mask)
        random_aa_indices = np.where(mask_types == MASK_TYPE_RANDOM, random_aa, -1)

        return (
            torch.from_numpy(mask_types).long(),
            torch.from_numpy(target_residues).long(),
            torch.from_numpy(random_aa_indices).long(),
            torch.from_numpy(valid).bool(),
        )


_keops_warmed = False


def _build_warmup_surface():
    from alphasurf.tasks.s3f_pretrain.precompute_s3f_exact import build_s3f_surfaces

    build_s3f_surfaces([torch.zeros(32, 3, 3).normal_(std=2.0)], "cpu")


def warm_keops_cache():
    """Compile the CPU KeOps modules used by surface generation, once.

    Dataloader workers share one KeOps cache directory. If several of them
    first-compile the same module simultaneously they overwrite each other's
    partially written .so, so the modules are compiled up front.

    This runs in a spawned subprocess: surface generation backpropagates
    through KeOps, and an autograd engine started in this process would make
    autograd unusable in the forked dataloader workers.
    """
    global _keops_warmed
    if _keops_warmed:
        return
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            "from alphasurf.tasks.s3f_pretrain.dataset_s3f_exact import "
            "_build_warmup_surface; _build_warmup_surface()",
        ],
        check=True,
    )
    _keops_warmed = True


class CATHDatasetS3FExactOnFly(CATHDatasetS3FExact):
    """S3F-exact CATH dataset that generates the surface at runtime.

    With `surface_in_workers`, `__getitem__` generates the protein's surface on
    CPU, so the cost is spread over the dataloader workers. Otherwise it returns
    the N/CA/C coordinates and no surface, and `attach_surfaces` generates the
    whole batch at once on the GPU.

    The crop is applied before generation, so the surface is the cropped
    fragment's, not a subset of the whole-protein surface.
    """

    def __init__(
        self,
        pdb_dir: str,
        split: str,
        mask_rate: float = 0.15,
        max_length: int = 250,
        seed: int = 0,
        surface_in_workers: bool = True,
    ):
        Dataset.__init__(self)
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be train/val/test, got {split}")
        self.pdb_dir = pdb_dir
        self.split = split
        self.mask_rate = mask_rate
        self.max_length = max_length
        self.surface_in_workers = surface_in_workers
        if surface_in_workers:
            warm_keops_cache()

        all_pdbs = sorted(
            f
            for f in os.listdir(pdb_dir)
            if not f.startswith(".") and os.path.isfile(os.path.join(pdb_dir, f))
        )
        self.files = split_like_s3f(all_pdbs, split, self.SPLIT_RATIOS)

        self.seed = int(seed)
        self._rng = None
        self._rng_seed = None

    def __getitem__(self, idx: int) -> Optional[Data]:
        from alphasurf.tasks.s3f_pretrain.precompute_s3f_exact import parse_backbone

        path = os.path.join(self.pdb_dir, self.files[idx])
        bb_pos, sequence = parse_backbone(path)
        if bb_pos is None:
            return None

        n_res = len(sequence)
        if n_res < 32:
            return None

        bb_pos = torch.from_numpy(bb_pos).float()
        if self.max_length is not None and n_res > self.max_length:
            start = int(worker_rng(self).integers(0, n_res - self.max_length + 1))
            end = start + self.max_length
            sequence = sequence[start:end]
            bb_pos = bb_pos[start:end]

        surface = self._generate_surface(bb_pos) if self.surface_in_workers else None
        if self.surface_in_workers and surface is None:
            return None

        item = self._build_sample(
            sequence, bb_pos[:, 1].clone(), self.files[idx], surface
        )
        if item is None:
            return None
        if surface is None:
            item["graph"].bb_pos = bb_pos
        return Data(**item)

    @staticmethod
    def _generate_surface(bb_pos, min_surf_points=64):
        from alphasurf.tasks.s3f_pretrain.precompute_s3f_exact import (
            build_s3f_surfaces,
        )
        from alphasurf.utils.timing_stats import Timer

        with Timer("s3f_surface_generation"):
            surf = build_s3f_surfaces([bb_pos], "cpu", min_points=min_surf_points)[0]
        if surf is None:
            return None
        res2surf = surf["res2surf"]
        return build_surface_data(
            surf["surf_pos"],
            surf["surf_normals"],
            surf["surf_feat"],
            res2surf.reshape(res2surf.shape[0], -1),
        )


def attach_surfaces(batch, device, min_surf_points=64):
    """Generate the batch's surfaces on `device` and attach them.

    One batched dMaSIF + curvature call for the whole batch, then per-protein
    HKS and res2surf. Returns None if any protein's cloud came out below
    `min_surf_points`.
    """
    from alphasurf.tasks.s3f_pretrain.precompute_s3f_exact import build_s3f_surfaces
    from alphasurf.utils.timing_stats import Timer

    graph = batch.graph
    n_proteins = int(graph.batch.max()) + 1
    bb_list = [graph.bb_pos[graph.batch == i] for i in range(n_proteins)]

    with Timer("s3f_surface_generation"):
        surfaces = build_s3f_surfaces(bb_list, device, min_points=min_surf_points)

    positions, normals, feats, res2surf, point_batch = [], [], [], [], []
    offset = 0
    for i, surf in enumerate(surfaces):
        if surf is None:
            logger.warning(
                "dropping batch: protein %d generated fewer than %d surface points",
                i,
                min_surf_points,
            )
            return None
        n_pts = surf["surf_pos"].shape[0]
        positions.append(surf["surf_pos"])
        normals.append(surf["surf_normals"])
        feats.append(surf["surf_feat"])
        res2surf.append(surf["res2surf"].reshape(surf["res2surf"].shape[0], -1) + offset)
        point_batch.append(torch.full((n_pts,), i, dtype=torch.long))
        offset += n_pts

    surf_pos = torch.cat(positions).to(device)
    point_batch = torch.cat(point_batch).to(device)
    batch.surface = build_surface_data(
        surf_pos,
        torch.cat(normals).to(device),
        torch.cat(feats).to(device),
        torch.cat(res2surf).to(device),
        batch=point_batch,
    )
    return batch
