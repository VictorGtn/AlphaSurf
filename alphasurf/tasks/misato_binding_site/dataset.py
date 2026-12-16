"""Dataset and geometry construction for MISATO binding-site prediction."""

from __future__ import annotations

import logging
import os
import tempfile
from typing import Optional

import h5py
import numpy as np
import torch
from alphasurf.protein.features import Features
from alphasurf.protein.graphs import atom_coords_to_edges, res_type_to_hphob
from alphasurf.protein.patch_operators import extract_patch_graph
from alphasurf.protein.residue_graph import PronetFeaturesComputer, ResidueGraph
from alphasurf.protein.surfaces import SurfaceObject
from alphasurf.tasks.misato_binding_site.preprocess import (
    ALPHASURF_RESIDUES,
    ATOM_TYPE_TO_ELEMENT,
    CA_ATOM_TYPE,
    CARBONYL_C_ATOM_TYPE,
)
from torch.utils.data import Dataset
from torch_geometric.data import Data

logger = logging.getLogger(__name__)


def superpose(mobile, target):
    """Rigidly move ``mobile`` onto ``target`` (Kabsch fit, same atom order)."""
    mobile64, target64 = mobile.double(), target.double()
    mobile_c, target_c = mobile64.mean(0), target64.mean(0)
    u, _, vt = torch.linalg.svd((mobile64 - mobile_c).T @ (target64 - target_c))
    flip = torch.ones(3, dtype=torch.float64)
    flip[2] = torch.sign(torch.linalg.det(u @ vt))
    rotation = u @ torch.diag(flip) @ vt
    return ((mobile64 - mobile_c) @ rotation + target_c).to(mobile.dtype)


class MisatoBindingSiteDataset(Dataset):
    """One protein per sample with a binary target for every residue."""

    def __init__(
        self,
        pdb_ids,
        data_dir,
        md_path,
        surface_cfg,
        graph_cfg,
        frame_mode="first",
        frame_index=0,
        frame_fraction=0.5,
        noise_sigma=0.0,
        joint_noise_sigma=0.0,
        surface_from_first_frame=False,
    ):
        self.pdb_ids = list(pdb_ids)
        self.data_dir = data_dir
        self.md_path = md_path
        self.surface_cfg = surface_cfg
        self.graph_cfg = graph_cfg
        self.frame_mode = frame_mode
        self.frame_index = int(frame_index)
        self.frame_fraction = float(frame_fraction)
        self.noise_sigma = float(noise_sigma)
        self.joint_noise_sigma = float(joint_noise_sigma)
        self.surface_from_first_frame = bool(surface_from_first_frame)
        self._md = None
        self._md_pid = None

    def __len__(self):
        return len(self.pdb_ids)

    def __getstate__(self):
        state = self.__dict__.copy()
        # h5py handles cannot be shared safely across DataLoader processes.
        state["_md"] = None
        state["_md_pid"] = None
        return state

    def _get_md(self):
        pid = os.getpid()
        if self._md is None or self._md_pid != pid:
            if self._md is not None:
                self._md.close()
            self._md = h5py.File(self.md_path, "r")
            self._md_pid = pid
        return self._md

    @staticmethod
    def _lookup_group(md, pdb_id):
        for key in (pdb_id, pdb_id.lower(), pdb_id.upper()):
            if key in md:
                return md[key]
        raise KeyError(f"{pdb_id} is absent from MD.hdf5")

    def _load_frame(self, pdb_id, item, frame_idx=None):
        group = self._lookup_group(self._get_md(), pdb_id)
        if "trajectory_coordinates" not in group:
            raise KeyError(f"{pdb_id} has no trajectory_coordinates")
        trajectory = group["trajectory_coordinates"]
        n_frames = trajectory.shape[0]
        if frame_idx is None:
            frame_idx = self._select_frame(n_frames)
        if not 0 <= frame_idx < n_frames:
            raise IndexError(f"Frame {frame_idx} outside [0, {n_frames}) for {pdb_id}")
        if "protein_source_index" in item:
            source_index = item["protein_source_index"].numpy()
            atom_pos = torch.from_numpy(
                np.asarray(trajectory[frame_idx, source_index], dtype=np.float32)
            )
        else:
            # Backward compatibility for caches made from an already
            # hydrogen-stripped adaptability_MD.hdf5 file.
            source_index = np.arange(int(item["ligand_start"]))
            atom_pos = torch.from_numpy(
                np.asarray(
                    trajectory[frame_idx, : len(source_index)], dtype=np.float32
                )
            )
        atom_types = np.asarray(group["atoms_type"])[source_index]
        atom_residues = np.asarray(group["atoms_residue"])[source_index]
        ca_index = item["ca_atom_index"].long()
        return atom_pos, atom_pos[ca_index], frame_idx, atom_types, atom_residues

    def _select_frame(self, n_frames):
        if self.frame_mode == "random":
            frame_idx = int(torch.randint(n_frames, (1,)).item())
        elif self.frame_mode in {"first", "fixed"}:
            frame_idx = self.frame_index
        elif self.frame_mode == "middle":
            frame_idx = n_frames // 2
        elif self.frame_mode == "fraction":
            if not 0.0 <= self.frame_fraction <= 1.0:
                raise ValueError(
                    f"frame_fraction must be in [0, 1], got {self.frame_fraction}"
                )
            # Round halves upward so fraction=0.5 agrees with n_frames // 2.
            frame_idx = int(self.frame_fraction * (n_frames - 1) + 0.5)
        else:
            raise ValueError(f"Unsupported frame_mode: {self.frame_mode}")
        return frame_idx

    def __getitem__(self, idx) -> Optional[Data]:
        pdb_id = self.pdb_ids[idx]
        path = os.path.join(self.data_dir, f"{pdb_id.lower()}.pt")
        if not os.path.exists(path):
            logger.warning("Preprocessed sample missing: %s", path)
            return None
        try:
            item = torch.load(path, weights_only=False, map_location="cpu")
            atom_pos, ca_pos, frame_idx, atom_types, atom_residues = self._load_frame(
                pdb_id, item
            )
            if self.surface_from_first_frame:
                # MD frames are centred but not rotationally aligned, so the
                # graph frame is superposed onto frame 0 to stay in register
                # with the frame-0 surface.
                surface_pos = self._load_frame(pdb_id, item, frame_idx=0)[0]
                atom_pos = superpose(atom_pos, surface_pos)
                ca_pos = atom_pos[item["ca_atom_index"].long()]
            if self.joint_noise_sigma > 0:
                atom_pos = atom_pos + torch.randn_like(atom_pos) * self.joint_noise_sigma
                ca_pos = atom_pos[item["ca_atom_index"].long()]
            if self.noise_sigma > 0:
                # A shared random translation matches the MISATO baseline protocol.
                shift = torch.randn(1, 3) * self.noise_sigma
                atom_pos = atom_pos + shift
                ca_pos = ca_pos + shift
            graph = self._build_graph(item, atom_pos, atom_types, atom_residues, ca_pos)
            if not self.surface_from_first_frame:
                surface_pos = atom_pos
            surface = self._build_surface(surface_pos, atom_types, item, pdb_id)
            if not torch.isfinite(surface.x).all():
                raise ValueError(
                    f"non-finite surface features at frame {frame_idx} "
                    f"({len(surface.verts)} verts, lambda1 {float(surface.evals[1]):.4f})"
                )
            if graph is None or surface is None or len(item["y"]) != graph.num_res:
                return None
            return Data(
                graph=graph,
                surface=surface,
                y=item["y"].long(),
                pdb_id=pdb_id,
                frame_idx=frame_idx,
            )
        except Exception as exc:
            logger.warning("Failed to build %s: %s", pdb_id, exc)
            return None

    def _build_graph(self, item, atom_pos, atom_types, atom_residues, ca_pos):
        cutoff = float(getattr(self.graph_cfg, "edge_cutoff", 12.0))
        edge_index, edge_attr = atom_coords_to_edges(ca_pos, edge_dist_cutoff=cutoff)
        residue_type = item["residue_type"].long()
        atom_amino_id, atom_names = amber_atom_names(
            atom_types, atom_residues, item["ca_atom_index"].numpy(), residue_type
        )
        named = atom_amino_id >= 0
        pronet_features = PronetFeaturesComputer().get_pronet_features(
            residue_type,
            atom_amino_id[named],
            atom_names[named],
            atom_pos.numpy()[named],
        )
        graph = ResidueGraph(
            node_pos=ca_pos,
            edge_index=edge_index,
            edge_attr=edge_attr,
            node_names=torch.arange(len(ca_pos)),
        )
        graph.features = Features(num_nodes=len(ca_pos))
        graph.features.add_named_oh_features("amino_types", residue_type, 21)
        hphob = torch.tensor(
            [res_type_to_hphob[int(code)] for code in residue_type],
            dtype=torch.float32,
        )
        graph.features.add_named_features("hphobs", hphob)
        graph.features.add_misc_features("pronet_features", pronet_features)
        graph.node_len = len(ca_pos)
        graph.expand_features(
            remove_feats=True,
            feature_keys=getattr(self.graph_cfg, "feat_keys", "all"),
            oh_keys=getattr(self.graph_cfg, "oh_keys", "all"),
        )
        if getattr(self.graph_cfg, "use_side_chain_embs", False):
            graph.x = torch.cat([graph.x, pronet_features.side_chain_embs], dim=1)
        return graph

    def _build_surface(self, atom_pos, atom_types, item, pdb_id):
        from alphasurf.protein.create_surface import (
            pdb_to_alpha_complex,
            pdb_to_edtsurf,
        )

        cfg = self.surface_cfg
        surface_method = getattr(cfg, "surface_method", "alpha_complex")
        if surface_method == "patch_graph":
            patch_graph = extract_patch_graph(
                atom_pos.numpy().astype(np.float32),
                item["atom_radius"].float().numpy(),
                alpha=float(getattr(cfg, "alpha_value", 0.0)),
                probe_radius=float(getattr(cfg, "patch_probe_radius", 1.4)),
                split_borders=bool(getattr(cfg, "patch_split_borders", False)),
            )
            surface = SurfaceObject.from_patch_graph(
                patch_graph,
                k_eig=int(getattr(cfg, "k_eig", 128)),
                min_area=float(getattr(cfg, "patch_min_area", 0.0)),
                mesh_edges=bool(getattr(cfg, "mesh_edges", False)),
            )
            if not getattr(cfg, "use_normal_feats", True):
                surface.drop_normal_feats()
            surface.expand_features(
                remove_feats=True,
                feature_keys=getattr(cfg, "feat_keys", "all"),
                oh_keys=getattr(cfg, "oh_keys", "all"),
            )
            return surface
        if surface_method == "alpha_complex":
            verts, faces = pdb_to_alpha_complex(
                pdb_path=f"{pdb_id}.pdb",
                alpha_value=float(getattr(cfg, "alpha_value", 0.0)),
                atom_pos=atom_pos.numpy().astype(np.float32),
                atom_radius=item["atom_radius"].float().numpy().astype(np.float32),
            )
        elif surface_method == "edtsurf":
            pdb_path = os.path.join(
                tempfile.gettempdir(), f"misato_edtsurf_{os.getpid()}.pdb"
            )
            write_edtsurf_pdb(pdb_path, atom_pos, atom_types)
            try:
                verts, faces = pdb_to_edtsurf(
                    pdb_path,
                    grid_scale=float(getattr(cfg, "edtsurf_grid_scale", 0.5)),
                )
            finally:
                os.remove(pdb_path)
        else:
            raise ValueError(f"Unsupported surface_method: {surface_method}")
        surface = SurfaceObject.from_verts_faces(
            verts=verts,
            faces=faces,
            face_reduction_rate=float(getattr(cfg, "face_reduction_rate", 1.0)),
            max_vert_number=int(getattr(cfg, "max_vert_number", 100000)),
            min_vert_number=int(getattr(cfg, "min_vert_number", 16)),
            use_pymesh=bool(getattr(cfg, "use_pymesh", False)),
            surface_method=surface_method,
            obj_name=pdb_id,
            use_igl_normals=bool(getattr(cfg, "use_igl_normals", False)),
            use_poisson=bool(getattr(cfg, "use_poisson", False)),
            poisson_high_precision=bool(getattr(cfg, "poisson_high_precision", True)),
            tufting=bool(getattr(cfg, "tufting", True)),
        )
        surface.add_geom_feats()
        surface.from_numpy()
        if not getattr(cfg, "use_normal_feats", True):
            surface.drop_normal_feats()
        surface.expand_features(
            remove_feats=True,
            feature_keys=getattr(cfg, "feat_keys", "all"),
            oh_keys=getattr(cfg, "oh_keys", "all"),
        )
        return surface


# Heavy atoms of the AMBER ff14SB residue templates, in topology order. C-terminal
# residues carry an extra OXT after O.
AMBER_HEAVY_ATOMS = {
    "ALA": ["N", "CA", "CB", "C", "O"],
    "ARG": ["N", "CA", "CB", "CG", "CD", "NE", "CZ", "NH1", "NH2", "C", "O"],
    "ASN": ["N", "CA", "CB", "CG", "OD1", "ND2", "C", "O"],
    "ASP": ["N", "CA", "CB", "CG", "OD1", "OD2", "C", "O"],
    "CYS": ["N", "CA", "CB", "SG", "C", "O"],
    "GLN": ["N", "CA", "CB", "CG", "CD", "OE1", "NE2", "C", "O"],
    "GLU": ["N", "CA", "CB", "CG", "CD", "OE1", "OE2", "C", "O"],
    "GLY": ["N", "CA", "C", "O"],
    "HIS": ["N", "CA", "CB", "CG", "ND1", "CE1", "NE2", "CD2", "C", "O"],
    "ILE": ["N", "CA", "CB", "CG2", "CG1", "CD1", "C", "O"],
    "LEU": ["N", "CA", "CB", "CG", "CD1", "CD2", "C", "O"],
    "LYS": ["N", "CA", "CB", "CG", "CD", "CE", "NZ", "C", "O"],
    "MET": ["N", "CA", "CB", "CG", "SD", "CE", "C", "O"],
    "PHE": ["N", "CA", "CB", "CG", "CD1", "CE1", "CZ", "CE2", "CD2", "C", "O"],
    "PRO": ["N", "CD", "CG", "CB", "CA", "C", "O"],
    "SER": ["N", "CA", "CB", "OG", "C", "O"],
    "THR": ["N", "CA", "CB", "CG2", "OG1", "C", "O"],
    "TRP": [
        "N", "CA", "CB", "CG", "CD1", "NE1", "CE2", "CZ2", "CH2", "CZ3", "CE3",
        "CD2", "C", "O",
    ],
    "TYR": ["N", "CA", "CB", "CG", "CD1", "CE1", "CZ", "OH", "CE2", "CD2", "C", "O"],
    "VAL": ["N", "CA", "CB", "CG1", "CG2", "C", "O"],
}
RESIDUE_NAMES = {index: name for name, index in ALPHASURF_RESIDUES.items()}


def amber_atom_names(atom_types, atom_residues, ca_index, residue_type):
    """Residue index and PDB atom name of every protein heavy atom.

    A residue runs from its backbone N (the last nitrogen at or before its CA)
    while the MISATO residue code stays that of its CA, and its atoms are named
    from the AMBER template order. A residue whose atoms do not match its
    template keeps only N and CA named. Atoms outside residues get index -1.
    """
    elements = np.array(
        [ATOM_TYPE_TO_ELEMENT.get(int(t), "C") for t in atom_types], dtype="<U1"
    )
    amino_id = np.full(len(atom_types), -1, dtype=np.int64)
    names = np.full(len(atom_types), "", dtype="<U4")
    nitrogens = np.flatnonzero(elements == "N")
    starts = nitrogens[np.searchsorted(nitrogens, ca_index, side="right") - 1]
    bounds = np.append(starts[1:], len(atom_types))
    for res, (start, bound, ca) in enumerate(zip(starts, bounds, ca_index)):
        same_residue = atom_residues[start:bound] == atom_residues[ca]
        end = start + (len(same_residue) if same_residue.all() else same_residue.argmin())
        amino_id[start:end] = res
        template = AMBER_HEAVY_ATOMS.get(RESIDUE_NAMES[int(residue_type[res])])
        if (
            template is not None
            and end - start in (len(template), len(template) + 1)
            and "".join(elements[start : start + len(template)])
            == "".join(name[0] for name in template)
        ):
            names[start : start + len(template)] = template
        else:
            names[start] = "N"
            names[ca] = "CA"
    return amino_id, names


EDTSURF_ATOM_NAMES = {"C": "CB", "N": "N", "O": "O", "S": "SG"}


def write_edtsurf_pdb(path, atom_pos, atom_types):
    """Write heavy atoms as a PDB whose atom names select EDTSurf's radii.

    EDTSurf takes radii from atom names alone, distinguishing CA, the backbone
    carbonyl C, other carbons, N, O and S; residue names do not affect the mesh.
    """
    names = np.array(
        [EDTSURF_ATOM_NAMES[ATOM_TYPE_TO_ELEMENT.get(int(t), "C")] for t in atom_types],
        dtype=object,
    )
    is_ca = atom_types == CA_ATOM_TYPE
    names[is_ca] = "CA"
    carbonyl = np.flatnonzero(atom_types == CARBONYL_C_ATOM_TYPE)
    bonded_to_ca = torch.cdist(atom_pos[carbonyl], atom_pos[is_ca]).amin(dim=1) < 1.65
    names[carbonyl[bonded_to_ca.numpy()]] = "C"
    with open(path, "w") as handle:
        for serial, (name, (x, y, z)) in enumerate(zip(names, atom_pos.tolist()), 1):
            handle.write(
                f"ATOM  {serial % 100000:5d}  {name:<3s} UNK A   1    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}\n"
            )


def load_ids(path):
    with open(path) as handle:
        return [line.strip() for line in handle if line.strip()]
