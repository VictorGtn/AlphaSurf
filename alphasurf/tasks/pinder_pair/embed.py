#!/usr/bin/env python3
"""
Embed proteins into graph and surface latent vectors with a PINDER-pair encoder.

Usage:
    # Single PDB
    python tasks/pinder_pair/embed.py --ckpt last.ckpt --pdb protein.pdb

    # Directory of PDBs (batched)
    python tasks/pinder_pair/embed.py --ckpt last.ckpt --pdb-dir /path/to/pdbs/ --output-dir out/
"""

import argparse
import glob
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

if __name__ == "__main__":
    sys.path.append(str(Path(__file__).absolute().parents[3]))

from alphasurf.protein.protein_loader import ProteinLoader
from alphasurf.tasks.pinder_pair.pl_model import PinderPairModule
from alphasurf.utils.config_utils import merge_surface_config
from alphasurf.utils.data_utils import AtomBatch


class ProteinEmbedDataset(Dataset):
    def __init__(self, pdb_paths, protein_loader):
        self.pdb_paths = pdb_paths
        self.loader = protein_loader

    def __len__(self):
        return len(self.pdb_paths)

    def __getitem__(self, idx):
        pdb_path = self.pdb_paths[idx]
        name = Path(pdb_path).stem
        protein = self.loader.load(name, pdb_path=pdb_path)
        if protein is None or protein.surface is None or protein.graph is None:
            print(f"Failed to load {pdb_path}")
            return None
        return {"name": name, "surface": protein.surface, "graph": protein.graph}


def collate_fn(batch):
    batch = [x for x in batch if x is not None]
    if not batch:
        return None
    names = [x["name"] for x in batch]
    return names, AtomBatch.from_data_list(batch)


def load_model(ckpt_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    module = PinderPairModule(checkpoint["hyper_parameters"]["cfg"])
    # Checkpoints trained before e74d7b4 store an empty dummy_param in every GVP layer.
    state_dict = {
        key: value
        for key, value in checkpoint["state_dict"].items()
        if not key.endswith(".dummy_param")
    }
    module.load_state_dict(state_dict)
    module.eval()
    module.to(device)
    return module, device


def compute_missing_esm(pdb_paths, esm_dir):
    """Write ESM-2 650M per-residue embeddings (<stem>_esm.pt) as used in training."""
    missing = [
        p
        for p in pdb_paths
        if not os.path.exists(os.path.join(esm_dir, f"{Path(p).stem}_esm.pt"))
    ]
    if not missing:
        return
    import esm

    from alphasurf.protein.create_esm import compute_one_esm

    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model_objs = (model, alphabet.get_batch_converter())
    for i, pdb_path in enumerate(missing):
        out_path = os.path.join(esm_dir, f"{Path(pdb_path).stem}_esm.pt")
        compute_one_esm(pdb_path, outpath=out_path, model_objs=model_objs)
        print(f"[ESM {i + 1}/{len(missing)}] {out_path}")
    del model
    torch.cuda.empty_cache()


def build_protein_loader(cfg, data_dir=None, esm_dir=None):
    on_fly_cfg = getattr(cfg, "on_fly", None)
    surface_config = merge_surface_config(cfg.cfg_surface, on_fly_cfg)
    graph_config = merge_surface_config(cfg.cfg_graph, on_fly_cfg)
    surface_config.use_poisson = "poisson" in cfg.encoder.name
    if on_fly_cfg is None:
        return ProteinLoader(
            mode="disk",
            pdb_dir=data_dir or "",
            surface_dir=os.path.join(cfg.cfg_surface.data_dir, cfg.cfg_surface.data_name),
            graph_dir=os.path.join(cfg.cfg_graph.data_dir, cfg.cfg_graph.data_name),
            esm_dir=esm_dir,
            surface_config=surface_config,
            graph_config=graph_config,
        )
    return ProteinLoader(
        mode="on_fly",
        pdb_dir="",
        esm_dir=esm_dir,
        surface_config=surface_config,
        graph_config=graph_config,
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Embed proteins with a trained PINDER-pair encoder. All surface/graph\n"
            "settings are read from the checkpoint. For use_esm checkpoints, missing\n"
            "ESM-2 650M embeddings are computed into --esm-dir first.\n"
            "\n"
            "Output .pt contents per protein:\n"
            "  graph_embedding   (N_residues, D) per-residue graph embeddings\n"
            "  surface_embedding (N_verts, D) per-vertex surface embeddings\n"
            "  graph_node_pos    (N_residues, 3) residue CA coordinates\n"
            "  surface_verts     (N_verts, 3) mesh vertex coordinates\n"
            "  name              protein name (from PDB filename stem)\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--ckpt", required=True, help="PINDER-pair checkpoint (.ckpt)")
    pdb_group = parser.add_mutually_exclusive_group(required=True)
    pdb_group.add_argument("--pdb", default=None, help="Single PDB file to embed.")
    pdb_group.add_argument("--pdb-dir", default=None, help="Embed every *.pdb in this directory.")
    parser.add_argument(
        "--output", "-o", default=None, help="Output .pt path for a single --pdb."
    )
    parser.add_argument(
        "--output-dir", default=None, help="Directory for {name}_embed.pt outputs."
    )
    parser.add_argument(
        "--esm-dir",
        default=None,
        help="ESM embedding cache (<stem>_esm.pt). Default: <output-dir or .>/esm.",
    )
    parser.add_argument(
        "--data-dir", default=None, help="Root data directory (disk-mode checkpoints only)."
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--num-workers", type=int, default=0, help="DataLoader workers for surface generation."
    )
    args = parser.parse_args()

    if args.pdb:
        pdb_paths = [args.pdb]
    else:
        pdb_paths = sorted(glob.glob(os.path.join(args.pdb_dir, "*.pdb")))
    if not pdb_paths:
        print("Error: no PDB files found")
        sys.exit(1)

    module, device = load_model(args.ckpt)
    cfg = module.hparams.cfg

    esm_dir = None
    if cfg.cfg_graph.get("use_esm", False):
        esm_dir = args.esm_dir or os.path.join(args.output_dir or ".", "esm")
        compute_missing_esm(pdb_paths, esm_dir)

    loader = build_protein_loader(cfg, args.data_dir, esm_dir)
    dataloader = DataLoader(
        ProteinEmbedDataset(pdb_paths, loader),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        shuffle=False,
    )

    total = len(pdb_paths)
    done = 0
    for batch in dataloader:
        if batch is None:
            continue
        names, atom_batch = batch
        surface = atom_batch.surface.to(device)
        graph = atom_batch.graph.to(device)

        with torch.no_grad():
            surface_emb, graph_emb = module.model.encoder(graph=graph, surface=surface)

        s_ptr = surface_emb.ptr
        g_ptr = graph_emb.ptr
        for i, name in enumerate(names):
            g_start, g_end = g_ptr[i].item(), g_ptr[i + 1].item()
            s_start, s_end = s_ptr[i].item(), s_ptr[i + 1].item()
            result = {
                "graph_embedding": graph_emb.x[g_start:g_end].cpu(),
                "surface_embedding": surface_emb.x[s_start:s_end].cpu(),
                "graph_node_pos": atom_batch.graph.node_pos[g_start:g_end].cpu(),
                "surface_verts": atom_batch.surface.verts[s_start:s_end].cpu(),
                "name": name,
            }

            if args.output_dir:
                os.makedirs(args.output_dir, exist_ok=True)
                out_path = os.path.join(args.output_dir, f"{name}_embed.pt")
            elif args.output and total == 1:
                out_path = args.output
            else:
                out_path = f"{name}_embed.pt"

            torch.save(result, out_path)
            done += 1
            print(
                f"[{done}/{total}] {name}: graph {tuple(result['graph_embedding'].shape)}, "
                f"surface {tuple(result['surface_embedding'].shape)} -> {out_path}"
            )


if __name__ == "__main__":
    main()
