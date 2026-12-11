from unittest import TestCase

import numpy as np
import torch
from torch_geometric.data import Data

from alphasurf.protein.protein_loader import ProteinLoader


class SideChainEmbsTest(TestCase):
    @staticmethod
    def _arrays():
        names = ["N", "CA", "C", "O", "CB", "CG", "CD"]
        n_res = 3
        atom_names = np.asarray(names * n_res, dtype="<U2")
        atom_residue = np.repeat(np.arange(n_res, dtype=np.int32), len(names))
        n_atoms = len(atom_names)
        rng = np.random.default_rng(0)
        atom_pos = (
            rng.normal(scale=1.5, size=(n_atoms, 3))
            + 3.8 * atom_residue[:, None] * np.asarray([1.0, 0.0, 0.0])
        ).astype(np.float32)
        return (
            np.asarray([1, 2, 3], dtype=np.int32),
            np.zeros(n_atoms, dtype=np.int32),
            atom_residue,
            atom_names,
            np.ones(n_atoms, dtype=np.int32),
            atom_pos,
            None,
            np.ones(n_atoms, dtype=np.float32),
            np.zeros(n_res, dtype=np.int32),
            np.asarray([f"A:{i + 1}" for i in range(n_res)], dtype=object),
            np.asarray(
                [
                    f"A:{residue + 1}_{name}"
                    for residue, name in zip(atom_residue, atom_names)
                ],
                dtype=object,
            ),
        )

    @staticmethod
    def _graph(use_side_chain_embs):
        loader = ProteinLoader(
            mode="on_fly",
            pdb_dir="unused",
            graph_config=Data(use_side_chain_embs=use_side_chain_embs),
        )
        return loader._generate_graph(None, "synthetic", SideChainEmbsTest._arrays())

    def test_default_graph_has_no_side_chain_embs(self):
        self.assertEqual(self._graph(False).x.shape, (3, 31))

    def test_side_chain_embs_appended_after_default_features(self):
        base = self._graph(False)
        graph = self._graph(True)
        side_chain_embs = graph.misc_features["pronet_features"].side_chain_embs

        self.assertEqual(graph.x.shape, (3, 39))
        self.assertTrue(torch.equal(graph.x[:, :31], base.x))
        self.assertTrue(torch.equal(graph.x[:, 31:], side_chain_embs))
        # chi1 and chi2 are defined by N/CA/CB/CG/CD, so their sines are nonzero.
        self.assertTrue(torch.all(graph.x[:, 31:33] != 0))
