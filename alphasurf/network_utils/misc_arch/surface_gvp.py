"""GVP message passing on the surface vertices, in place of DiffusionNet.

Answers whether the diffusion operator earns its place: the surface branch keeps
the same vertices and the same scalar features, but propagates them with
`GVPConvLayer` over an explicit edge set instead of the spectral operators.

`connectivity` picks that edge set:
- `knn` / `radius`: a 3D proximity graph over the vertices, built per protein
  from `surface.batch`. This is the point-cloud reading of the surface, and the
  one S3F uses (`S3FAlphaSurfTopology`, k = 16).
- `mesh`: the triangulation's own 1-ring, read from `surface.edge_index`. Build
  it in the loader, where PyG offsets an `*edge_index` key per protein; `faces`
  carries no such offset, so deriving edges here would mix proteins.

The block takes and returns a SurfaceObject with `x` updated, like
`DiffusionNetBlock`, so it drops into `surface_encoder` of a ProteinEncoderBlock.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from alphasurf.network_utils.communication.passing_utils import _rbf
from alphasurf.network_utils.misc_arch.gvp_gnn import (
    GVP,
    GVPConvLayer,
    LayerNorm as GVPLayerNorm,
)

RBF_DIM = 16
RBF_D_MAX = 20.0


def edge_features(pos, edge_index):
    """RBF of the edge length (scalar) and the edge vector (one vector channel)."""
    src, dst = edge_index[0], edge_index[1]
    vec = pos[dst] - pos[src]
    rbf = _rbf(vec.norm(dim=-1), D_min=0.0, D_max=RBF_D_MAX, D_count=RBF_DIM)
    return rbf, vec.unsqueeze(-2)


class SurfaceGVPBlock(nn.Module):
    """One GVP convolution over the surface vertices."""

    def __init__(
        self,
        C_width=128,
        n_vector=16,
        edge_h_dim=(64, 1),
        connectivity="knn",
        k=16,
        radius=6.0,
        max_num_neighbors=32,
        dropout=0.1,
        vector_gate=True,
        use_normals=False,
    ):
        super().__init__()
        if connectivity not in ("knn", "radius", "mesh"):
            raise ValueError(
                f"connectivity must be 'knn', 'radius' or 'mesh', got {connectivity!r}"
            )
        self.connectivity = connectivity
        self.k = k
        self.radius = radius
        self.max_num_neighbors = max_num_neighbors
        self.use_normals = use_normals
        node_h_dim = (C_width, n_vector)
        # Without the vertex normal the block reads nothing the surface knows
        # that the points do not: the only vectors left come from the edges.
        node_in_dim = (C_width, 1 if use_normals else 0)

        self.W_v = nn.Sequential(
            GVPLayerNorm(node_in_dim),
            GVP(
                node_in_dim,
                node_h_dim,
                activations=(None, None),
                vector_gate=vector_gate,
            ),
        )
        self.W_e = nn.Sequential(
            GVPLayerNorm((RBF_DIM, 1)),
            GVP(
                (RBF_DIM, 1),
                edge_h_dim,
                activations=(None, None),
                vector_gate=vector_gate,
            ),
        )
        self.conv = GVPConvLayer(
            node_h_dim,
            edge_h_dim,
            drop_rate=dropout,
            activations=(F.relu, None),
            vector_gate=vector_gate,
        )
        self.W_out = nn.Sequential(
            GVPLayerNorm(node_h_dim),
            GVP(
                node_h_dim,
                (C_width, 0),
                activations=(F.relu, None),
                vector_gate=vector_gate,
            ),
        )

    def build_edges(self, surface, verts):
        if self.connectivity == "mesh":
            edge_index = getattr(surface, "edge_index", None)
            if edge_index is None:
                raise RuntimeError(
                    "connectivity='mesh' needs surface.edge_index from the loader"
                )
            return edge_index
        from torch_geometric.nn import knn_graph, radius_graph

        batch = getattr(surface, "batch", None)
        if self.connectivity == "knn":
            return knn_graph(verts, k=self.k, batch=batch, loop=False)
        return radius_graph(
            verts,
            r=self.radius,
            batch=batch,
            max_num_neighbors=self.max_num_neighbors,
        )

    def forward(self, surface):
        verts = surface.verts.float()
        if self.use_normals:
            h = self.W_v((surface.x, surface.vnormals.float().unsqueeze(-2)))
        else:
            h = self.W_v(surface.x)

        edge_index = self.build_edges(surface, verts)
        edge_attr = self.W_e(edge_features(verts, edge_index))

        h = self.conv(h, edge_index, edge_attr)
        surface.x = self.W_out(h)
        return surface
