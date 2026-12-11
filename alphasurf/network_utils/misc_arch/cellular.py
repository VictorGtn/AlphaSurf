"""Cellular message passing over the patches, arcs and corners of a patch graph.

After a DiffusionNet block on the patches, one round of CW-network messages
(Bodnar et al., 2021) runs over the cell complex of
`alphasurf.protein.patch_cells`, in order:
- each corner gathers its arcs;
- each arc gathers its two patches and the arcs sharing one of its corners,
  through that corner;
- each patch gathers its neighbouring patches, through the arc they share.

Arc and corner states live on the surface between blocks. The block with
`embed_cells` starts them from the arc and corner features, so it comes first.
The last layer of the patch update starts at zero: at initialisation the block
returns the DiffusionNet output.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_scatter import scatter_add

from alphasurf.protein.patch_cells import ARC_FEATURES, CORNER_FEATURES


def update_mlp(in_dim, out_dim, dropout):
    return nn.Sequential(
        nn.LayerNorm(in_dim),
        nn.Linear(in_dim, out_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(out_dim, out_dim),
    )


class CellularDiffusionBlock(nn.Module):
    def __init__(
        self, diffusion, C_width=128, cell_width=64, embed_cells=False, dropout=0.1
    ):
        super().__init__()
        self.diffusion = diffusion
        self.embed_cells = embed_cells
        if embed_cells:
            self.arc_embed = nn.Linear(ARC_FEATURES, cell_width)
            self.corner_embed = nn.Linear(CORNER_FEATURES, cell_width)
        self.corner_update = update_mlp(2 * cell_width, cell_width, dropout)
        self.patch_to_arc = nn.Linear(C_width, cell_width)
        self.arc_message = nn.Sequential(
            nn.Linear(2 * cell_width, cell_width), nn.ReLU()
        )
        self.arc_update = update_mlp(3 * cell_width, cell_width, dropout)
        self.patch_message = nn.Sequential(
            nn.Linear(C_width + cell_width, C_width), nn.ReLU()
        )
        self.patch_update = update_mlp(2 * C_width, C_width, dropout)
        nn.init.zeros_(self.patch_update[-1].weight)
        nn.init.zeros_(self.patch_update[-1].bias)

    def forward(self, surface):
        surface = self.diffusion(surface)
        x = surface.x
        if self.embed_cells:
            if getattr(surface, "arc_attr", None) is None:
                raise RuntimeError(
                    "CellularDiffusionBlock needs the cell complex; set "
                    "cfg_surface.patch_cells=true"
                )
            arc = self.arc_embed(surface.arc_attr)
            corner = self.corner_embed(surface.corner_attr)
        else:
            arc, corner = surface.arc_h, surface.corner_h

        arc_of_corner, corner_of_arc = surface.arc_corner_index
        gathered = scatter_add(
            arc[arc_of_corner], corner_of_arc, dim=0, dim_size=len(corner)
        )
        corner = corner + self.corner_update(torch.cat((corner, gathered), dim=-1))

        first, second = surface.arc_patch_index
        from_patches = self.patch_to_arc(x[first] + x[second])
        source, target = surface.arc_pair_index
        messages = self.arc_message(
            torch.cat((arc[source], corner[surface.arc_pair_corner]), dim=-1)
        )
        from_arcs = scatter_add(messages, target, dim=0, dim_size=len(arc))
        arc = arc + self.arc_update(torch.cat((arc, from_patches, from_arcs), dim=-1))

        neighbor = torch.cat((second, first))
        receiver = torch.cat((first, second))
        messages = self.patch_message(torch.cat((x[neighbor], arc.repeat(2, 1)), dim=-1))
        from_neighbors = scatter_add(messages, receiver, dim=0, dim_size=len(x))
        surface.x = x + self.patch_update(torch.cat((x, from_neighbors), dim=-1))
        surface.arc_h = arc
        surface.corner_h = corner
        return surface
