import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from easydict import EasyDict

from .dmasif_utils.benchmark_models import dMaSIFConv_seg
from .dmasif_utils.geometry_processing import curvatures

# The cached clouds carry dMaSIF's own six-way atom one-hot (C, H, O, N, S, Se),
# not the 22 element types the rest of the codebase uses.
DMASIF_ATOM_TYPES = 6


class dMasifWrapper(nn.Module):
    def __init__(
        self,
        dim_in,
        dim_out,
        argdir,
        n_layers=None,
        knn=None,
        add_curvatures=True,
        atom_chem=False,
    ):
        super().__init__()
        with open(
            argdir, "r"
        ) as f:  # "alphasurf/alphasurf/tasks/shared_conf/config.yml"
            dmasifcfg = EasyDict(yaml.safe_load(f))
        self.args = dmasifcfg.model.dmasif
        self.curvature_scales = self.args.curvature_scales
        # dMaSIF normally re-estimates its own multi-scale curvatures and
        # concatenates them onto the input. With add_curvatures=False the conv
        # reads surface.x as given, so a run can hand it exactly the channels
        # the DiffusionNet branch gets and vary nothing but the encoder.
        self.add_curvatures = add_curvatures
        # dMaSIF embeds the 16 nearest atoms of every point once, at the input,
        # so only the first block of a stack sets this.
        self.atom_chem = atom_chem
        chem_dim = 0
        if atom_chem:
            from .dmasif_utils.protein_surface_encoder import AtomNet

            atom_args = EasyDict(dict(self.args))
            atom_args.atom_dims = DMASIF_ATOM_TYPES
            self.atom_net = AtomNet(atom_args)
            chem_dim = DMASIF_ATOM_TYPES
        conv_in = (
            dim_in
            + (2 * len(self.curvature_scales) if add_curvatures else 0)
            + chem_dim
        )
        self.orientation_scores = nn.Sequential(
            nn.Linear(conv_in, dim_out),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(dim_out, 1),
        )
        # Encoders that stack several blocks pass n_layers=1, so the dMaSIF
        # branch gets one conv per block like the DiffusionNet baseline does,
        # instead of args.n_layers convs inside every block.
        self.conv = dMaSIFConv_seg(
            self.args,
            in_channels=conv_in,
            out_channels=dim_out,
            n_layers=self.args.n_layers if n_layers is None else n_layers,
            radius=self.args.radius,
            knn=knn,
        )
        self.dim_out = dim_out

    def atom_features(self, surface):
        """dMaSIF's learned embedding of the sixteen nearest atoms of each point."""
        device = surface.verts.device
        n_atoms = surface.n_atoms.to(device).view(-1)
        atom_batch = torch.repeat_interleave(
            torch.arange(len(n_atoms), device=device), n_atoms
        )
        return self.atom_net(
            surface.verts,
            surface.atom_xyz.to(device),
            surface.atom_types.to(device),
            surface.batch,
            atom_batch,
        )

    def features(self, surface):
        """Estimates geometric and chemical features from a protein surface or a cloud of atoms."""
        if self.atom_chem:
            surface.x = torch.cat([surface.x, self.atom_features(surface)], dim=1)
        if not self.add_curvatures:
            return surface
        cached = getattr(surface, "cached_curvatures", None)
        if cached is None:
            P_curvatures = curvatures(
                surface.verts,
                triangles=None,
                normals=surface.vnormals,
                scales=self.curvature_scales,
                batch=surface.batch,
            )
            surface.cached_curvatures = P_curvatures
        else:
            P_curvatures = cached
        surface.x = torch.cat([surface.x, P_curvatures], dim=1)
        return surface

    def _dummy_transform(self, surface, out_dim):
        in_dim = surface.x.shape[-1]
        if in_dim == out_dim:
            return surface
        elif in_dim < out_dim:
            surface.x = F.pad(surface.x, (0, out_dim - in_dim))
        else:
            surface.x = surface.x[..., :out_dim]
        return surface

    def forward(self, surface):
        dummy_enc = False
        if dummy_enc:
            return self._dummy_transform(surface, self.dim_out)
        # Validate input
        if surface.verts is None or surface.verts.numel() == 0:
            raise ValueError("Surface vertices are empty or None")
        if surface.vnormals is None or surface.vnormals.numel() == 0:
            raise ValueError("Surface normals are empty or None")
        if surface.x is None or surface.x.numel() == 0:
            raise ValueError("Surface features are empty or None")

        surface = self.features(surface)

        weights = self.orientation_scores(surface.x)
        self.conv.load_mesh(
            xyz=surface.verts,
            normals=surface.vnormals,
            weights=weights,
            batch=surface.batch,
        )
        surface.x = self.conv(surface.x)
        return surface
