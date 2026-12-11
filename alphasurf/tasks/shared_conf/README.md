# Shared Hydra Configuration & Encoders

Hydra fragments shared across tasks live here (`config.yml` base hyperparameters, `blocks_zoo*.yaml`, `model_global_variables.yaml`, `encoder/`, `optimizer/`, `scheduler/`).

## `ProteinEncoderBlock`

Each `ProteinEncoderBlock` holds a `surface_encoder`, a `graph_encoder`, and a `message_passing` block. In `pronet_gvpencoder`, `gvp` refers to the surface-graph communication (`${gvp_comm}`), while the surface branch is `${diffusion_net}` and the graph branch is `${pronet_block}`.

## Surface GVP encoders (`SurfaceGVPBlock`)

- `network_utils/misc_arch/surface_gvp.py` (`SurfaceGVPBlock`) replaces `${diffusion_net}` with `${surface_gvp_knn}`, `${surface_gvp_radius}`, or `${surface_gvp_mesh}` to propagate vertices and features with `GVPConvLayer` over an explicit edge set instead of spectral operators.
- Select via `encoder=surf_gvp_{knn,radius,mesh}_pronet`.
- `knn` and `radius` build a 3D proximity graph over vertices per protein from `surface.batch` (point-cloud reading, as in S3F).
- `mesh` reads the triangulation's 1-ring from `surface.edge_index` (written by the loader so PyG offsets it per protein; `faces` is not offset).

## Cellular message passing (`CellularDiffusionBlock`)

- `encoder=pronet_gvpencoder_cells` (`network_utils/misc_arch/cellular.py`, `CellularDiffusionBlock`) follows each DiffusionNet block with one round of cellular messages over the patch graph's arcs and corners:
  - corners gather their arcs;
  - arcs gather their two patches and arcs sharing a corner;
  - patches gather their neighbours through the shared arc.
- Arc and corner states of width 64 carry over between blocks (embedded in the first block). The patch update's final layer is zero-initialized, so at init it computes `pronet_gvpencoder`.
- Requires `cfg_surface.patch_cells=true`.
- Parameter-matched control: `encoder=pronet_gvpencoder_wide` (`pronet_gvpencoder` with DiffusionNet MLPs of width 256: 5.90M params vs 5.92M with cells and 5.56M baseline).
- Design: `notes/cellular_message_passing.md`.

## dMaSIF encoders (`dMasifWrapper`, `AtomNet`)

- `encoder=dmasif_pronet_gvp` swaps `${diffusion_net}` for `${dmasif_block}` (`dMasifWrapper`), keeping `${gvp_comm}` and `${pronet_block}` (isolates the surface encoder difference vs `pronet_gvpencoder`).
- `encoder=dmasif_pronet_gvpencoder` pairs dMaSIF with `ConcurrentCommunication`.
- `dMasifWrapper` reads `verts`, `vnormals`, `batch`, and `x`, and estimates curvature with `triangles=None`, running on surfaces with no faces or operators (`SurfaceObject` leaves them `None`, PyG drops them, `SurfaceBatch` collates the result).
- Standard dMaSIF features are rotation-invariant and have no normal block; pass neither `+random_normal_rotation=true` nor `use_normal_feats` (`PinderPairModule._rotate_normals` rotates `surface.x[:, -3:]`, which would corrupt curvature).
- Exception — `encoder=dmasif_pronet_gvp_nocurv` on a `--features diffnet` cache: `surface.x` ends in `vnormals`, so on PINDER pass `+random_normal_rotation=true` (not `use_normal_feats=false`, because `precompute_dmasif_hks.py` writes `out.x` and drops the `features` holder that `drop_normal_feats` reads). Rotating that block alone is equivalent to rotating the chain since dMaSIF kernels, DiffusionNet operators, and ProNet relative coordinates are rotation-invariant.
- Faithful dMaSIF atom chemistry — `encoder=dmasif_pronet_gvp_atomchem`:
  - First block sets `atom_chem: true`, building `AtomNet` (`dmasif_utils/protein_surface_encoder.py`) over the 6-way atom one-hot (`atom_dims=6`) and concatenating its 6 learned channels + 10 raw curvatures onto the block input (`conv_in = model_hdim + 10 + 6`). Remaining blocks stay `nocurv` (atoms are embedded once at input).
  - Reads `surface.atom_xyz`, `surface.atom_types`, and `surface.n_atoms` written by `precompute_dmasif.py --atom-chem` (atoms within `ATOM_CONTEXT_RADIUS` 12 A of kept points, covering each point's 16 nearest); `dMasifWrapper.atom_features` rebuilds the atom batch vector from `n_atoms`.
  - Build cache: `OUT_NAME=dmasif_atomchem sbatch precompute_dmasif_jz.sh --atom-chem`.
  - Train: `MODE=disk SURFACE_DATA_DIR=<data>/dmasif_atomchem SURFACE_DIR=surfaces_patches GRAPH_DATA_DIR=<data>/dmasif`.
  - Note: this architecture still receives residue chemistry from the graph branch, so report it as AlphaSurf with dMaSIF's surface encoder and atom embedding rather than a standalone dMaSIF reproduction.
