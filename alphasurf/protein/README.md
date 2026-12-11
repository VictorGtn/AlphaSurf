# Protein Data Pipeline (`alphasurf/protein/`)

Processes PDB structures into surfaces, residue graphs, atom graphs, operators, and features.

## Core Modules

- `features.py` — `Features` (PyG `Data` extension holding compact one-hot and expandable residue-to-atom features).
- `create_surface.py` — surface generation dispatching on `surface_method`.
- `create_operators.py` / `patch_operators.py` — DiffusionNet Laplacian and gradient operators, and spherical patch-graph operators.
- `surfaces.py` — `SurfaceObject` / `SurfaceBatch` (PyG `Data`/`Batch` subclasses holding verts, faces, operators, HKS; casts sparse operators for PyG batching).
- `graphs.py`, `residue_graph.py`, `atom_graph.py` — PDB parsing, atom radius tables, residue and atom graphs.
- `protein_loader.py` — unified `ProteinLoader` for disk-cached and on-the-fly modes. Fixed transform order: PDB parse -> atom noise -> mesh generation -> patch extraction -> mesh noise -> operator computation -> graph build -> feature expansion. Surfaces serialize to `.pt` (also `.npz`).
- `create_all.py` — factorized routine creating all representations.

## Surface Generation (`surface_method`)

`create_surface.py` dispatches on `surface_method`:

- **`alpha_complex`** -> `pdb_to_alpha_complex()` -> `cgal_alpha_algo2.compute_alpha_complex_algo2_from_atoms`.
- **`alpha_complex_wire`** -> `pdb_to_alpha_complex_wire()` -> `cgal_alpha_algo2_wire.compute_alpha_complex_algo2_wire_from_atoms`.
  - Tufted alpha complex plus SINGULAR edges (edges carrying no triangle) to bridge thin dumbbell necks.
  - Returns dict (`verts`, `faces`, `wire_edges`, `face_types`, `wire_only_verts`, `n_singular_edges`, `n_singular_edges_dropped`) in mesh vertex index space (endpoints resolved to tufted clones via the cell ring).
  - Build with `make cgal_alpha_algo2_wire` in `cgal_alpha_bindings/build` (`EXCLUDE_FROM_ALL`, imported optionally).
  - `SurfaceObject.from_verts_faces(wire_edges=...)` replaces `mesh_simplification` with `create_surface.filter_components_with_wire` (vertex-level components counting wires as links) and adds `create_operators.wire_laplacian_block` on top of cotan operators: `pdb_to_alpha_complex_wire` returns `wire_widths` (`2*pi*rho` via `create_surface.wire_neck_widths`), giving P1 stiffness `width/length` and lumped mass `width*length/2` per endpoint (`length/2` with `laplacian_eigenbasis(scale_wire_mass=False)`). Without widths: `1/length` and `length/2`.
  - Pocket branch (MaSIF-Ligand): `PatchExtractor.extract_patch(wire_edges=...)` picks the patch component counting wires as links and returns the kept vertex mask to crop and renumber wires and widths.
  - Wire-only vertices get zero normal and curvature via `wire_mask`; their 16 HKS channels stay (22 features total).
  - Neck-only filtering via `cfg_surface.wire_necks` (`create_surface.wire_joins_components`): `surface` keeps only wires (or chains over wire-only vertices) joining two different triangle components of the whole surface, dropping internal shortcuts and dead ends; `patch` applies the test to the extracted patch; `null` keeps every wire. PINDER `conf/config.yaml` defaults to `cfg_surface.wire_necks: surface` (pass `cfg_surface.wire_necks=null` for all wires).
  - With `cfg_surface.tufting=false`, runs `create_surface.untuft_with_wire` (merges coincident vertices, drops degenerate/repeated faces and wires) before `filter_components_with_wire`.
- **`msms`** -> `pdb_to_msms()`, wraps vendored MSMS binary and parses `.vert`/`.face`.
- **`edtsurf`** -> `pdb_to_edtsurf()`, expects `<parent>/EDTSurf/EDTSurf`; always runs with `-h 2` (outer surface only, no internal cavities). PINDER caches are suffixed `_h2`.
- **`nanoshaper`** -> `pdb_to_nanoshaper()`, expects `<parent>/nanoshaper-master/NanoShaper`, produces SES surfaces.
- **`patch_graph`** -> `ProteinLoader._generate_patch_graph_surface()`:
  - One node per exposed spherical patch from `cgal_patch_graph`; operators from `patch_operators.build_patch_operators` (`eigsh` on `L + 1e-8 I` against patch-area mass plus `1e-8 * mean`, `sigma=1e-8`).
  - `SurfaceObject.from_patch_graph(patch_graph, k_eig, min_area)` builds operators, geometry features, and per-patch attributes (loader adds atom chemistry; MISATO uses geometry only).
  - `compute_patch_graph_from_atoms` builds directly from CGAL `Fixed_alpha_shape_3` in double precision with exact predicates (~10 ms on top of 30 ms alpha complex for 3k atoms). `exact=True` (`precompute_patch_graphs.py --exact`) uses SBL's exact spherical kernel (~10 s/protein). Both agree to 2e-9 A^2 across MaSIF.
  - Per-node geometry features (23): log patch area, exposed sphere fraction, log boundary-to-area ratio, arc-length-weighted signed junction angle (negative = concave), 16 HKS channels (`surfaces.compute_HKS`), and 3D patch normal (`+cfg_surface.patch_use_shape_feats=false` omits the 4 patch shape features, leaving 19 = 16 HKS + 3 normals; `+cfg_surface.use_normal_feats=false` drops normals for meshes and patch graphs via `ProteinLoader._expand_surface_features`, giving 20 patch / 19 mesh features). Chemistry adds element one-hot (12), hydrophobicity, and optional partial charge.
  - Sliver removal: `on_fly.patch_min_area` (default 0; launchers: `MIN_AREA=1.0`) Kron-reduces patches below that area (A^2) out of `L`, spreads their mass, refits gradients, and returns `kept_patches`.
  - Multi-border splitting: `split_borders=True` (`splitting::Splitter` in `cgal_patch_graph.cpp`) cuts patches with >=2 boundary cycles by planes through the sphere centre (+1% nodes/time, `scripts/patch_split_benchmark.py`). Enable via `on_fly.patch_split_borders` (MaSIF: `SPLIT_BORDERS=true`, bypasses unsplit cache) or `cfg_surface.patch_split_borders=true` (MISATO/PINDER).
  - Cell complex (direct construction, requires `min_area=0`): returns `patch_cycle_count`, `arc_patch`, `arc_corner` (-1 for full circles), `arc_length`, `arc_sweep`, `arc_is_cut`, `corner_point` (`SurfacePatchGraph.cells`). `patch_cells.patch_cell_complex` computes 7 arc features and 6 corner features; `SurfaceObject.from_patch_graph(..., cells=True)` attaches `arc_patch_index`, `arc_corner_index`, `arc_pair_index`, `arc_pair_corner`, `arc_attr`, `corner_attr` with per-protein offsetting in `SurfaceObject.__inc__`. Enable via `cfg_surface.patch_cells=true`.
  - Design & history: `notes/patch_gradient_collapse.md`, `notes/ball_diffusion_patch_graph.md`.

Post-processing clusters triangles to drop disconnected fragments (`cluster_triangles_by_vertex_sharing`: vertex-sharing for `alpha_complex`, edge-sharing for `msms`) and repairs the mesh. Alpha-complex surfaces require `cpp_curvature` for curvatures and normals.

## Feature & Operator Ablation Flags

- **`+cfg_surface.zero_feats=true`**: zeroes `surface.x` after loading in both disk and on-the-fly modes across all tasks, keeping tensor widths and architecture unchanged.
- **`+cfg_surface.skip_operators=true`**: builds mesh and normals without spectral operators (`mass`, `L`, `evals`, `evecs`, `gradX`, `gradY` left unset; `get_geom_feats` emits 16 zero HKS columns, keeping curvature/shape-index/normals identical and width 22). Cuts PINDER alpha loading from 818 ms to 221 ms (eigensolve is 53%, operators 66%; `scripts/outputs/stage_benchmark_pinder_1956582/alpha/`). Use with point-cloud surface encoders (`surf_gvp_knn_pronet`, `surf_gvp_radius_pronet`, `dmasif_*`), not DiffusionNet or S3F.

## Residue Graph & Side-Chain Features

- `graph.x` has 31 columns: hydrophobicity (1), residue one-hot (21), DSSP secondary-structure one-hot (9). Neither CBIO nor Jean Zay `atomsurf` has `mkdssp`, so DSSP columns are constant (unknown) in all runs.
- `cfg_graph.use_side_chain_embs=true` appends ProNet side-chain torsions (sin/cos of chi1-chi4, `residue_graph.side_chain_embs`) as 8 extra columns in both disk and on-the-fly modes (`ProteinLoader._append_side_chain_embs`).
- ProNet reads `graph.x` and N/CA/C coordinates in `misc_features["pronet_features"]` (computing C-alpha spherical coordinates and backbone Euler angles on the fly).
