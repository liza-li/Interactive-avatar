# Interactive Avatar Comparison

Interactive, side-by-side comparison of animatable human-avatar reconstructions
on the **XHuman** benchmark. The page pairs our method (**LESA**) with five
baselines — **D3Human**, **ExAvatar**, **SplattingAvatar**, **iHuman** and
**SCARF** — and lets you orbit a shared camera, switch subjects and poses, and
inspect each method in the representation it actually produces.

Live site: <https://liza-li.github.io/Interactive-avatar/>

## What you can do

- Switch between baselines in the left panel while LESA stays in the right panel.
- Change subject (`00021`, `00036`) and pose (Take 10 frame 11 or frame 31).
  All methods use the **same subject, frame and world frame**. A canonical pose is
  deliberately not shown because each codebase defines it differently.
- Orbit, zoom and pan either viewport. Cameras are synchronized by default;
  uncheck **Sync cameras** to inspect the two independently.
- Toggle **Appearance** (the method's colour output) and **Geometry** (neutral
  surface + optional wireframe).
- Enable auto-rotation for a turntable view.
- The current subject, pose and baseline are written to the URL, so a view can be shared.

## Representations and provenance

Every panel carries a provenance badge. "Native" assets come directly from the
method's representation; "derived" assets are explicit surfaces extracted from an
implicit representation for display, and are labelled as such.

| Method | Native representation | Asset shown on the page | Provenance |
|---|---|---|---|
| **LESA** (ours) | Explicit layered body + garment surfaces with learned per-vertex colour | Vertex-coloured triangle mesh (base + garment) | Native |
| **D3Human** | Fixed-topology body + cloth mesh; view-independent neural albedo in canonical space | Posed mesh with the canonical albedo baked to vertices | Geometry native, colour baked |
| **ExAvatar** | One 3D Gaussian per upsampled SMPL-X vertex, driven by a pose-conditioned network | Posed 3D Gaussians (SH0) exported from the network | Native |
| **SplattingAvatar** | 3D Gaussians embedded on SMPL-X triangles | Posed 3D Gaussians (SH0) after embedded deformation | Native |
| **iHuman** | Animatable 3D Gaussians | Posed 3D Gaussians (SH0) exported per frame | Native |
| **SCARF** | Hybrid explicit body mesh + implicit NeRF clothing field | Extracted clothing surface with baked colour; no native explicit garment mesh exists | Derived |

D3Human and SCARF do not have a native browser-ready explicit appearance asset.
For D3Human, geometry is the native mesh; its canonical neural albedo is sampled
once per vertex (the eval renderer also outputs `kd` directly). For SCARF, the
garment lives in a NeRF field; the displayed surface is extracted for the page
and should not be read as the method's native rendering quality.

Meshes are displayed with baked vertex colour (unlit) so that the comparison does
not add a second lighting model. Gaussian splats use SH degree 0, matching the
TAvatar viewer's convention and the exported native attributes.

## Assets

Web assets live under `assets/data/<method>/<subject>/<pose>/`:

```
surface.ply   vertex-coloured mesh (mesh methods, SCARF derived surface)
splats.ply    INRIA 3DGS PLY, SH0 (Gaussian methods)
geometry.ply  tracked mesh for geometry/wireframe mode (Gaussian methods)
```

`assets/manifest.json` is the single source of truth for methods, subjects,
poses, provenance labels and per-asset bounding boxes. The viewer reads it at
load time; adding a method or subject does not require touching `app.js`.

Assets are generated from the trained checkpoints by the scripts in `scripts/`
(see below) and are committed with the site so GitHub Pages can serve them
directly. The raw `.pt`/`.pth` checkpoints are never uploaded.

## Reproduction

All exporters write to `staging/`, then `build_web_assets.py` normalises and
copies them into `assets/data/` and fills in bounding boxes.

| Step | Command (environment) |
|---|---|
| LESA meshes | `sbatch scripts/export_lesa.sbatch "00021 00036" 1` (`2dts`) |
| D3Human meshes | `sbatch scripts/export_d3human.sbatch "00021 00036"` (`d3human`) |
| ExAvatar Gaussians | `sbatch scripts/export_exavatar.sbatch "00021 00036"` (`exavatar`) |
| SplattingAvatar Gaussians | `sbatch scripts/export_splattingavatar.sbatch "00021 00036"` (`splatting`) |
| iHuman Gaussians | `sbatch scripts/export_ihuman.sbatch "00021 00036"` (`ihuman`) |
| SCARF surfaces | `sbatch scripts/export_scarf.sbatch "00021 00036"` (`scarf`) |
| SCARF 00036 regeneration | `sbatch scripts/regenerate_scarf_00036.sbatch` (`scarf`) |
| Normalise + manifest | `python scripts/build_web_assets.py --staging staging` (`2dts`) |

The exporters reuse each project's own evaluation setup and checkpoint. They are
additive: no model code is modified. SCARF's existing 00036 eval meshes predate
its retrained hybrid checkpoint, so `regenerate_scarf_00036.sbatch` re-runs the
geometry branch before exporting. See `docs/export-feasibility.md` for the
per-method investigation and `docs/tavatar-analysis.md` for the TAvatar
reproduction analysis.

## Adding a method or subject

1. Export assets for the new subject/method into
   `staging/<method>/<subject>/<pose>/{surface,splats,geometry}.ply`.
   Pose ids follow `take10-f000011`, `take10-f000031` (add new frames to
   `assets/manifest.json` if needed).
2. Add a method entry (or subject/pose entries) to `assets/manifest.json`.
   Required fields: `id`, `name`, `appearanceKind` (`mesh` or `splats`),
   `provenance`, `badge`, `representationLabel`, `representationNote`, and
   `assets.<subject>.<pose>` paths.
3. Run `scripts/build_web_assets.py` to copy assets, subsample splats and attach
   bounding boxes.
4. Reload the page. The method appears in the baseline dropdown automatically.

## Deployment

The site is static and has no build step: plain HTML, CSS and ES modules, with
three.js and GaussianSplats3D vendored under `assets/vendor/`. GitHub Pages
serves the repository root of `main`.

```
# local preview
python -m http.server 8000
# open http://localhost:8000/
```

The `.nojekyll` file keeps GitHub Pages from filtering the vendored assets.

## Layout

```
index.html                 page shell and UI
assets/css/style.css       styling
assets/js/app.js           manifest-driven two-panel viewer
assets/data/               exported web assets (per method/subject/pose)
assets/manifest.json       methods, subjects, poses, provenance, bboxes
assets/vendor/             three.js + GaussianSplats3D (MIT)
scripts/                   exporters, staging/build utilities, sbatch jobs
docs/                      TAvatar analysis, export feasibility, asset notes
```

## Credits

- Gaussian splat rendering: [GaussianSplats3D](https://github.com/mkkellogg/GaussianSplats3D) (MIT).
- Mesh rendering: [three.js](https://threejs.org) (MIT).
- Interaction design and asset-switching model inspired by the
  [TAvatar project page](https://hailin545.github.io/tavatar/).
- Reconstructions were produced with the authors' released code. Please cite the
  original papers when referring to a method.
