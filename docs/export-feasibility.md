# Export feasibility report

Goal: put six avatar methods into one interactive page with a fair comparison —
same subject, same frame, same world frame, same camera. This report records what
each method actually produces, what was exported, and what had to be derived.

## Comparison protocol

- **Subjects:** the six paper subjects `00016`, `00017`, `00021`, `00035`,
  `00036`, `00086` (3 male + 3 female). All six have checkpoints for every method.
- **Poses:** two subject-specific test frames, chosen from each subject's test
  take to face the camera:
  `00016` Take7 11/17, `00017` Take10 11/21, `00021` Take10 11/31,
  `00035` Take10 11/31, `00036` Take10 11/31, `00086` Take3 66/90.
  Every method is evaluated on the same subject/frame.
- **World frame:** XHuman world coordinates — metres, +Y up, origin on the floor
  near the root. Verified by comparing posed meshes from LESA, D3Human, iHuman,
  ExAvatar and SCARF at a reference frame (48): bounding boxes agree to a few centimetres, and
  all methods' rendered/geometry metrics are computed without alignment.
- **No canonical pose in the page.** Each codebase defines its canonical pose
  differently: SCARF's canonical body abducts the hips by ±30°, ExAvatar's
  internal canonical is a "big pose" rather than SMPL-X zero, and LESA's
  canonical is its own A-pose. Comparing those would compare poses, not methods.
  Posed test frames are exactly shared and are the honest choice.

## Summary

| Method | Native appearance | Native geometry | What the page shows | Provenance |
|---|---|---|---|---|
| **LESA** | Per-vertex colour on explicit base + garment surfaces | Explicit layered meshes | Vertex-coloured posed mesh | Native |
| **D3Human** | Canonical-space neural albedo (`kd`), view-independent | Fixed-topology 268k-vertex mesh | Posed mesh + albedo baked to vertices | Geometry native, colour baked |
| **ExAvatar** | 41,866 3D Gaussians predicted by a triplane/MLP | Gaussian centres = tracked vertex positions | Posed 3DGS PLY, SH0 | Native |
| **SplattingAvatar** | 173k–302k mesh-embedded 3D Gaussians | Embedded on SMPL-X triangles | Posed 3DGS PLY, SH0 | Native |
| **iHuman** | 83,632 3D Gaussians (one per template face, SH degree 2) | Posed carrier mesh (41,853 verts) | Posed 3DGS PLY, SH0 + carrier mesh | Native (SH truncated) |
| **SCARF** | Coarse NeRF clothing field + body colour SIREN | Extracted marching-cubes cloth + body mesh | Derived mesh + baked vertex colour | Derived |

All 3DGS assets are exported as standard INRIA PLY with 17 float32 fields
(position, normal, SH DC, opacity logit, log-scale, quaternion), SH degree 0.
Mesh assets are binary PLY with `uchar` RGB vertex colours. The viewer treats
mesh colours as display-referred sRGB (three.js `PLYLoader`).

## LESA (ours)

**Representation.** Explicit triangle surfaces for body and garment with learned
per-vertex SH-DC colour and pose-dependent deformation. The checkpoint
(`lesa_iter030000.pt`) contains connected garment geometry and the layered
forward pass.

**Export.** The existing `test_avatar.py` already writes layered, vertex-coloured
posed meshes when `--save-type mesh` is used
(`save_posed_layer_meshes` → `human_posed.ply`, base + garment merged, 70,785
verts / 140,417 faces for subject 00021). We re-ran the official test flow on a
GPU for both subjects and copied the frame-11/31 outputs. Canonical meshes
already existed under `eval/iter_030000/` but are not used, for the pose
consistency reason above.

**Fidelity.** Native geometry and native colours; no bake, no approximation
beyond merging the two layers into one PLY for the viewer. Rendered unlit.

**Limitations.** Garment is a single-layer shell; the viewer does not reproduce
LESA's occlusion/coverage rasterizer exactly, so small self-intersections at the
waist/shoulders may be visible.

## D3Human

**Representation.** A fixed-topology body + cloth mesh (268,572 vertices /
533,797 faces, from `processsplit_cloth0/merge_body_cloth.obj`) deformed by a
learned non-rigid offset plus SMPL-X LBS. Appearance is a view- and
pose-independent neural albedo field (`MLPTexture3D`, tiny-cuda-nn hash grid +
MLP) queried in canonical space; the eval renderer forces `bsdf='kd'` and outputs
`kd` directly, so there is no lighting term to reproduce.

**Export.** The posed mesh PLYs already exist for every test frame and have
exactly the same face array and vertex ordering as the canonical mesh. We reuse
the official `eval_xhuman.py` setup and, for each requested frame, sample `kd` at
the canonical (pre-LBS) vertices once, then write the posed vertices with that
per-vertex colour array. Linear `kd` is encoded to sRGB for three.js.

**Fidelity.** Geometry is exactly the native posed mesh. Colour is a per-vertex
sample of the same field the renderer integrates per pixel; because the field is
low-frequency (~2 cm) relative to vertex spacing (~3 mm), the difference is
small. It is still a bake, hence labelled "native mesh · baked colour".

**Limitations.** ~268k vertices and 534k faces per pose (~11 MB binary PLY). The
appearance field was trained on the split-stage marchers and applied to the
remeshed topology, so colour alignment is approximate — the same approximation
the official eval makes. No view-dependent effects exist to lose.

## ExAvatar

**Representation.** One Gaussian per upsampled SMPL-X vertex (41,866), predicted
by a triplane and pose-conditioned MLPs. The checkpoint stores networks and
per-frame SMPL-X parameters, not Gaussian attributes; colour is a 3-channel RGB
MLP (no SH, no view direction), opacity is constant 1, rotation is identity.

**Export.** A standalone script loads the checkpoint through the official
`Tester`, selects `Take10/11` and `Take10/31`, runs `human_gaussian`, and writes
`assets_refined` as an INRIA PLY:
`f_dc = (rgb - 0.5) / C0`, opacity logit `10.0` (sigmoid ≈ 0.99995), log of the
predicted scales, identity quaternion. Posed centres are already in the XHuman
world frame (LBS includes the dataset translation), so no transform is applied.

**Fidelity.** Native Gaussians, SH0 (ExAvatar has no higher-order SH), native
colour activation inverted correctly for the PLY convention. Mesh PLY is written
from the same refined centres with the upsampled topology and is used only for
the geometry/wireframe mode.

**Limitations.** ExAvatar's released code uses the male SMPL-X body for all
subjects by design; subject 00021/00036 are female in the dataset. This is the
method's official configuration, not an export choice.

## SplattingAvatar

**Representation.** 3D Gaussians embedded on SMPL-X triangles
(`point_cloud.ply` + `embedding.json`). At canonical, the shipped PLY is directly
usable. At a pose, centres are barycentric combinations of posed vertices plus a
depth offset, rotations are composed with per-vertex frame rotations, and scales
are modulated by face-area change (`with_mesh_scaling`).

**Export.** The exporter loads the model with the official config, finds the
exact `Take10` frames in `frame_meta`, calls `update_to_posed_mesh`, and writes
standard PLY fields:
`xyz=get_xyz`, `rotation=get_rotation`, `scale=log(get_scaling)` (compensating
the face-area factor that the stock `save_ply` omits), raw `_opacity` logit,
SH DC, zero normals. The tracked posed mesh (`mesh_info`) is written as the
geometry asset.

**Fidelity.** Native posed Gaussians, SH0 as trained. Stock PLY convention.
Residual risk is only the stock writer's scale issue, which this exporter
compensates.

**Limitations.** 173k (00021) / ~198k (00036) Gaussians before web subsampling;
we keep the most opaque ~90k per asset to bound page weight.

## iHuman

**Representation.** 83,632 animatable Gaussians, one per face of an upsampled
SMPL-X template, with a learned displacement field, LBS, per-face opacity and
scale, and SH degree 2. The per-frame test mesh PLY is the carrier surface
(41,853 vertices) with colours obtained by averaging each face's SH DC onto its
vertices — not a Gaussian splat asset.

**Export.** A wrapper patches `NeRFModel.test_step` so that, for frames 11 and
31 only, it calls the deformer directly and writes a standard 3DGS PLY:
centres = per-face posed barycentres, opacity = logit of the activated opacity,
scale = log of the activated scales, rotations = predicted world-frame
quaternions, `f_dc` = SH coefficient 0. The carrier mesh is written with
`_write_mesh_ply` using the model's vertex colours.

**Fidelity.** The splats are the actual rendering primitives. We truncate SH
degree 2 to degree 0 so all Gaussian methods share one viewer configuration and
asset budget; this drops view-dependent highlights. Labelled accordingly.

**Limitations.** SH truncation; no independent garment layer (clothing is a
displaced body surface).

## SCARF

**Representation.** Hybrid: an explicit high-resolution body mesh plus an
implicit canonical NeRF clothing field (density + view-independent RGB for this
checkpoint; the fine network is dead at the saved step). There is **no native
explicit garment mesh**, and no native splat asset.

**Export.** We reuse the evaluation's derived assets:
- `canonical/cloth.ply`: marching-cubes iso-surface of the coarse NeRF,
  117,976 verts / 235,940 faces, after the DeRF canonical displacement.
- `canonical/body.ply`: 38,705-vert high-res body.
- `test/Take10/mesh/mesh-f00011.ply`: already-posed world-space mesh,
  cloth vertices first (117,976), body vertices second (38,705).

Colour is baked from the same fields used at render time: the coarse NeRF RGB at
the canonical cloth vertices, and the body colour SIREN (`mlp_tex`) at the
canonical body vertices. The two colour arrays map to every posed frame by
vertex order.

**Fidelity.** This is a **derived** asset and is labelled "Derived surface" on the
page. It is not SCARF's native rendering. The clothing geometry is a smoothed
256³ marching-cubes extraction (≈7.4 mm grid at threshold 50), with ~15%
degenerate faces, duplicate vertices, small debris components, and some
cloth/body interpenetration at openings. The baked colour is a direct field
sample, not the volumetric integral, so shading cues differ from the official
NeRF render.

## Canonical garment mode

The right ELSA panel can switch from the posed avatar to the subject's canonical
garment. Each asset is `eval/iter_030000/garment_canonical.ply`: the learned
connected garment geometry and per-vertex colour, with no LBS, target pose or
pose-dependent deformation applied. The garment is displayed at the current
avatar's body location (translation only) and yawed to the capture view so it
faces the camera; its canonical shape and metric scale are unchanged. The left
baseline panel always shows the full posed body, and the two panels keep sharing
one camera and URL state.

**Why not animation or video?** A per-frame mesh sequence (150 × 5.95 MB) or a
skinned glTF would be heavier and still derived. The page uses two posed frames
and labels the provenance; videos remain the faithful way to judge SCARF's
appearance.

## Web optimisation

- Gaussian assets: keep the most opaque 90k Gaussians; standard SH0 PLY. ExAvatar
  has only 41,866 and is kept whole.
- Mesh assets: binary PLY with uint8 vertex colours; LESA 2.8 MB, D3Human ~11 MB,
  SCARF ~9 MB per pose after dropping duplicate colour copies.
- The site vendors three.js and GaussianSplats3D and needs no build step; assets
  are committed under `assets/data/` and described by `assets/manifest.json`.
- Checkpoints (`.pt`, `.pth`, `.tar`, `.ckpt`) are never committed.

## Verification status

- Posed coordinate alignment across methods was checked numerically on existing
  reference-frame meshes (all in XHuman world coordinates; bounding boxes agree).
- LESA, ExAvatar, SplattingAvatar and iHuman exports were produced by running the
  official checkpoints; D3Human and SCARF exports reuse official eval outputs and
  fields. Visual validation of every panel is done via headless-browser
  screenshots of the built page. The per-method exporters deliberately reuse the
  official evaluation code paths rather than reimplementing deformation.
