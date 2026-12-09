# TAvatar project page: verified implementation analysis

This note records what the [TAvatar project page](https://hailin545.github.io/tavatar/)
actually does, based on its served HTML, its two public source repositories, and a
sample of its hosted assets. It separates verified facts from inferences.

## 1. Page architecture

| Layer | Verified detail |
|---|---|
| Project page | `HaiLin545/tavatar` (GitHub Pages at `/tavatar/`), a Vite single-page site. The served HTML loads `/tavatar/assets/main-B6AKmcG-.css` and a Font Awesome kit. |
| Interactive viewer | A **separate** Vite app, `HaiLin545/tavatar-gaussian-viewer`, served at `/tavatar-gaussian-viewer/` and embedded twice via `<iframe>` on the project page. |
| 3D rendering | The viewer vendors [GaussianSplats3D](https://github.com/mkkellogg/GaussianSplats3D) (mkkellogg) inside `viewer/`, with three.js as the scene graph (`three: ^0.177.0` in `package.json`). |
| Mesh loading | three.js `OBJLoader` (`import { OBJLoader } from "three/addons"` in `src/main.js`). |
| Deployment | Vite build (`vite base: "/tavatar-gaussian-viewer/"`), published to GitHub Pages. |

The project page's iframes both point at URLs such as:

```
https://hailin545.github.io/tavatar-gaussian-viewer/?method=ihuman&subject=male-3-casual&pose=da_pose_smpl&rand=false&folder=tavatar
https://hailin545.github.io/tavatar-gaussian-viewer/?method=tavatar&subject=male-3-casual&pose=da_pose_smpl&rand=false&folder=tavatar
```

In other words, the page itself is a thin shell around two independent viewer
instances. The two iframes do **not** share camera state; each has its own mouse
controls. (Verified by search: the viewer bundle has no `postMessage`/storage-based
camera bridge, and `src/main.js` creates one `GaussianSplats3D.Viewer` per iframe.)

## 2. Asset formats

The viewer's `src/getPath.js` maps `(method, subject, pose)` to a PLY and an OBJ.
For the TAvatar/iHuman-style folder layout the paths are:

```
assets/folders/<folder>/people_snapshot/<subject>/predict_20/<pose>/gaussians.ply
assets/folders/<folder>/people_snapshot/<subject>/predict_20/<pose>/gaussians_rand.ply
assets/folders/<folder>/people_snapshot/<subject>/predict_20/<pose>/mesh.obj
```

(`folder` is forced to `tavatar` for TAvatar and `baseline` for iHuman; GART and
GoM use other trees, and GoM has no mesh.)

A sample asset extracted from the viewer repository's asset commit
(`be72217`, `public/assets/.../female-3-casual/predict_20/aist_demo/`):

```
gaussians.ply  -> 3,747,487 bytes, 55,104 Gaussians
  ply / binary_little_endian 1.0
  properties: x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0..2 rot_0..3
mesh.obj       -> 1,975,036 bytes, 27,554 vertices / 55,104 faces, no vertex colours
gaussians_rand.ply -> same size as gaussians.ply (random-colour variant)
animate.mp4    -> present in the asset tree but not used by the viewer
```

Key properties, confirmed from the binary header:

- **Standard INRIA 3DGS PLY**, SH degree **0 only** (17 float32 values per
  Gaussian: position, normal, DC colour, opacity logit, log-scale, quaternion).
- Assets are pre-exported **per pose**; there is no runtime deformation or
  animation in the viewer.
- The OBJ is untextured geometry, used for a white solid surface and a black
  wireframe overlay. Appearance comes entirely from the Gaussian PLY.
- Coordinate scale is metres, roughly root-centred (sample bounds
  x [-0.89, 0.72], y [-1.03, 0.77], z [-0.26, 0.22]); mesh and Gaussians share
  the frame.
- Hosted asset sizes are a few MB per pose (e.g. 3.7 MB PLY, 2.0 MB OBJ; some
  baseline PLYs measured 5.6–15 MB).

## 3. Viewer behavior (`tavatar-gaussian-viewer/src/main.js`)

- Reads `method`, `subject`, `pose`, `rand`, `folder` from the URL; writes them
  back with `history.replaceState`.
- Creates a three.js scene with a white background and several directional /
  point lights for the OBJ mesh. Adds a `GaussianSplats3D.Viewer` with
  `threeScene: scene`, `sphericalHarmonicsDegree: 0`,
  `sharedMemoryForWorkers: false`.
- Loads the PLY with `addSplatScene(plyName, { progressiveLoad: false, rotation })`
  and the OBJ with `new OBJLoader().load(meshPath, ...)`.
- **Pose switching = full scene reload**: changing method/subject/pose disposes the
  viewer and re-runs `initScene()` with new URLs. This is why their pose list is a
  fixed enumeration of pre-exported assets.
- Camera: `initialCameraPosition` / `initialCameraLookAt` are hard-coded per
  pose in `getPath.js`; a per-method/per-pose quaternion rotation is applied to
  the splat scene (e.g. `[0, 0, -1, 0]`, i.e. 180° about z).
- Auto-rotate is implemented manually in `requestAnimationFrame`: it keeps a
  centre point from `controls.target`, a radius and an angle, and repositions the
  camera each frame. Orbit/pan/zoom come from the library's built-in controls.
- Display modes: `3DGS`, `3DGS-Ellipsoid` (library debug ellipsoids), `Mesh`
  (white solid), `Mesh-Frame` (black wireframe), and a `Combo` of ellipsoids +
  wireframe. Mesh options are disabled when a method has no OBJ (GoM).
- Random colour is a separate pre-exported PLY, not computed at runtime.

## 4. Reproduced strategy for this site

We keep the essential experience but adapt it to a heterogeneous set of methods:

1. **Same interaction model.** Two side-by-side viewports, drag-orbit, wheel-zoom,
   right-drag-pan, pose/subject switching, auto-rotate, reset. Assets are
   pre-exported per pose, as in TAvatar.
2. **True camera synchronization.** Instead of two independent iframes, both
   panels share one orbit state (with a sync toggle), so a pose or viewpoint can
   be compared exactly. All assets use the same world frame (XHuman metres,
   y-up), so no per-panel alignment is needed.
3. **Representation-faithful rendering.** 3DGS methods are rendered as Gaussian
   splats with GaussianSplats3D (SH0, same as TAvatar). Mesh-based methods are
   rendered as vertex-coloured triangle meshes with three.js. SCARF's NeRF
   clothing is shown as an explicitly **derived** extracted surface and labelled
   as such.
4. **Static, no-build deployment.** three.js and a prebuilt GaussianSplats3D
   module are vendored; the site is plain HTML/CSS/ES modules and works from
   GitHub Pages without a bundler. Assets live under `assets/data/` with a JSON
   manifest that drives both panels.

Differences from TAvatar, all deliberate:

- TAvatar's two viewers are independent iframes; ours are synchronized panels in
  one page.
- TAvatar uses only Gaussian splats for appearance (plus untextured OBJ geometry);
  we must also show mesh-native methods, so mesh rendering is a first-class path.
- TAvatar stages assets outside the source repository; we commit web-optimised
  assets with the site and document the exporters.
