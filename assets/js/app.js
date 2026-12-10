import * as THREE from 'three';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { DropInViewer, SceneRevealMode } from '@mkkellogg/gaussian-splats-3d';

const MANIFEST_URL = 'assets/manifest.json';
const FOV = 38;

const state = {
  manifest: null,
  subject: null,
  pose: null,
  baselineMethod: null,
  mode: 'appearance', // appearance | geometry
  wireframe: false,
  syncCameras: true,
  autoRotate: false,
  reframeOnLoad: true,
  elsaMode: 'avatar', // avatar | garment
};

const els = {
  subject: document.getElementById('subject-select'),
  pose: document.getElementById('pose-select'),
  method: document.getElementById('method-select'),
  modeAppearance: document.getElementById('mode-appearance'),
  modeGeometry: document.getElementById('mode-geometry'),
  wireframe: document.getElementById('wireframe-toggle'),
  sync: document.getElementById('sync-toggle'),
  rotate: document.getElementById('rotate-toggle'),
  reset: document.getElementById('reset-view'),
  elsaAvatar: document.getElementById('elsa-avatar'),
  elsaGarment: document.getElementById('elsa-garment'),
};

const plyLoader = new PLYLoader();

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

function setOverlay(panel, message, kind = 'loading') {
  const overlay = panel.overlay;
  overlay.hidden = false;
  overlay.classList.toggle('error', kind === 'error');
  overlay.querySelector('.spinner').style.display = kind === 'error' ? 'none' : '';
  overlay.querySelector('.overlay-text').innerHTML = message;
}

function hideOverlay(panel) {
  panel.overlay.hidden = true;
  panel.overlay.classList.remove('error');
}

function assetFor(method, subjectId, poseId) {
  return method.assets?.[subjectId]?.[poseId] || null;
}

function urlFor(path) {
  if (!path) return null;
  return new URL(path, document.baseURI).href;
}

function shortPath(path) {
  if (!path) return '';
  return path.replace(/^assets\//, 'assets/');
}

/* ------------------------------------------------------------------ */
/* Shared orbit camera                                                 */
/* ------------------------------------------------------------------ */

class OrbitState {
  constructor() {
    this.target = new THREE.Vector3(0, 1.0, 0);
    this.yaw = -0.6554;
    this.pitch = 0.1388;
    this.distance = 3.1;
  }

  copyFrom(other) {
    this.target.copy(other.target);
    this.yaw = other.yaw;
    this.pitch = other.pitch;
    this.distance = other.distance;
  }

  applyTo(camera) {
    const cp = Math.cos(this.pitch);
    camera.position.set(
      this.target.x + Math.sin(this.yaw) * cp * this.distance,
      this.target.y + Math.sin(this.pitch) * this.distance,
      this.target.z + Math.cos(this.yaw) * cp * this.distance,
    );
    camera.up.set(0, 1, 0);
    camera.lookAt(this.target);
  }
}

class OrbitController {
  constructor(canvas, orbit, onChange) {
    this.canvas = canvas;
    this.orbit = orbit;
    this.onChange = onChange;
    this.drag = null;
    this.bind();
  }

  bind() {
    const canvas = this.canvas;
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());

    canvas.addEventListener('pointerdown', (e) => {
      canvas.setPointerCapture(e.pointerId);
      this.drag = {
        id: e.pointerId,
        x: e.clientX,
        y: e.clientY,
        pan: e.button === 2 || e.shiftKey || e.metaKey,
      };
    });

    canvas.addEventListener('pointermove', (e) => {
      if (!this.drag || this.drag.id !== e.pointerId) return;
      const dx = e.clientX - this.drag.x;
      const dy = e.clientY - this.drag.y;
      this.drag.x = e.clientX;
      this.drag.y = e.clientY;
      if (this.drag.pan) {
        this.pan(dx, dy);
      } else {
        this.orbit.yaw -= dx * 0.006;
        this.orbit.pitch = THREE.MathUtils.clamp(
          this.orbit.pitch + dy * 0.006, -1.25, 1.25,
        );
      }
      this.onChange();
    });

    const end = (e) => {
      if (this.drag && this.drag.id === e.pointerId) this.drag = null;
    };
    canvas.addEventListener('pointerup', end);
    canvas.addEventListener('pointercancel', end);

    canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.orbit.distance = THREE.MathUtils.clamp(
        this.orbit.distance * Math.exp(e.deltaY * 0.0011), 0.6, 9.0,
      );
      this.onChange();
    }, { passive: false });
  }

  pan(dx, dy) {
    const camera = this.camera;
    const scale = this.orbit.distance * Math.tan(THREE.MathUtils.degToRad(FOV / 2))
      / Math.max(this.canvas.clientHeight, 1);
    const forward = new THREE.Vector3()
      .subVectors(this.orbit.target, camera.position).normalize();
    const right = new THREE.Vector3().crossVectors(forward, camera.up).normalize();
    const up = new THREE.Vector3().crossVectors(right, forward).normalize();
    this.orbit.target.addScaledVector(right, -dx * scale);
    this.orbit.target.addScaledVector(up, dy * scale);
  }
}

/* ------------------------------------------------------------------ */
/* Viewer panel                                                        */
/* ------------------------------------------------------------------ */

class ViewerPanel {
  constructor({ id, canvas, overlay }) {
    this.id = id;
    this.canvas = canvas;
    this.overlay = overlay;
    this.orbit = new OrbitState();
    this.camera = new THREE.PerspectiveCamera(FOV, 1, 0.05, 100);
    this.camera.position.set(0.5, 1.4, 3.1);
    this.renderer = new THREE.WebGLRenderer({
      canvas, antialias: true, alpha: false, powerPreference: 'high-performance',
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setClearColor(0xf7f9fc, 1);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xf7f9fc);
    this.meshGroup = new THREE.Group();
    this.scene.add(this.meshGroup);

    const hemi = new THREE.HemisphereLight(0xffffff, 0xd9dfea, 2.2);
    this.scene.add(hemi);
    const key = new THREE.DirectionalLight(0xffffff, 1.5);
    key.position.set(1.8, 3.2, 2.6);
    this.scene.add(key);
    const fill = new THREE.DirectionalLight(0xffffff, 0.55);
    fill.position.set(-2.6, 1.6, 1.8);
    this.scene.add(fill);
    const rim = new THREE.DirectionalLight(0xffffff, 0.45);
    rim.position.set(0.4, 2.2, -3.0);
    this.scene.add(rim);

    this.controls = new OrbitController(canvas, this.orbit, () => this.onOrbitChange());
    this.controls.camera = this.camera;

    this.splatViewer = null;
    this.splatLoadedUrl = null;
    this.surface = null;
    this.surfaceUrl = null;
    this.geometry = null;
    this.geometryUrl = null;
    this.wire = null;
    this.token = 0;
    this.bounds = null;
    this.splatLock = Promise.resolve();
    this.currentAsset = null;

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(canvas.parentElement);
    this.resize();
    this.orbit.applyTo(this.camera);

    canvas.addEventListener('pointerdown', () => this.onInteract?.());
    canvas.addEventListener('wheel', () => this.onInteract?.(), { passive: true });
  }

  resize() {
    const parent = this.canvas.parentElement;
    const width = Math.max(parent.clientWidth, 1);
    const height = Math.max(parent.clientHeight, 1);
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
  }

  onOrbitChange() {
    this.orbit.applyTo(this.camera);
    this.onOrbit?.(this);
  }

  applyOrbitFrom(peer) {
    this.orbit.copyFrom(peer.orbit);
    this.orbit.applyTo(this.camera);
  }

  setLightingForMesh() {
    // Lighting is scene-wide; splats ignore it.
  }

  clearMesh() {
    this.meshGroup.position.set(0, 0, 0);
    this.meshGroup.rotation.set(0, 0, 0);
    this.meshGroup.clear();
    if (this.wire) {
      this.wire.material.dispose();
      this.wire = null;
    }
    if (this.surface) {
      this.surface.geometry.dispose();
      this.surface.material.dispose();
      this.surface = null;
    }
    if (this.geometry && this.geometry !== this.surface) {
      this.geometry.geometry.dispose();
      this.geometry.material.dispose();
    }
    this.geometry = null;
    this.wire = null;
    this.surfaceUrl = null;
    this.geometryUrl = null;
  }

  async clearSplats() {
    if (this.splatViewer) {
      try {
        if (this.splatViewer.getSceneCount() > 0) {
          await this.splatViewer.removeSplatScene(0, false);
        }
      } catch (error) {
        console.warn('Failed to remove splat scene', error);
      }
    }
    this.splatLoadedUrl = null;
    if (this.splatViewer) this.splatViewer.visible = false;
  }

  async withSplatLock(fn) {
    // The splat viewer allows only one load/unload at a time.
    const previous = this.splatLock;
    let release;
    this.splatLock = new Promise((resolve) => { release = resolve; });
    await previous.catch(() => {});
    try {
      return await fn();
    } finally {
      release();
    }
  }

  async ensureSplatViewer() {
    if (this.splatViewer) return this.splatViewer;
    this.splatViewer = new DropInViewer({
      selfDrivenMode: false,
      useBuiltInControls: false,
      sharedMemoryForWorkers: false,
      sphericalHarmonicsDegree: 0,
      splatSortDistanceMapPrecision: 16,
      freeIntermediateSplatData: true,
      sceneRevealMode: SceneRevealMode.Instant,
    });
    this.splatViewer.visible = false;
    this.scene.add(this.splatViewer);
    return this.splatViewer;
  }

  async loadSplats(url, asset, token) {
    const viewer = await this.ensureSplatViewer();
    if (token !== this.token) return false;
    if (this.splatLoadedUrl === url) {
      viewer.visible = true;
      return true;
    }
    await this.clearSplats();
    const options = {
      showLoadingUI: false,
      progressiveLoad: false,
      splatAlphaRemovalThreshold: 2,
    };
    if (asset.transform) {
      if (asset.transform.position) options.position = asset.transform.position;
      if (asset.transform.rotation) options.rotation = asset.transform.rotation;
      if (asset.transform.scale) options.scale = asset.transform.scale;
    }
    await viewer.addSplatScene(url, options);
    if (token !== this.token) {
      try { viewer.removeSplatScene(0, false); } catch (e) { /* noop */ }
      return false;
    }
    viewer.visible = true;
    this.splatLoadedUrl = url;
    return true;
  }

  async loadMesh(url, { colored, token, markGeometry = false, visible = true }) {
    const geometry = await plyLoader.loadAsync(url);
    if (token !== this.token) {
      geometry.dispose();
      return null;
    }
    geometry.computeVertexNormals();
    if (!geometry.attributes.color && colored) {
      // Keep going: the geometry may legitimately lack colour (geometry mode).
    }
    const hasColor = Boolean(geometry.attributes.color);
    // Appearance assets carry baked colour (albedo / radiance) and must not be
    // re-lit; geometry mode uses a neutral lit material so shape reads clearly.
    const material = colored
      ? new THREE.MeshBasicMaterial({
          color: hasColor ? 0xffffff : 0xb7c0cd,
          vertexColors: hasColor,
          side: THREE.DoubleSide,
          toneMapped: false,
        })
      : new THREE.MeshStandardMaterial({
          color: 0xaeb8c6,
          roughness: 0.96,
          metalness: 0.0,
          side: THREE.DoubleSide,
        });
    const mesh = new THREE.Mesh(geometry, material);
    mesh.frustumCulled = false;
    mesh.visible = visible;
    this.meshGroup.add(mesh);
    if (markGeometry) {
      this.geometry = mesh;
      this.geometryUrl = url;
    } else {
      this.surface = mesh;
      this.surfaceUrl = url;
    }
    this.updateWireframe();
    return mesh;
  }

  buildWireframe() {
    const base = this.geometry || this.surface;
    if (!base) return null;
    const material = new THREE.MeshBasicMaterial({
      color: 0x1d2735,
      wireframe: true,
      transparent: true,
      opacity: 0.24,
      depthWrite: false,
    });
    const wire = new THREE.Mesh(base.geometry, material);
    wire.frustumCulled = false;
    wire.renderOrder = 2;
    return wire;
  }

  updateWireframe() {
    if (this.wire) {
      this.meshGroup.remove(this.wire);
      this.wire.material.dispose();
      this.wire = null;
    }
    if (!state.wireframe) return;
    const wire = this.buildWireframe();
    if (!wire) return;
    this.wire = wire;
    this.meshGroup.add(wire);
  }

  setWireframeVisible(visible) {
    if (visible && !this.wire) this.updateWireframe();
    if (this.wire) this.wire.visible = visible;
  }

  setSurfaceMode(mode) {
    // mode: 'color' | 'neutral'
    if (!this.surface) return;
    const material = this.surface.material;
    const hasColor = Boolean(this.surface.geometry.attributes.color);
    material.vertexColors = mode === 'color' && hasColor;
    material.color.set(mode === 'color' && hasColor ? 0xffffff : 0xaeb8c6);
    material.needsUpdate = true;
  }

  async show(asset, method, token) {
    this.currentAsset = asset;
    if (!asset) {
      this.clearMesh();
      await this.withSplatLock(() => this.clearSplats());
      setOverlay(this, 'No asset for this method, subject and pose yet.', 'error');
      return;
    }

    const appearanceKind = method.appearanceKind;
    const showSplats = state.mode === 'appearance' && appearanceKind === 'splats';
    const showSurface = state.mode === 'appearance' && appearanceKind === 'mesh';
    const showGeometry = state.mode === 'geometry';

    this.clearMesh();
    if (!showSplats) await this.withSplatLock(() => this.clearSplats());
    if (this.splatViewer) this.splatViewer.visible = showSplats;

    setOverlay(this, `Loading ${showSplats ? '3D Gaussians' : 'mesh'}…`);

    try {
      if (showSplats) {
        if (!asset.splats) throw new Error('Manifest entry has no splat asset.');
        if (asset.geometry) {
          // Keep the tracked surface available for the wireframe overlay.
          await this.loadMesh(urlFor(asset.geometry), {
            colored: false, token, markGeometry: true, visible: false,
          });
          if (token !== this.token) return;
        }
        const ok = await this.withSplatLock(async () => {
          if (token !== this.token) return false;
          return this.loadSplats(urlFor(asset.splats), asset, token);
        });
        if (!ok || token !== this.token) return;
        this.updateWireframe();
      } else if (showGeometry) {
        const geomUrl = asset.geometry || asset.surface;
        if (!geomUrl) throw new Error('Manifest entry has no geometry asset.');
        await this.loadMesh(urlFor(geomUrl), {
          colored: false, token, markGeometry: true, visible: true,
        });
        if (token !== this.token) return;
        this.updateWireframe();
      } else {
        const surfaceUrl = asset.surface;
        if (!surfaceUrl) throw new Error('Manifest entry has no surface asset.');
        await this.loadMesh(urlFor(surfaceUrl), {
          colored: true, token, markGeometry: false, visible: true,
        });
        if (token !== this.token) return;
        this.updateWireframe();
        if (asset.geometry) {
          // Also keep a neutral copy for wireframe/geometry switching. Reuse the
          // coloured surface when possible by not loading a second mesh.
        }
      }
      if (asset.transform?.position) {
        this.meshGroup.position.fromArray(asset.transform.position);
      }
      if (typeof asset.transform?.rotationY === 'number') {
        this.meshGroup.rotation.y = asset.transform.rotationY;
      }
      hideOverlay(this);
    } catch (error) {
      console.error(`[${this.id}] asset load failed`, error);
      const path = showSplats ? asset.splats : (asset.surface || asset.geometry);
      setOverlay(
        this,
        `Could not load this asset.<br><code>${shortPath(path || '')}</code>`,
        'error',
      );
    }
  }

  render() {
    this.renderer.render(this.scene, this.camera);
  }
}

/* ------------------------------------------------------------------ */
/* App                                                                 */
/* ------------------------------------------------------------------ */

let panels = null;

function makePanels() {
  panels = {
    baseline: new ViewerPanel({
      id: 'baseline',
      canvas: document.getElementById('canvas-baseline'),
      overlay: document.getElementById('overlay-baseline'),
    }),
    ours: new ViewerPanel({
      id: 'ours',
      canvas: document.getElementById('canvas-ours'),
      overlay: document.getElementById('overlay-ours'),
    }),
  };

  panels.baseline.onOrbit = (panel) => {
    if (state.syncCameras) panels.ours.applyOrbitFrom(panel);
  };
  panels.ours.onOrbit = (panel) => {
    if (state.syncCameras) panels.baseline.applyOrbitFrom(panel);
  };
}

function methodById(id) {
  return state.manifest.methods.find((m) => m.id === id) || null;
}

function oursMethod() {
  return state.manifest.methods.find((m) => m.ours) || null;
}

function baselineMethods() {
  return state.manifest.methods.filter((m) => !m.ours);
}

function updateURL() {
  const params = new URLSearchParams();
  params.set('subject', state.subject);
  params.set('pose', state.pose);
  params.set('method', state.baselineMethod);
  params.set('elsa', state.elsaMode);
  const next = `${window.location.pathname}?${params.toString()}`;
  window.history.replaceState(null, '', next);
}

function subjectById(id) {
  return state.manifest.subjects.find((s) => s.id === id) || null;
}

function posesForSubject(id) {
  return subjectById(id)?.poses || [];
}

function garmentForSubject(id) {
  return state.manifest.garments?.find((g) => g.subject === id) || null;
}

function elsaDisplay() {
  const method = oursMethod();
  const avatarAsset = method?.assets?.[state.subject]?.[state.pose] || null;
  if (state.elsaMode !== 'garment') {
    return { method, asset: avatarAsset };
  }
  const garment = garmentForSubject(state.subject);
  const garmentMethod = { appearanceKind: 'mesh' };
  if (!garment) return { method: garmentMethod, asset: null };

  let bbox = garment.bbox;
  let transform = null;
  const subject = subjectById(state.subject);
  const pose = subject?.poses.find((p) => p.id === state.pose);
  const rotationY = pose?.view?.yaw || 0;
  if (avatarAsset?.bbox && garment.bbox) {
    const ab = avatarAsset.bbox;
    const gb = garment.bbox;
    const position = [
      (ab[0] + ab[3]) / 2 - (gb[0] + gb[3]) / 2,
      (ab[1] + ab[4]) / 2 - (gb[1] + gb[4]) / 2,
      (ab[2] + ab[5]) / 2 - (gb[2] + gb[5]) / 2,
    ];
    transform = { position, rotationY };
    // The canonical garment is yawed to the capture view, so frame it with the
    // avatar's box (they occupy the same screen region).
    bbox = ab;
  } else {
    transform = { rotationY };
  }
  return {
    method: garmentMethod,
    asset: { surface: garment.path, bbox, transform },
  };
}

function updateElsaButtons() {
  const avatar = state.elsaMode === 'avatar';
  els.elsaAvatar?.classList.toggle('active', avatar);
  els.elsaGarment?.classList.toggle('active', !avatar);
  els.elsaAvatar?.setAttribute('aria-pressed', String(avatar));
  els.elsaGarment?.setAttribute('aria-pressed', String(!avatar));
}

function setElsaMode(mode) {
  if (state.elsaMode === mode || !['avatar', 'garment'].includes(mode)) return;
  state.elsaMode = mode;
  updateElsaButtons();
  updateURL();
  state.reframeOnLoad = true;
  const display = elsaDisplay();
  loadPanel(panels.ours, display.method, display.asset);
}

function populatePoseOptions() {
  const poses = posesForSubject(state.subject);
  els.pose.replaceChildren();
  for (const pose of poses) {
    const option = el('option', null, pose.label || pose.id);
    option.value = pose.id;
    els.pose.appendChild(option);
  }
  if (!poses.some((p) => p.id === state.pose)) {
    state.pose = poses[0]?.id || null;
  }
  if (state.pose) els.pose.value = state.pose;
}

function populateSelectors() {
  const manifest = state.manifest;
  els.subject.replaceChildren();
  for (const subject of manifest.subjects) {
    const option = el('option', null, subject.label || subject.id);
    option.value = subject.id;
    els.subject.appendChild(option);
  }
  els.method.replaceChildren();
  for (const method of baselineMethods()) {
    const option = el('option', null, method.name);
    option.value = method.id;
    els.method.appendChild(option);
  }

  state.subject = manifest.defaults?.subject || manifest.subjects[0].id;
  state.baselineMethod = manifest.defaults?.baseline || baselineMethods()[0].id;

  // Shareable state: ?subject=00021&pose=take10-f000011&method=d3human
  const params = new URLSearchParams(window.location.search);
  const urlSubject = params.get('subject');
  const urlPose = params.get('pose');
  const urlMethod = params.get('method');
  if (urlSubject && manifest.subjects.some((s) => s.id === urlSubject)) {
    state.subject = urlSubject;
  }
  if (urlMethod && baselineMethods().some((m) => m.id === urlMethod)) {
    state.baselineMethod = urlMethod;
  }
  const poses = posesForSubject(state.subject);
  const defaultPose = manifest.defaults?.pose;
  if (urlPose && poses.some((p) => p.id === urlPose)) {
    state.pose = urlPose;
  } else if (defaultPose && poses.some((p) => p.id === defaultPose)) {
    state.pose = defaultPose;
  } else {
    state.pose = poses[0]?.id || null;
  }

  const urlElsa = params.get('elsa');
  if (urlElsa === 'avatar' || urlElsa === 'garment') state.elsaMode = urlElsa;

  els.subject.value = state.subject;
  els.method.value = state.baselineMethod;
  populatePoseOptions();
  updateElsaButtons();
  updateURL();
}

async function loadPanel(panel, method, asset) {
  panel.token += 1;
  const token = panel.token;
  await panel.show(asset, method, token);
  if (token !== panel.token) return;
  if (asset && state.reframeOnLoad) frameIfReady();
}

function frameIfReady() {
  const baselineMethod = methodById(state.baselineMethod);
  const baselineAsset = baselineMethod
    ? assetFor(baselineMethod, state.subject, state.pose) : null;
  const oursAsset = elsaDisplay().asset;
  const boxes = [baselineAsset?.bbox, oursAsset?.bbox].filter(Boolean);
  const box = new THREE.Box3();
  for (const b of boxes) {
    if (!Array.isArray(b) || b.length !== 6) continue;
    box.union(new THREE.Box3(
      new THREE.Vector3(b[0], b[1], b[2]),
      new THREE.Vector3(b[3], b[4], b[5]),
    ));
  }

  let center = new THREE.Vector3(0, 1.0, 0);
  let distance = 3.1;
  if (!box.isEmpty()) {
    center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const radius = 0.5 * size.length();
    distance = radius / Math.tan(THREE.MathUtils.degToRad(FOV / 2)) * 1.02;
  }

  const subject = subjectById(state.subject);
  const pose = subject?.poses.find((p) => p.id === state.pose);
  const viewYaw = pose?.view?.yaw ?? Math.PI + 0.16;
  const viewPitch = pose?.view?.pitch ?? 0.04;
  for (const panel of [panels.baseline, panels.ours]) {
    panel.orbit.target.copy(center);
    panel.orbit.distance = THREE.MathUtils.clamp(distance, 1.2, 8.0);
    panel.orbit.yaw = viewYaw;
    panel.orbit.pitch = viewPitch;
    panel.orbit.applyTo(panel.camera);
  }
}

function resetView() {
  frameIfReady();
}

function refresh(reframe = true) {
  state.reframeOnLoad = reframe;
  const baselineMethod = methodById(state.baselineMethod);
  const display = elsaDisplay();
  if (baselineMethod) {
    const asset = assetFor(baselineMethod, state.subject, state.pose);
    loadPanel(panels.baseline, baselineMethod, asset);
  }
  if (display.method) {
    loadPanel(panels.ours, display.method, display.asset);
  }
}

function applyMode() {
  els.modeAppearance.classList.toggle('active', state.mode === 'appearance');
  els.modeGeometry.classList.toggle('active', state.mode === 'geometry');
  els.modeAppearance.setAttribute('aria-pressed', state.mode === 'appearance');
  els.modeGeometry.setAttribute('aria-pressed', state.mode === 'geometry');
  refresh(false);
}

function bindUI() {
  els.subject.addEventListener('change', () => {
    const oldPoses = posesForSubject(state.subject);
    const oldIndex = Math.max(0, oldPoses.findIndex((p) => p.id === state.pose));
    state.subject = els.subject.value;
    const nextPoses = posesForSubject(state.subject);
    state.pose = nextPoses[Math.min(oldIndex, nextPoses.length - 1)]?.id || null;
    populatePoseOptions();
    updateURL();
    refresh();
  });
  els.pose.addEventListener('change', () => {
    state.pose = els.pose.value;
    updateURL();
    refresh();
  });
  els.method.addEventListener('change', () => {
    state.baselineMethod = els.method.value;
    updateURL();
    refresh();
  });
  els.elsaAvatar.addEventListener('click', () => setElsaMode('avatar'));
  els.elsaGarment.addEventListener('click', () => setElsaMode('garment'));
  els.modeAppearance.addEventListener('click', () => {
    if (state.mode === 'appearance') return;
    state.mode = 'appearance';
    applyMode();
  });
  els.modeGeometry.addEventListener('click', () => {
    if (state.mode === 'geometry') return;
    state.mode = 'geometry';
    applyMode();
  });
  els.wireframe.addEventListener('change', () => {
    state.wireframe = els.wireframe.checked;
    for (const panel of [panels.baseline, panels.ours]) panel.setWireframeVisible(state.wireframe);
  });
  els.sync.addEventListener('change', () => {
    state.syncCameras = els.sync.checked;
    if (state.syncCameras) panels.ours.applyOrbitFrom(panels.baseline);
  });
  els.rotate.addEventListener('change', () => {
    state.autoRotate = els.rotate.checked;
  });
  els.reset.addEventListener('click', resetView);
}

function animate() {
  requestAnimationFrame(animate);
  if (state.autoRotate) {
    panels.baseline.orbit.yaw += 0.0045;
    panels.baseline.orbit.applyTo(panels.baseline.camera);
    if (state.syncCameras) {
      panels.ours.applyOrbitFrom(panels.baseline);
    }
  }
  panels.baseline.render();
  panels.ours.render();
}

async function init() {
  try {
    const response = await fetch(MANIFEST_URL, { cache: 'no-store' });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    state.manifest = await response.json();
  } catch (error) {
    console.error('Failed to load manifest', error);
    document.body.insertAdjacentHTML(
      'afterbegin',
      '<p style="padding:16px;background:#fff4e5;color:#8a4b00;font:600 14px system-ui">'
      + 'Could not load assets/manifest.json. Serve this folder over HTTP.</p>',
    );
    return;
  }

  makePanels();
  populateSelectors();
  bindUI();
  refresh();
  animate();
}

init();
