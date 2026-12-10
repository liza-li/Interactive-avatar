#!/usr/bin/env python
"""Stage exported avatar assets into the static site and finalise the manifest.

Staging layout (produced by scripts/export_*.sbatch):

    staging/<method>/<subject>/<pose>/splats.ply      (3DGS methods)
    staging/<method>/<subject>/<pose>/surface.ply     (mesh methods, vertex colour)
    staging/<method>/<subject>/<pose>/geometry.ply    (optional tracked mesh)

Output layout:

    assets/data/<method>/<subject>/<pose>/{splats,surface,geometry}.ply

Splats are opacity-sorted and subsampled to a web-friendly count. Mesh assets
are copied unchanged (binary PLY). Bounding boxes are written back into
assets/manifest.json so the viewer can frame every method identically.

Run inside the `2dts` environment (numpy + trimesh):
    python scripts/build_web_assets.py --staging staging
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / 'assets' / 'manifest.json'
DATA = REPO / 'assets' / 'data'

PLY_DTYPES = {
    'float': '<f4', 'float32': '<f4', 'double': '<f8', 'float64': '<f8',
    'uchar': 'u1', 'uint8': 'u1', 'char': 'i1', 'int8': 'i1',
    'short': '<i2', 'int16': '<i2', 'ushort': '<u2', 'uint16': '<u2',
    'int': '<i4', 'int32': '<i4', 'uint': '<u4', 'uint32': '<u4',
}


def read_ply_header(f):
    header = []
    while True:
        line = f.readline()
        if not line:
            raise ValueError('Unexpected EOF in PLY header')
        header.append(line.decode('ascii', 'replace').strip())
        if header[-1] == 'end_header':
            break
    return header


def parse_header(header):
    fmt = None
    elements = []
    current = None
    for line in header:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == 'format':
            fmt = parts[1]
        elif parts[0] == 'element':
            current = {'name': parts[1], 'count': int(parts[2]), 'props': []}
            elements.append(current)
        elif parts[0] == 'property' and current is not None:
            if parts[1] == 'list':
                current['props'].append({'list': True, 'count_type': parts[2],
                                         'item_type': parts[3], 'name': parts[4]})
            else:
                current['props'].append({'list': False, 'type': parts[1], 'name': parts[2]})
    return fmt, elements


def read_ply(path: Path):
    """Read a PLY into {element_name: numpy structured array}."""
    with open(path, 'rb') as f:
        header = read_ply_header(f)
        fmt, elements = parse_header(header)
        out = {}
        if fmt == 'ascii':
            lines = [line.split() for line in f.read().decode('ascii', 'replace').splitlines()]
            cursor = 0
            for element in elements:
                n = element['count']
                props = element['props']
                list_prop = next((p for p in props if p['list']), None)
                if list_prop is not None:
                    rows = []
                    for _ in range(n):
                        count = int(lines[cursor][0])
                        values = np.asarray(lines[cursor][1:1 + count], dtype=np.int32)
                        rows.append(values)
                        cursor += 1
                    max_len = max((len(r) for r in rows), default=0)
                    arr = np.full((n, max_len), -1, dtype=np.int32)
                    for i, row in enumerate(rows):
                        arr[i, :len(row)] = row
                    out[element['name']] = arr
                else:
                    dtype = np.dtype([(p['name'], PLY_DTYPES[p['type']]) for p in props])
                    text = np.asarray(lines[cursor:cursor + n], dtype=np.float64)
                    if text.ndim == 1:
                        text = text[:, None]
                    data = np.empty(n, dtype=dtype)
                    for i, p in enumerate(props):
                        data[p['name']] = text[:, i]
                    out[element['name']] = data
                    cursor += n
            return out

        for element in elements:
            n = element['count']
            props = element['props']
            if any(p['list'] for p in props):
                # Face list: parse sequentially.
                rows = []
                for _ in range(n):
                    count_type = next(p for p in props if p['list'])['count_type']
                    count_size = np.dtype(PLY_DTYPES[count_type]).itemsize
                    count = int(np.frombuffer(f.read(count_size), PLY_DTYPES[count_type])[0])
                    item_dtype = np.dtype(PLY_DTYPES[next(p for p in props if p['list'])['item_type']])
                    idx = np.frombuffer(f.read(count * item_dtype.itemsize), item_dtype).astype(np.int32)
                    rows.append(idx)
                max_len = max((len(r) for r in rows), default=0)
                arr = np.full((n, max_len), -1, dtype=np.int32)
                for i, row in enumerate(rows):
                    arr[i, :len(row)] = row
                out[element['name']] = arr
            else:
                dtype = np.dtype([(p['name'], PLY_DTYPES[p['type']]) for p in props])
                data = np.frombuffer(f.read(n * dtype.itemsize), dtype=dtype, count=n)
                out[element['name']] = data
    return out


def mesh_bbox(ply) -> list[float] | None:
    v = ply.get('vertex')
    if v is None or not {'x', 'y', 'z'} <= set(v.dtype.names):
        return None
    xyz = np.stack([v['x'], v['y'], v['z']], 1).astype(np.float64)
    return [float(v) for v in (*xyz.min(0), *xyz.max(0))]


def splat_bbox(ply) -> list[float] | None:
    return mesh_bbox(ply)


def write_splat_ply(path: Path, data):
    names = ['x', 'y', 'z', 'nx', 'ny', 'nz',
             'f_dc_0', 'f_dc_1', 'f_dc_2', 'opacity',
             'scale_0', 'scale_1', 'scale_2',
             'rot_0', 'rot_1', 'rot_2', 'rot_3']
    out = np.empty(len(data), dtype=np.dtype([(n, '<f4') for n in names]))
    for name in names:
        if name in data.dtype.names:
            out[name] = data[name]
        else:
            out[name] = 1.0 if name == 'rot_0' else 0.0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        f.write(b'ply\nformat binary_little_endian 1.0\n')
        f.write(f'element vertex {len(out)}\n'.encode())
        for name in names:
            f.write(f'property float {name}\n'.encode())
        f.write(b'end_header\n')
        out.tofile(f)


def stage_splats(src: Path, dst: Path, max_gaussians: int):
    ply = read_ply(src)
    v = ply.get('vertex')
    if v is None:
        raise ValueError(f'{src} has no vertex element')
    v = v.copy()
    # The CUDA rasterizer clamps its output to [0, 1]; the browser does not, so
    # SH DC values that imply RGB > 1 would saturate to white specks.
    sh_c0 = 0.28209479177387814
    for channel in range(3):
        key = f'f_dc_{channel}'
        if key in v.dtype.names:
            rgb = np.clip(0.5 + sh_c0 * v[key].astype(np.float64), 0.0, 1.0)
            v[key] = (rgb - 0.5) / sh_c0
    if 'opacity' in v.dtype.names:
        order = np.argsort(-v['opacity'].astype(np.float64))
    else:
        order = np.arange(len(v))
    keep = order[:max_gaussians]
    keep.sort()
    write_splat_ply(dst, v[keep])
    bbox = splat_bbox(ply)
    return len(keep), bbox, len(v)


def stage_mesh(src: Path, dst: Path):
    """Copy a mesh PLY, normalising text headers to binary if needed."""
    with open(src, 'rb') as f:
        header = read_ply_header(f)
    fmt, elements = parse_header(header)
    if fmt == 'binary_little_endian':
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    else:
        ply = read_ply(src)
        write_mesh_ply(dst, ply)
    ply = read_ply(dst)
    return mesh_bbox(ply)


def write_mesh_ply(path: Path, ply):
    v = ply.get('vertex')
    faces = ply.get('face')
    names = list(v.dtype.names)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        f.write(b'ply\nformat binary_little_endian 1.0\n')
        f.write(f'element vertex {len(v)}\n'.encode())
        for name in names:
            kind = 'uchar' if v[name].dtype == np.uint8 else 'float'
            f.write(f'property {kind} {name}\n'.encode())
        if faces is None:
            f.write(b'end_header\n')
            v.tofile(f)
            return
        f.write(f'element face {len(faces)}\n'.encode())
        f.write(b'property list uchar int vertex_indices\n')
        f.write(b'end_header\n')
        v.tofile(f)
        fdata = np.empty(len(faces), dtype=np.dtype([('count', 'u1'), ('indices', '<i4', (3,))]))
        fdata['count'] = 3
        fdata['indices'] = faces[:, :3]
        fdata.tofile(f)


def clean_largest_component(ply):
    """Keep the largest vertex-connected component of a triangle mesh."""
    vertices = ply.get('vertex')
    faces = ply.get('face')
    if vertices is None or faces is None or len(faces) == 0:
        return ply, 1

    nv = len(vertices)
    parent = np.arange(nv, dtype=np.int64)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for tri in faces:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        ra, rb, rc = find(a), find(b), find(c)
        if rb != ra:
            parent[rb] = ra
        if rc != find(ra):
            parent[find(rc)] = find(ra)

    roots = np.array([find(i) for i in range(nv)], dtype=np.int64)
    face_components = roots[faces[:, 0]]
    counts = np.bincount(face_components, minlength=nv)
    largest = int(np.argmax(counts))
    keep = face_components == largest
    used = np.zeros(nv, dtype=bool)
    used[faces[keep].ravel()] = True
    remap = np.full(nv, -1, dtype=np.int64)
    remap[used] = np.arange(int(used.sum()))
    cleaned = {
        'vertex': vertices[used].copy(),
        'face': remap[faces[keep]].astype(np.int32),
    }
    return cleaned, int((counts > 0).sum())


def stage_garment(src: Path, dst: Path):
    """Copy a canonical garment, keeping only its largest connected component."""
    ply = read_ply(src)
    cleaned, n_components = clean_largest_component(ply)
    write_mesh_ply(dst, cleaned)
    bbox = mesh_bbox(cleaned)
    return bbox, n_components, len(cleaned['face'])


def find_lesa_surface(staging: Path, subject: str, take: str, frame: int):
    """LESA layers are written under test/<Take>/layers/mesh/mesh-fXXXXXX/."""
    path = (
        staging / 'lesa' / subject / 'test' / take
        / 'layers' / 'mesh' / f'mesh-f{frame:06d}' / 'human_posed.ply'
    )
    return path if path.exists() else None


def union_bbox(entries) -> list[float] | None:
    boxes = [e.get('bbox') for e in entries if e and e.get('bbox')]
    if not boxes:
        return None
    arr = np.asarray(boxes, dtype=np.float64)
    return [float(arr[:, 0].min()), float(arr[:, 1].min()), float(arr[:, 2].min()),
            float(arr[:, 3].max()), float(arr[:, 4].max()), float(arr[:, 5].max())]


def compute_view(subject: dict, pose: dict, bbox: list[float] | None):
    """Capture-camera yaw/pitch for a subject/frame, relative to the asset centre."""
    if bbox is None:
        return None
    root = Path('/home/zlimk/projects/datasets/XHuman') / subject['id']
    take = subject.get('take', pose.get('take'))
    image_dir = root / 'test' / take / 'render' / 'image'
    cam_path = root / 'test' / take / 'render' / 'cameras.npz'
    if not image_dir.is_dir() or not cam_path.is_file():
        return None
    frames = sorted(int(p.stem.split('_')[-1]) for p in image_dir.glob('color_*.png'))
    frame = int(pose['frame'])
    if frame not in frames:
        return None
    idx = frames.index(frame)
    cam = np.load(cam_path)
    ext = cam['extrinsic']
    if ext.ndim == 3:
        ext = ext[idx]
    R = ext[:3, :3].astype(np.float64)
    t = ext[:3, 3].astype(np.float64)
    center = -R.T @ t
    target = np.array([(bbox[0] + bbox[3]) / 2,
                       (bbox[1] + bbox[4]) / 2,
                       (bbox[2] + bbox[5]) / 2])
    d = center - target
    yaw = float(np.arctan2(d[0], d[2]))
    pitch = float(np.arctan2(d[1], float(np.hypot(d[0], d[2]))))
    return {'yaw': round(yaw, 4), 'pitch': round(pitch, 4)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--staging', default=str(REPO / 'staging'))
    parser.add_argument('--max-gaussians', type=int, default=90000)
    args = parser.parse_args()

    staging = Path(args.staging)
    manifest = json.loads(MANIFEST.read_text())
    subject_cfg = {
        s['id']: s for s in json.loads((REPO / 'scripts' / 'subjects.json').read_text())['subjects']
    }

    report = []
    for method in manifest['methods']:
        method_id = method['id']
        kind = method['appearanceKind']
        for subject in manifest['subjects']:
            sid = subject['id']
            for pose in subject['poses']:
                pid = pose['id']
                entry = method['assets'][sid][pid]
                base = staging / method_id / sid / pid
                out_dir = DATA / method_id / sid / pid

                if method_id == 'lesa':
                    surface_src = find_lesa_surface(staging, sid, pose['take'], pose['frame'])
                    splats_src = Path('/nonexistent')
                else:
                    surface_src = base / 'surface.ply'
                    splats_src = base / 'splats.ply'
                geom_src = base / 'geometry.ply'

                bbox = None
                if kind == 'splats':
                    out_splats = out_dir / 'splats.ply'
                    if splats_src.exists():
                        n_keep, bbox, n_total = stage_splats(
                            splats_src, out_splats, args.max_gaussians,
                        )
                        report.append((method_id, sid, pid, 'splats',
                                       f'{n_keep}/{n_total}', out_splats.stat().st_size))
                    elif out_splats.exists():
                        bbox = splat_bbox(read_ply(out_splats))
                    if geom_src.exists():
                        stage_mesh(geom_src, out_dir / 'geometry.ply')
                else:
                    out_surface = out_dir / 'surface.ply'
                    if surface_src and surface_src.exists():
                        bbox = stage_mesh(surface_src, out_surface)
                        report.append((method_id, sid, pid, 'surface', '-',
                                       out_surface.stat().st_size))
                    elif out_surface.exists():
                        bbox = mesh_bbox(read_ply(out_surface))

                if bbox is None:
                    print(f'[skip] {method_id} {sid} {pid}: no staged or existing asset')
                    continue
                entry['bbox'] = [round(v, 4) for v in bbox]

    # Canonical garment assets for the bottom viewer.
    for garment in manifest['garments']:
        cfg = subject_cfg[garment['subject']]
        src = Path(cfg['garment'])
        dst = REPO / garment['path']
        if src.exists():
            bbox, n_components, n_faces = stage_garment(src, dst)
            garment['bbox'] = [round(v, 4) for v in bbox]
            report.append(('garment', garment['subject'], 'canonical', 'surface',
                           f'{n_faces} faces / {n_components} comps',
                           dst.stat().st_size))
        elif dst.exists():
            garment['bbox'] = [round(v, 4) for v in mesh_bbox(read_ply(dst))]
        else:
            print(f"[skip] garment {garment['subject']}: {src} missing")

    # Capture-camera view per subject/pose so every method is compared from the
    # same (dataset) viewpoint.
    for subject in manifest['subjects']:
        for pose in subject['poses']:
            boxes = [
                method['assets'][subject['id']][pose['id']].get('bbox')
                for method in manifest['methods']
            ]
            view = compute_view(subject, pose, union_bbox(
                [{'bbox': b} for b in boxes if b]))
            if view:
                pose['view'] = view

    MANIFEST.write_text(json.dumps(manifest, indent=2) + '\n')
    total = sum(r[5] for r in report)
    print(f'\n{"method":18s} {"subject":8s} {"pose":18s} {"kind":8s} {"count":12s} {"MB":>7s}')
    for method_id, sid, pid, kind, count, size in report:
        print(f'{method_id:18s} {sid:8s} {pid:18s} {kind:8s} {count:12s} {size/1e6:7.2f}')
    print(f'\nTotal web assets: {total/1e6:.1f} MB across {len(report)} entries')


if __name__ == '__main__':
    main()
