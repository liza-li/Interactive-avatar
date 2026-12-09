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


def find_lesa_surface(staging: Path, subject: str, pose: str):
    """LESA layers are written under test/<Take>/layers/mesh/mesh-fXXXXXX/."""
    if pose == 'canonical':
        return None
    frame = int(pose.split('f')[-1])
    path = (
        staging / 'lesa' / subject / 'test' / 'Take10'
        / 'layers' / 'mesh' / f'mesh-f{frame:06d}' / 'human_posed.ply'
    )
    return path if path.exists() else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--staging', default=str(REPO / 'staging'))
    parser.add_argument('--max-gaussians', type=int, default=90000)
    parser.add_argument('--lesa-canonical-root', default='/project/cafilab/lize/output/xhuman/lesa')
    args = parser.parse_args()

    staging = Path(args.staging)
    manifest = json.loads(MANIFEST.read_text())
    methods = {m['id']: m for m in manifest['methods']}
    subjects = [s['id'] for s in manifest['subjects']]
    poses = [p['id'] for p in manifest['poses']]

    report = []
    for method_id, method in methods.items():
        for subject in subjects:
            for pose in poses:
                entry = method.get('assets', {}).get(subject, {}).get(pose)
                if not entry:
                    continue
                base = staging / method_id / subject / pose
                out_dir = DATA / method_id / subject / pose
                kind = method['appearanceKind']

                splats_src = base / 'splats.ply'
                surface_src = base / 'surface.ply'
                geom_src = base / 'geometry.ply'

                if method_id == 'lesa' and pose != 'canonical':
                    found = find_lesa_surface(staging, subject, pose)
                    if found:
                        surface_src = found
                if method_id == 'lesa' and pose == 'canonical' and not surface_src.exists():
                    canonical = Path(args.lesa_canonical_root) / subject / 'eval' / 'iter_030000' / 'human_canonical.ply'
                    if canonical.exists():
                        surface_src = canonical

                bbox = None
                if kind == 'splats' and splats_src.exists():
                    n_keep, bbox, n_total = stage_splats(
                        splats_src, out_dir / 'splats.ply', args.max_gaussians,
                    )
                    report.append((method_id, subject, pose, 'splats',
                                   f'{n_keep}/{n_total}', (out_dir / 'splats.ply').stat().st_size))
                elif surface_src.exists():
                    bbox = stage_mesh(surface_src, out_dir / 'surface.ply')
                    report.append((method_id, subject, pose, 'surface', '-',
                                   (out_dir / 'surface.ply').stat().st_size))
                else:
                    print(f'[skip] {method_id} {subject} {pose}: no staged asset')
                    continue

                if kind == 'splats' and geom_src.exists():
                    stage_mesh(geom_src, out_dir / 'geometry.ply')

                if bbox is not None:
                    entry['bbox'] = [round(v, 4) for v in bbox]

    MANIFEST.write_text(json.dumps(manifest, indent=2) + '\n')
    total = sum(r[5] for r in report)
    print(f'\n{"method":18s} {"subject":8s} {"pose":18s} {"kind":8s} {"count":12s} {"MB":>7s}')
    for method_id, subject, pose, kind, count, size in report:
        print(f'{method_id:18s} {subject:8s} {pose:18s} {kind:8s} {count:12s} {size/1e6:7.2f}')
    print(f'\nTotal web assets: {total/1e6:.1f} MB across {len(report)} entries')


if __name__ == '__main__':
    main()
