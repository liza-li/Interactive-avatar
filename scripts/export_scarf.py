#!/usr/bin/env python
"""Export SCARF's derived clothing/body surfaces with baked vertex colour.

SCARF has no native explicit garment asset: clothing is a canonical NeRF field
around the body mesh. The evaluation already extracts a canonical marching-cubes
cloth surface and poses it per frame.  This script reuses those meshes and bakes
colour from the same fields used at render time:

  - cloth: query the coarse NeRF at the (post-DeRF) canonical cloth vertices,
  - body:  evaluate the body colour SIREN (mlp_tex) at the canonical body verts.

Per-frame meshes are the evaluation's world-space cloth+body concatenation, so
the canonical colour arrays map by vertex order.

Run with the `scarf` conda environment:
    python scripts/export_scarf.py --subjects 00021 00036 --out staging/scarf
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path('/home/zlimk/projects/SCARF')
sys.path.insert(0, str(REPO))
os.chdir(REPO)

SPEC = importlib.util.spec_from_file_location(
    'scarf_eval', REPO / 'scripts' / 'eval_scarf_xhuman.py',
)
ev = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ev)

EVAL_ROOT = Path('/project/cafilab/lize/SCARF_output/eval')


def read_ply_mesh(path: Path):
    """Read our saved binary PLYs (xyz [+rgb], triangle faces)."""
    with open(path, 'rb') as f:
        header = []
        while True:
            line = f.readline()
            header.append(line.decode('ascii', 'replace').strip())
            if header[-1] == 'end_header':
                break
        names, types = [], []
        n_vertex = n_face = 0
        for line in header:
            parts = line.split()
            if parts[:2] == ['element', 'vertex']:
                n_vertex = int(parts[2])
            elif parts[:2] == ['element', 'face']:
                n_face = int(parts[2])
            elif parts[0] == 'property' and parts[1] != 'list':
                names.append(parts[2])
                types.append(parts[1])
        dtype = np.dtype([
            (name, {'float': '<f4', 'uchar': 'u1'}.get(kind, '<f4'))
            for name, kind in zip(names, types)
        ])
        vertex = np.frombuffer(f.read(n_vertex * dtype.itemsize), dtype=dtype, count=n_vertex)
        faces = np.empty(n_face, dtype=np.dtype([('count', 'u1'), ('idx', '<i4', (3,))]))
        faces = np.frombuffer(f.read(n_face * faces.itemsize), dtype=faces.dtype, count=n_face)
    return vertex, faces['idx'].astype(np.int32)


def write_colored_ply(path: Path, vertices, faces, colors):
    path.parent.mkdir(parents=True, exist_ok=True)
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    colors = np.rint(np.clip(colors, 0.0, 1.0) * 255.0).astype(np.uint8)
    vdata = np.empty(vertices.shape[0], dtype=np.dtype([
        ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
        ('red', 'u1'), ('green', 'u1'), ('blue', 'u1'),
    ]))
    vdata['x'], vdata['y'], vdata['z'] = vertices.T
    vdata['red'], vdata['green'], vdata['blue'] = colors.T
    fdata = np.empty(faces.shape[0], dtype=np.dtype([('count', 'u1'), ('indices', '<i4', (3,))]))
    fdata['count'] = 3
    fdata['indices'] = faces
    with open(path, 'wb') as f:
        f.write(b'ply\nformat binary_little_endian 1.0\n')
        f.write(f'element vertex {vertices.shape[0]}\n'.encode())
        f.write(b'property float x\nproperty float y\nproperty float z\n')
        f.write(b'property uchar red\nproperty uchar green\nproperty uchar blue\n')
        f.write(f'element face {faces.shape[0]}\n'.encode())
        f.write(b'property list uchar int vertex_indices\nend_header\n')
        vdata.tofile(f)
        fdata.tofile(f)


def vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(vertices, dtype=np.float64)
    tri = vertices[faces]
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    for i in range(3):
        np.add.at(normals, faces[:, i], face_normals)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(length, 1e-12)


@torch.no_grad()
def bake_colors(model, cloth_vertices: torch.Tensor, cloth_faces: np.ndarray,
                chunk: int = 8192):
    """Sample the NeRF just inside the iso-surface and keep the densest sample.

    Querying exactly on the marching-cubes surface can land in near-empty space
    after the DeRF displacement, where RGB is unconstrained and appears white.
    A few millimetres along the inward normal gives the garment's colour.
    """
    v_np = cloth_vertices.detach().cpu().numpy()
    normals = vertex_normals(v_np, cloth_faces).astype(np.float32)
    offsets = [0.0, 0.004, 0.008, 0.012]
    best_sigma = np.full(v_np.shape[0], -np.inf, dtype=np.float32)
    best_rgb = np.ones_like(v_np, dtype=np.float32)

    for offset in offsets:
        query = cloth_vertices - torch.from_numpy(
            normals * offset).to(cloth_vertices.device)
        rgbs, sigmas = [], []
        for start in range(0, query.shape[0], chunk):
            part = query[start:start + chunk][None]
            part_rgb, part_sigma = model.query_canonical_space(part, use_fine=False)
            rgbs.append(part_rgb[0].cpu().numpy())
            sigmas.append(part_sigma[0].reshape(-1).cpu().numpy())
        rgb = np.concatenate(rgbs, 0)
        sigma = np.concatenate(sigmas, 0)
        take = sigma > best_sigma
        best_rgb[take] = rgb[take]
        best_sigma[take] = sigma[take]
        print(f'[SCARF]   offset {offset*1000:.0f} mm: sigma mean '
              f'{sigma.mean():.1f}, selected {int(take.sum())}')

    cond = torch.ones([1, model.cond_dim], device=model.verts.device)
    body_rgb = model.mlp_tex(model.verts[None], cond)[0].cpu().numpy()
    return best_rgb, body_rgb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subjects', nargs='+', default=None)
    parser.add_argument('--out', default='/home/zlimk/projects/Interactive-avatar/staging/scarf')
    args = parser.parse_args()

    cfg_path = Path(__file__).resolve().parent / 'subjects.json'
    subjects = {s['id']: s for s in json.loads(cfg_path.read_text())['subjects']}
    wanted = args.subjects or list(subjects)
    device = torch.device('cuda:0')
    out_root = Path(args.out)

    for subject in wanted:
        cfg_subject = subjects[subject]
        take = cfg_subject['take']
        poses = cfg_subject['poses']
        eval_root = Path(cfg_subject['scarf_eval'])

        cfg, model = ev.load_model(subject, 'hybrid', device)
        canonical = eval_root / 'canonical'
        cloth_v, cloth_f = read_ply_mesh(canonical / 'cloth.ply')
        body_v, _ = read_ply_mesh(canonical / 'body.ply')
        cloth_t = torch.stack([
            torch.from_numpy(np.ascontiguousarray(cloth_v['x'])),
            torch.from_numpy(np.ascontiguousarray(cloth_v['y'])),
            torch.from_numpy(np.ascontiguousarray(cloth_v['z'])),
        ], 1).float().to(device)
        cloth_rgb, body_rgb = bake_colors(model, cloth_t, cloth_f)
        print(f'[SCARF] {subject} take={take} cloth={cloth_rgb.shape} '
              f'body={body_rgb.shape}')

        expected = cloth_v.shape[0] + body_v.shape[0]
        for pose in poses:
            frame = int(pose['frame'])
            mesh_path = eval_root / 'test' / take / 'mesh' / f'mesh-f{frame:05d}.ply'
            vertex, faces = read_ply_mesh(mesh_path)
            if vertex.shape[0] != expected:
                raise ValueError(
                    f'{mesh_path}: {vertex.shape[0]} verts, expected {expected} '
                    '(cloth + body).'
                )
            colors = np.concatenate([cloth_rgb, body_rgb], axis=0)
            out = out_root / subject / pose['id'] / 'surface.ply'
            write_colored_ply(
                out,
                np.stack([vertex['x'], vertex['y'], vertex['z']], 1),
                faces, colors,
            )
            print(f'[SCARF] wrote {out} ({vertex.shape[0]} verts, {faces.shape[0]} faces)')

        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
