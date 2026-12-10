#!/usr/bin/env python
"""Export posed ExAvatar Gaussians and tracked mesh for the web comparison.

ExAvatar (CVPR 2024) predicts one Gaussian per upsampled SMPL-X vertex from a
pose-conditioned triplane. The checkpoint stores the networks, not per-Gaussian
attributes, so this script runs the model for the requested test frames and
writes standard INRIA 3DGS PLYs (SH degree 0) plus the tracked mesh.

Run with the `exavatar` conda environment:
    python scripts/export_exavatar.py --subjects 00021 00036 --out staging/exavatar
"""
from __future__ import annotations

import argparse
import json
import os
import os.path as osp
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path('/home/zlimk/projects/ExAvatar')
MAIN = REPO / 'main'
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(MAIN))
os.chdir(MAIN)

from config import cfg  # noqa: E402

cfg.set_dataset('XHumans')

from base import Tester  # noqa: E402

SH_C0 = 0.28209479177387814
OPACITY_LOGIT = 10.0  # ExAvatar uses opaque Gaussians (sigmoid(10) ~= 0.99995)


def write_ply_header(f, n_vertex, fields):
    f.write(b'ply\n')
    f.write(b'format binary_little_endian 1.0\n')
    f.write(f'element vertex {n_vertex}\n'.encode())
    for name, kind in fields:
        f.write(f'property {kind} {name}\n'.encode())
    f.write(b'end_header\n')


def write_splat_ply(path: Path, xyz, rgb, scale):
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, dtype=np.float32)
    rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    scale = np.asarray(scale, dtype=np.float32)
    n = xyz.shape[0]

    data = np.zeros(
        n,
        dtype=np.dtype([
            ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
            ('nx', '<f4'), ('ny', '<f4'), ('nz', '<f4'),
            ('f_dc_0', '<f4'), ('f_dc_1', '<f4'), ('f_dc_2', '<f4'),
            ('opacity', '<f4'),
            ('scale_0', '<f4'), ('scale_1', '<f4'), ('scale_2', '<f4'),
            ('rot_0', '<f4'), ('rot_1', '<f4'), ('rot_2', '<f4'), ('rot_3', '<f4'),
        ]),
    )
    data['x'], data['y'], data['z'] = xyz.T
    dc = (rgb - 0.5) / SH_C0
    data['f_dc_0'], data['f_dc_1'], data['f_dc_2'] = dc.T
    data['opacity'] = OPACITY_LOGIT
    log_scale = np.log(np.maximum(scale, 1e-12))
    data['scale_0'], data['scale_1'], data['scale_2'] = log_scale.T
    data['rot_0'] = 1.0  # identity quaternion (w, x, y, z)

    fields = [(name, 'float') for name in data.dtype.names]
    with open(path, 'wb') as f:
        write_ply_header(f, n, fields)
        data.tofile(f)
    return n


def write_mesh_ply(path: Path, vertices, faces):
    path.parent.mkdir(parents=True, exist_ok=True)
    vertices = np.asarray(vertices, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    vertex_data = np.empty(
        vertices.shape[0], dtype=np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4')])
    )
    vertex_data['x'], vertex_data['y'], vertex_data['z'] = vertices.T
    face_data = np.empty(
        faces.shape[0], dtype=np.dtype([('count', 'u1'), ('indices', '<i4', (3,))])
    )
    face_data['count'] = 3
    face_data['indices'] = faces
    with open(path, 'wb') as f:
        f.write(b'ply\n')
        f.write(b'format binary_little_endian 1.0\n')
        f.write(f'element vertex {vertices.shape[0]}\n'.encode())
        f.write(b'property float x\nproperty float y\nproperty float z\n')
        f.write(f'element face {faces.shape[0]}\n'.encode())
        f.write(b'property list uchar int vertex_indices\n')
        f.write(b'end_header\n')
        vertex_data.tofile(f)
        face_data.tofile(f)


def pose_dict(tester, capture: str, frame: int):
    return tester.model.module.smplx_param_dict([capture], [frame])[0]


def canonical_pose(tester, template_capture: str, template_frame: int):
    """Zero SMPL-X pose at the world origin (matches the dataset canonical frame)."""
    template = pose_dict(tester, template_capture, template_frame)
    out = {}
    for name, value in template.items():
        if name in ('root_pose', 'body_pose', 'jaw_pose', 'leye_pose', 'reye_pose',
                    'lhand_pose', 'rhand_pose', 'expr', 'trans'):
            out[name] = torch.zeros_like(value)
        else:
            out[name] = value
    return out


@torch.no_grad()
def export_one(tester, smplx_param, out_dir: Path):
    assets, refined, _, _ = tester.model.module.human_gaussian(smplx_param)
    faces = tester.model.module.clothed_faces
    if faces.ndim == 3:
        faces = faces[0]
    n = write_splat_ply(
        out_dir / 'splats.ply',
        refined['mean_3d'].detach().cpu().numpy(),
        refined['rgb'].detach().cpu().numpy(),
        refined['scale'].detach().cpu().numpy(),
    )
    write_mesh_ply(
        out_dir / 'geometry.ply',
        refined['mean_3d'].detach().cpu().numpy(),
        faces.detach().cpu().numpy(),
    )
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subjects', nargs='+', default=None)
    parser.add_argument('--epoch', default='24')
    parser.add_argument('--out', default='/home/zlimk/projects/Interactive-avatar/staging/exavatar')
    parser.add_argument('--no-canonical', action='store_true')
    args = parser.parse_args()

    cfg_path = Path(__file__).resolve().parent / 'subjects.json'
    subjects = {s['id']: s for s in json.loads(cfg_path.read_text())['subjects']}
    wanted = args.subjects or list(subjects)
    out_root = Path(args.out)
    base_model_dir = cfg.model_dir
    base_result_dir = cfg.result_dir

    for subject in wanted:
        cfg_subject = subjects[subject]
        take = cfg_subject['take']
        poses = cfg_subject['poses']
        # cfg.set_args() appends the subject to model_dir/result_dir; restore the
        # roots before each subject so a multi-subject run does not nest them.
        cfg.model_dir = base_model_dir
        cfg.result_dir = base_result_dir
        cfg.set_args(subject)
        tester = Tester(args.epoch)
        tester._make_batch_generator()
        tester._make_model()
        print(f'[ExAvatar] subject={subject} take={take} '
              f'poses={[p["id"] for p in poses]}')

        if not args.no_canonical:
            smplx_param = canonical_pose(tester, take, poses[0]['frame'])
            n = export_one(tester, smplx_param, out_root / subject / 'canonical')
            print(f'[ExAvatar] {subject} canonical: {n} Gaussians')

        for pose in poses:
            smplx_param = pose_dict(tester, take, pose['frame'])
            n = export_one(tester, smplx_param, out_root / subject / pose['id'])
            print(f'[ExAvatar] {subject} {pose["id"]}: {n} Gaussians')

        del tester
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
