#!/usr/bin/env python
"""Export posed SplattingAvatar Gaussians and tracked mesh for the web comparison.

SplattingAvatar embeds each Gaussian on a triangle of the SMPL-X mesh. Given a
test frame, this script deforms the embedded Gaussians and writes a standard
INRIA 3DGS PLY (SH degree 0) plus the posed tracked mesh.

Run with the `splatting` conda environment:
    python scripts/export_splattingavatar.py --subjects 00021 00036 --out staging/splattingavatar
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path('/home/zlimk/projects/SplattingAvatar')
sys.path.insert(0, str(REPO))
os.chdir(REPO)

from dataset.dataset_helper import make_frameset_data  # noqa: E402
from model import libcore  # noqa: E402
from model.splatting_avatar_model import SplattingAvatarModel  # noqa: E402

CONFIGS = ['configs/splatting_avatar.yaml', 'configs/xhuman.yaml']
SMPLX_ROOT = '/home/zlimk/projects/datasets/human_model_files/smplx'
DATA_ROOT = Path('/home/zlimk/projects/datasets/XHuman')
OUTPUTS = Path('/home/zlimk/projects/SplattingAvatar/outputs')

# Output directory that holds the trained model for each subject. 00021 has a
# second run; the 1488825 artifact set is the one used for the reported numbers.
MODEL_RUNS = {
    '00021': OUTPUTS / 'xhuman_zju_1488825' / 'xhuman' / '00021',
    '00036': OUTPUTS / 'xhuman_zju_1488825' / 'xhuman' / '00036',
}


def write_ply(path: Path, vertices, faces=None, colors=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    vertices = np.asarray(vertices, dtype=np.float32)
    vertex_fields = [('x', '<f4'), ('y', '<f4'), ('z', '<f4')]
    colors_u8 = None
    if colors is not None:
        colors_u8 = np.rint(np.clip(colors, 0, 1) * 255).astype(np.uint8)
        vertex_fields += [('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    vdata = np.empty(vertices.shape[0], dtype=np.dtype(vertex_fields))
    vdata['x'], vdata['y'], vdata['z'] = vertices.T
    if colors_u8 is not None:
        vdata['red'], vdata['green'], vdata['blue'] = colors_u8.T
    with open(path, 'wb') as f:
        f.write(b'ply\nformat binary_little_endian 1.0\n')
        f.write(f'element vertex {vertices.shape[0]}\n'.encode())
        for name, kind in vertex_fields:
            f.write(f'property {"float" if kind.startswith("<f") else "uchar"} {name}\n'.encode())
        if faces is None:
            f.write(b'end_header\n')
            vdata.tofile(f)
            return
        faces = np.asarray(faces, dtype=np.int32)
        fdata = np.empty(faces.shape[0], dtype=np.dtype([('count', 'u1'), ('indices', '<i4', (3,))]))
        fdata['count'] = 3
        fdata['indices'] = faces
        f.write(f'element face {faces.shape[0]}\n'.encode())
        f.write(b'property list uchar int vertex_indices\nend_header\n')
        vdata.tofile(f)
        fdata.tofile(f)


def write_splat_ply(path: Path, xyz, rotation, scale_log, opacity_logit, f_dc):
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, dtype=np.float32)
    n = xyz.shape[0]
    data = np.zeros(n, dtype=np.dtype([
        ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
        ('nx', '<f4'), ('ny', '<f4'), ('nz', '<f4'),
        ('f_dc_0', '<f4'), ('f_dc_1', '<f4'), ('f_dc_2', '<f4'),
        ('opacity', '<f4'),
        ('scale_0', '<f4'), ('scale_1', '<f4'), ('scale_2', '<f4'),
        ('rot_0', '<f4'), ('rot_1', '<f4'), ('rot_2', '<f4'), ('rot_3', '<f4'),
    ]))
    data['x'], data['y'], data['z'] = xyz.T
    data['f_dc_0'], data['f_dc_1'], data['f_dc_2'] = np.asarray(f_dc, dtype=np.float32).T
    data['opacity'] = np.asarray(opacity_logit, dtype=np.float32).reshape(n)
    data['scale_0'], data['scale_1'], data['scale_2'] = np.asarray(scale_log, dtype=np.float32).T
    data['rot_0'], data['rot_1'], data['rot_2'], data['rot_3'] = np.asarray(rotation, dtype=np.float32).T
    with open(path, 'wb') as f:
        f.write(b'ply\nformat binary_little_endian 1.0\n')
        f.write(f'element vertex {n}\n'.encode())
        for name in data.dtype.names:
            f.write(f'property float {name}\n'.encode())
        f.write(b'end_header\n')
        data.tofile(f)


def build_config(subject: str):
    dat_dir = str(DATA_ROOT / subject)
    config = libcore.load_from_config(
        CONFIGS,
        cli_args=[
            f'dataset.dat_dir={dat_dir}',
            f'dataset.smplx_model_path={SMPLX_ROOT}',
        ],
    )
    return config


def export_posed(gs_model, frameset, capture: str, frame: int, out_dir: Path):
    meta = getattr(frameset, 'frame_meta', None)
    if meta is None:
        raise RuntimeError('Frameset does not expose frame_meta; cannot select an exact frame.')
    idx = next(
        (i for i, m in enumerate(meta)
         if m['take_name'] == capture and int(m['frm_idx']) == int(frame)),
        None,
    )
    if idx is None:
        raise KeyError(f'Frame {capture}/{frame} not found in frameset.')
    batch = frameset[idx]
    gs_model.update_to_posed_mesh(batch['mesh_info'])
    with torch.no_grad():
        xyz = gs_model.get_xyz.detach().cpu().numpy()
        rotation = gs_model.get_rotation.detach().cpu().numpy()
        scale_log = torch.log(gs_model.get_scaling).detach().cpu().numpy()
        opacity_logit = gs_model._opacity.detach().cpu().numpy()
        f_dc = gs_model._features_dc.detach().transpose(1, 2).flatten(1).cpu().numpy()
    write_splat_ply(out_dir / 'splats.ply', xyz, rotation, scale_log, opacity_logit, f_dc)
    mesh = batch['mesh_info']
    write_ply(
        out_dir / 'geometry.ply',
        mesh['mesh_verts'].detach().cpu().numpy(),
        mesh['mesh_faces'].detach().cpu().numpy(),
    )
    return xyz.shape[0]


def export_canonical(gs_model, frameset, out_dir: Path):
    gs_model.update_to_cano_mesh()
    with torch.no_grad():
        xyz = gs_model.get_xyz.detach().cpu().numpy()
        rotation = gs_model.get_rotation.detach().cpu().numpy()
        scale_log = torch.log(gs_model.get_scaling).detach().cpu().numpy()
        opacity_logit = gs_model._opacity.detach().cpu().numpy()
        f_dc = gs_model._features_dc.detach().transpose(1, 2).flatten(1).cpu().numpy()
    write_splat_ply(out_dir / 'splats.ply', xyz, rotation, scale_log, opacity_logit, f_dc)
    mesh = frameset.get_canonical_mesh()
    write_ply(
        out_dir / 'geometry.ply',
        mesh['mesh_verts'].detach().cpu().numpy(),
        mesh['mesh_faces'].detach().cpu().numpy(),
    )
    return xyz.shape[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subjects', nargs='+', default=None)
    parser.add_argument('--out', default='/home/zlimk/projects/Interactive-avatar/staging/splattingavatar')
    parser.add_argument('--no-canonical', action='store_true')
    args = parser.parse_args()

    cfg_path = Path(__file__).resolve().parent / 'subjects.json'
    subjects = {s['id']: s for s in json.loads(cfg_path.read_text())['subjects']}
    wanted = args.subjects or list(subjects)
    out_root = Path(args.out)

    for subject in wanted:
        cfg_subject = subjects[subject]
        take = cfg_subject['take']
        poses = cfg_subject['poses']
        pc_dir = Path(cfg_subject['sa_model']) / 'point_cloud' / 'iteration_30000'
        config = build_config(subject)
        gs_model = SplattingAvatarModel(config.model, verbose=True).cuda()
        gs_model.load_ply(str(pc_dir / 'point_cloud.ply'))
        gs_model.load_from_embedding(str(pc_dir / 'embedding.json'))
        frameset = make_frameset_data(config.dataset, split='test')
        print(f'[SplattingAvatar] subject={subject} take={take} '
              f'poses={[p["id"] for p in poses]} test frames={len(frameset)}')

        if not args.no_canonical:
            n = export_canonical(gs_model, frameset, out_root / subject / 'canonical')
            print(f'[SplattingAvatar] {subject} canonical: {n} Gaussians')
        for pose in poses:
            n = export_posed(
                gs_model, frameset, take, pose['frame'],
                out_root / subject / pose['id'],
            )
            print(f'[SplattingAvatar] {subject} {pose["id"]}: {n} Gaussians')

        del gs_model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
