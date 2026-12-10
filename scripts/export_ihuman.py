#!/usr/bin/env python
"""Export posed iHuman Gaussians + carrier mesh for the web comparison.

iHuman renders 83,632 Gaussian splats, one per posed template face. Its test
loop only exposes the carrier mesh. This script composes the same Hydra config,
loads the checkpoint, and runs the deformer directly for the requested frames:

  - Gaussian attributes: centres, activated opacity/scale (inverted to the
    standard PLY logit/log convention), world-frame rotations, SH DC.
  - Carrier mesh: posed template vertices with the model's vertex colours.

Run with the `ihuman` conda environment:
    IHUMAN_SUBJECT=00021 IHUMAN_FRAMES="11 31" \
    python scripts/export_ihuman.py \
        --checkpoint outputs/xhuman_00021/model.ckpt --out staging/ihuman
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path('/home/zlimk/projects/ihuman')
sys.path.insert(0, str(REPO))
os.chdir(REPO)

from hydra import compose, initialize_config_dir  # noqa: E402
from hydra.utils import instantiate  # noqa: E402

from animatableGaussian.model.nerf_model import NeRFModel  # noqa: E402


def write_splat_ply(path: Path, verts, opacity, scales, rotations, shs):
    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = verts.detach().float().cpu().numpy().astype(np.float32)
    n = xyz.shape[0]
    op = opacity.detach().float().clamp(1e-6, 1 - 1e-6)
    op = torch.logit(op).cpu().numpy().reshape(n)
    scale = torch.log(scales.detach().float().clamp_min(1e-12)).cpu().numpy().astype(np.float32)
    rot = rotations.detach().float().cpu().numpy().astype(np.float32)
    f_dc = shs.detach().float()[:, 0, :].cpu().numpy().astype(np.float32)

    data = np.zeros(n, dtype=np.dtype([
        ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
        ('nx', '<f4'), ('ny', '<f4'), ('nz', '<f4'),
        ('f_dc_0', '<f4'), ('f_dc_1', '<f4'), ('f_dc_2', '<f4'),
        ('opacity', '<f4'),
        ('scale_0', '<f4'), ('scale_1', '<f4'), ('scale_2', '<f4'),
        ('rot_0', '<f4'), ('rot_1', '<f4'), ('rot_2', '<f4'), ('rot_3', '<f4'),
    ]))
    data['x'], data['y'], data['z'] = xyz.T
    data['f_dc_0'], data['f_dc_1'], data['f_dc_2'] = f_dc.T
    data['opacity'] = op
    data['scale_0'], data['scale_1'], data['scale_2'] = scale.T
    data['rot_0'], data['rot_1'], data['rot_2'], data['rot_3'] = rot.T

    with open(path, 'wb') as f:
        f.write(b'ply\nformat binary_little_endian 1.0\n')
        f.write(f'element vertex {n}\n'.encode())
        for name in data.dtype.names:
            f.write(f'property float {name}\n'.encode())
        f.write(b'end_header\n')
        data.tofile(f)
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subjects', nargs='+', default=None)
    parser.add_argument('--out', default='/home/zlimk/projects/Interactive-avatar/staging/ihuman')
    args = parser.parse_args()

    cfg_path = Path(__file__).resolve().parent / 'subjects.json'
    subjects = {s['id']: s for s in json.loads(cfg_path.read_text())['subjects']}
    wanted_subjects = args.subjects or list(subjects)
    out_root = Path(args.out)
    device = torch.device('cuda:0')

    for subject in wanted_subjects:
        cfg_subject = subjects[subject]
        take = cfg_subject['take']
        poses = cfg_subject['poses']
        wanted = {int(p['frame']): p['id'] for p in poses}

        with initialize_config_dir(config_dir=str(REPO / 'confs'), version_base='1.1'):
            opt = compose(config_name='xhuman_fine',
                          overrides=[f'dataset=xhuman/{subject}'])

        datamodule = instantiate(opt.dataset, train=False)
        model = NeRFModel.load_from_checkpoint(
            checkpoint_path=str(cfg_subject['ih_checkpoint']), opt=opt,
        )
        model = model.cuda().eval()

        loader = datamodule.test_dataloader()
        if isinstance(loader, (list, tuple)):
            loader = loader[0]
        found = set()
        print(f'[iHuman] subject={subject} take={take} '
              f'poses={[p["id"] for p in poses]}')

        for batch_idx, batch in enumerate(loader):
            batch = model.transfer_batch_to_device(batch, device, 0)
            metadata = model._test_item_metadata(batch, batch_idx)
            frame_id = int(metadata['frame_id'])
            if metadata.get('take') != take or frame_id not in wanted:
                continue
            with torch.no_grad():
                verts, opacity, scales, rotations, shs, _, verts_posed, _ = model.model(
                    time=batch['time'], is_use_ao=True, **batch['model_param'],
                )
            root = out_root / subject / wanted[frame_id]
            n = write_splat_ply(root / 'splats.ply', verts, opacity, scales,
                                rotations, shs)
            faces = model.model.faces[0] if model.model.faces.ndim == 3 else model.model.faces
            model._write_mesh_ply(
                root / 'geometry.ply', verts_posed, faces,
                vertex_colors=model._get_test_vertex_colors(),
            )
            print(f'[iHuman] {subject} {wanted[frame_id]}: {n} Gaussians -> {root}')
            found.add(frame_id)
            if found == set(wanted):
                break
        if found != set(wanted):
            raise RuntimeError(f'{subject}: missing frames {sorted(set(wanted) - found)}')
        del model, datamodule
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
