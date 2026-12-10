#!/usr/bin/env python
"""Export D3Human vertex-coloured meshes for the web comparison.

D3Human's appearance is a view-independent neural albedo field defined in the
canonical SMPL-X frame (the eval renderer outputs kd directly). The posed mesh
topology is fixed and identical to merge_body_cloth.obj, so we:

  1. run the official eval setup (same checkpoint/config) for two test frames,
  2. sample kd once at the canonical (pre-LBS) vertex positions,
  3. write the posed meshes with that per-vertex colour array.

Run with the `d3human` conda environment from the D3Human-code repo:
    python scripts/export_d3human.py --subjects 00021 00036 --out staging/d3human
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path('/home/zlimk/projects/D3Human-code')
os.chdir(REPO)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts'))

SPEC = importlib.util.spec_from_file_location('d3h_eval', REPO / 'scripts' / 'eval_xhuman.py')
ev = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ev)

STATE = {
    'kd': None,
    'canon_saved': False,
    'subject': None,
    'web_out': None,
}


def linear_to_srgb(values: np.ndarray) -> np.ndarray:
    values = np.clip(values, 0.0, 1.0)
    return np.where(
        values <= 0.0031308,
        values * 12.92,
        1.055 * np.power(values, 1.0 / 2.4) - 0.055,
    )


def write_colored_ply(path: Path, vertices, faces, colors):
    path.parent.mkdir(parents=True, exist_ok=True)
    vertices = vertices.detach().float().cpu().numpy().astype(np.float32)
    faces = faces.detach().long().cpu().numpy().astype(np.int32)
    colors = colors.detach().float().cpu().numpy()
    # D3Human's kd is linear; PLY vertex colours are interpreted as sRGB by
    # three.js' PLYLoader, so encode to sRGB for display.
    colors = linear_to_srgb(colors)
    colors = np.rint(np.clip(colors, 0.0, 1.0) * 255.0).astype(np.uint8)
    if colors.shape[0] != vertices.shape[0]:
        raise ValueError(f'Colour/vertex mismatch: {colors.shape} vs {vertices.shape}')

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


def make_subset_dataset(base_cls, frame_ids: set[int]):
    class SubsetDataset(base_cls):
        _frame_ids = frame_ids

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            ids = type(self)._frame_ids
            if not ids:
                return
            n_all = len(self.manifest)
            selected = [i for i, entry in enumerate(self.manifest) if int(entry[0]) in ids]
            if not selected:
                raise RuntimeError(f'None of frames {sorted(ids)} exist in {self.base_dir}')
            full_manifest = list(self.manifest)
            self.manifest = [full_manifest[i] for i in selected]
            for name in ('mv', 'mvp', 'campos'):
                value = getattr(self, name, None)
                if torch.is_tensor(value) and value.shape[0] == n_all:
                    setattr(self, name, value[selected])
            for key, value in list(self.smplx_params.items()):
                if torch.is_tensor(value) and value.ndim >= 1 and value.shape[0] == n_all:
                    self.smplx_params[key] = value[selected]
            self.img_lists = [m[1] for m in self.manifest]
            self.normal_lists = [m[3] for m in self.manifest]
            self.msk_lists = [m[2] for m in self.manifest]
            self.cloth_msk_lists = [m[4] for m in self.manifest]
            self.n_images = len(selected)
            self.begin = 0
            self.end = self.n_images
            self.key_frame = list(range(self.n_images))
            print(f'[export] subset {self.base_dir}: {n_all} -> {self.n_images} frames')

    return SubsetDataset


def install_hooks():
    orig_render = ev.HmSDFTetsGeometry.render_seq
    orig_ply = ev.write_ascii_ply

    def render_seq(self, glctx, target, lgt, mat, *args, **kwargs):
        out = orig_render(self, glctx, target, lgt, mat, *args, **kwargs)
        canonical = out['tmp_nodeform_mesh']
        with torch.no_grad():
            tex = mat['kd_ks'].sample(canonical.v_pos.detach(), target['idx'][0])
            kd = tex[..., :3].detach()
        STATE['kd'] = kd
        if not STATE['canon_saved']:
            path = STATE['web_out'] / STATE['subject'] / 'canonical' / 'surface.ply'
            write_colored_ply(path, canonical.v_pos, canonical.t_pos_idx, kd)
            STATE['canon_saved'] = True
            print(f'[export] canonical surface -> {path}')
        return out

    def write_ply(path, vertices, faces):
        orig_ply(path, vertices, faces)
        if STATE['kd'] is None:
            return
        match = re.search(r'f(\d+)', Path(path).stem)
        if not match:
            return
        frame = int(match.group(1))
        pose_id = STATE.get('pose_by_frame', {}).get(frame, f'take10-f{frame:06d}')
        out = STATE['web_out'] / STATE['subject'] / pose_id / 'surface.ply'
        write_colored_ply(out, vertices, faces, STATE['kd'])
        print(f'[export] posed surface -> {out}')

    ev.HmSDFTetsGeometry.render_seq = render_seq
    ev.write_ascii_ply = write_ply


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subjects', nargs='+', default=None)
    parser.add_argument('--iteration', type=int, default=1000)
    parser.add_argument('--out', default=str(REPO.parent / 'Interactive-avatar' / 'staging' / 'd3human'))
    args = parser.parse_args()

    cfg_path = Path(__file__).resolve().parent / 'subjects.json'
    subjects = {s['id']: s for s in json.loads(cfg_path.read_text())['subjects']}
    wanted = args.subjects or list(subjects)

    install_hooks()
    web_out = Path(args.out)
    base_cls = ev.Dataset_split_xhuman

    for subject in wanted:
        cfg = subjects[subject]
        frames = [p['frame'] for p in cfg['poses']]
        pose_by_frame = {p['frame']: p['id'] for p in cfg['poses']}
        take = cfg['take']
        out_dir = REPO / 'res' / cfg['d3_run']
        if not out_dir.exists():
            raise FileNotFoundError(out_dir)
        STATE['subject'] = subject
        STATE['web_out'] = web_out
        STATE['pose_by_frame'] = pose_by_frame
        STATE['kd'] = None
        STATE['canon_saved'] = False
        ev.Dataset_split_xhuman = make_subset_dataset(base_cls, set(frames))

        eval_out = web_out / subject / '_eval'
        argv = [
            '-o', str(out_dir),
            '--folder_name', subject,
            '--dataset', 'xhuman',
            '--trainset_path', '/home/zlimk/projects/datasets/XHuman',
            '--config', 'configs/xhuman_fulltrain_1200x800.json',
            '--ckp-stage', 'split_cloth0',
            '--iteration', str(args.iteration),
            '--takes', take,
            '--output-dir', str(eval_out),
        ]
        print(f'[export] D3Human subject={subject} take={take} frames={frames} argv={argv}')
        ev.main(argv)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
