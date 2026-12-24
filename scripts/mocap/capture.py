"""Estimate the lead dancer's SMPL body pose in every frame of a video.

Uses NLF (Neural Localizer Fields, Sarandi & Pons-Moll, NeurIPS 2024). The
TorchScript model carries its own person detector and body-model fitter, so no
separate SMPL files are needed. One dancer is followed through the clip; other
people in frame are ignored.

    python capture.py VIDEO OUT.npz [--start S] [--end S] [--pick center|left|right] [--threshold .3]

Output arrays (T frames, camera space, millimetres):
    pose     T x 24 x 3   SMPL axis-angle, joint 0 is the global orientation
    betas    T x 10       body shape
    trans    T x 3        SMPL translation
    joints   T x 24 x 3   fitted SMPL joints
    joints2d T x 24 x 2   their projection, in pixels of the decoded frame
    unc      T x 24       per-joint uncertainty of the nonparametric estimate
    valid    T            False where the dancer was not found
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision  # noqa: F401  (registers the ops the TorchScript model needs)

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / '.cache/mocap/models/nlf_l_multi_0.3.2.patch6.torchscript'


def find_tool(name):
    import shutil
    found = shutil.which(name)
    if found:
        return found
    packages = Path.home() / 'AppData/Local/Microsoft/WinGet/Packages'
    for candidate in sorted(packages.glob(f'Gyan.FFmpeg*/**/bin/{name}.exe')):
        return str(candidate)
    raise SystemExit(f'{name} not found on PATH')


def probe(video):
    out = subprocess.run([find_tool('ffprobe'), '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                          'stream=width,height,r_frame_rate', '-show_entries', 'format=duration', '-of', 'json', str(video)],
                         capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    stream = data['streams'][0]
    num, den = stream['r_frame_rate'].split('/')
    return int(stream['width']), int(stream['height']), float(num) / float(den), float(data['format']['duration'])


def frames(video, width, height, start, end, crop):
    """Decoded RGB frames, streamed so a long video never sits in memory."""
    filters = []
    if crop:
        filters.append(f'crop={crop}')
    command = [find_tool('ffmpeg'), '-v', 'error', '-ss', f'{start:.3f}', '-i', str(video), '-t', f'{end - start:.3f}', '-an']
    if filters:
        command += ['-vf', ','.join(filters)]
    command += ['-f', 'rawvideo', '-pix_fmt', 'rgb24', '-']
    process = subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=width * height * 3 * 4)
    size = width * height * 3
    while True:
        raw = process.stdout.read(size)
        if len(raw) < size:
            break
        yield np.frombuffer(raw, np.uint8).reshape(height, width, 3)
    process.stdout.close()
    process.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('video')
    parser.add_argument('output')
    parser.add_argument('--start', type=float, default=0)
    parser.add_argument('--end', type=float, default=None)
    parser.add_argument('--pick', default='center', choices=['center', 'left', 'right'])
    parser.add_argument('--crop', default=None, help='ffmpeg crop w:h:x:y applied before estimation')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--aug', type=int, default=5, help='test-time augmentations per frame')
    parser.add_argument('--fov', type=float, default=55)
    parser.add_argument('--threshold', type=float, default=.3, help='person detector confidence; lower it for a lone stylised figure (a render, a mannequin)')
    args = parser.parse_args()

    width, height, fps, duration = probe(args.video)
    end = min(duration, args.end if args.end is not None else duration)
    if args.crop:
        width, height = (int(v) for v in args.crop.split(':')[:2])
    device = torch.device('cuda')
    model = torch.jit.load(str(MODEL), map_location=device).eval()

    keys = ['pose', 'betas', 'trans', 'joints3d', 'joints2d', 'joint_uncertainties']
    rows = {key: [] for key in keys}
    valid, others = [], []
    previous = None  # last accepted pelvis, mm
    lost = 0         # consecutive frames without the tracked dancer
    started = time.time()

    def flush(batch):
        nonlocal previous, lost
        images = torch.from_numpy(np.stack(batch)).to(device).permute(0, 3, 1, 2)
        with torch.inference_mode(), torch.device('cuda'):
            pred = model.detect_smpl_batched(images, default_fov_degrees=args.fov, num_aug=args.aug, internal_batch_size=64,
                                             detector_threshold=args.threshold, max_detections=8)
        for i in range(len(batch)):
            pelvis = pred['joints3d'][i][:, 0].float().cpu().numpy() if len(pred['joints3d'][i]) else np.zeros((0, 3))
            choice = -1
            if len(pelvis):
                if previous is not None:
                    distance = np.linalg.norm(pelvis - previous, axis=1)
                    if distance.min() < 700:
                        choice = int(distance.argmin())
                    elif lost >= 3:
                        previous = None  # a cut to another shot: find the dancer again
                if previous is None:
                    centre = pred['joints2d'][i][:, 0, 0].float().cpu().numpy()
                    target = {'center': width / 2, 'left': 0, 'right': width}[args.pick]
                    # Prefer the nearest person when several are equally placed.
                    score = np.abs(centre - target) / width + pelvis[:, 2] / 20000
                    choice = int(score.argmin())
            others.append(len(pelvis))
            lost = lost + 1 if choice < 0 else 0
            if choice < 0:
                valid.append(False)
                for key in keys:
                    rows[key].append(None)
                continue
            previous = pelvis[choice]
            valid.append(True)
            for key in keys:
                rows[key].append(pred[key][i][choice].float().cpu().numpy())

    batch, count = [], 0
    for frame in frames(args.video, width, height, args.start, end, args.crop):
        batch.append(frame)
        count += 1
        if len(batch) == args.batch:
            flush(batch)
            batch = []
            if count % (args.batch * 20) == 0:
                print(f'  {count} frames, {count / (time.time() - started):.1f} fps', flush=True)
    if batch:
        flush(batch)

    valid = np.array(valid)
    if not valid.any():
        raise SystemExit('No dancer found')
    out = {}
    for key in keys:
        shape = next(r for r in rows[key] if r is not None).shape
        out[key] = np.stack([r if r is not None else np.full(shape, np.nan, np.float32) for r in rows[key]])
    np.savez_compressed(args.output, pose=out['pose'].reshape(len(valid), -1, 3), betas=out['betas'], trans=out['trans'],
                        joints=out['joints3d'], joints2d=out['joints2d'], unc=out['joint_uncertainties'], valid=valid,
                        people=np.array(others), fps=fps, start=args.start, size=np.array([width, height]), fov=args.fov)
    print(f'{args.output}: {len(valid)} frames at {fps:.3f} fps, {int((~valid).sum())} missing, '
          f'{count / (time.time() - started):.1f} fps overall')


if __name__ == '__main__':
    sys.exit(main())
