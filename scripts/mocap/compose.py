"""Assemble beat-synced phrases into dance clips for the shared library.

    python compose.py --source ID --from BEAT --counts N [--mirror] --out clip.json     one stretch, for review
    python compose.py --sheet scripts/mocap/dances.json [--only id,id]                  the catalogue dances

A dance is a list of blocks: {"src": video id, "from": beat, "counts": n, "mirror": bool, "yaw": degrees}.
Blocks play back to back on the stage's 120 BPM clock (15 frames per count at
30 fps). Where two blocks are not contiguous footage they are crossfaded just
ahead of the bar line, using the real follow-through of the outgoing phrase and
the real lead-in of the incoming one, so count one already belongs to the new phrase.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from clipio import Rig, clip_json, write_clip, SEAM
from solve import continuous, normalize

ROOT = Path(__file__).resolve().parents[2]
BEAT = ROOT / 'assets/reference/motions/beat'
OUT = ROOT / 'assets/reference/motions/captured-dances'
PER_BEAT = 15
BLEND_HALF = .4     # counts either side of the blend centre
BLEND_LEAD = .2     # the blend is centred this many counts before the bar line
TAIL = 10           # frames after the last count for the stage's loop seam


class Source:
    cache = {}

    def __init__(self, video_id):
        data = np.load(BEAT / f'{video_id}.npz')
        self.meta = json.loads(str(data['meta']))
        self.quat, self.mirror, self.height, self.quality = data['quat'], data['quat_mirror'], data['height'], data['quality']
        self.shots = self.meta['shots']

    @classmethod
    def get(cls, video_id):
        if video_id not in cls.cache:
            cls.cache[video_id] = cls(video_id)
        return cls.cache[video_id]

    def shot_at(self, beat):
        for shot in self.shots:
            if shot['first_beat'] - 1e-6 <= beat <= shot['first_beat'] + shot['beats'] + 1e-6:
                return shot
        raise ValueError(f"{self.meta['id']}: beat {beat} is outside every shot")

    def sample(self, shot, beats, mirror):
        """Frames at the given beat positions, held at the shot's edges."""
        index = np.clip(np.round((np.asarray(beats) - shot['first_beat']) * PER_BEAT).astype(int), 0, shot['frames'] - 1) + shot['frame']
        return (self.mirror if mirror else self.quat)[index].astype(np.float64), self.height[index].astype(np.float64), self.quality[index]

    def source_time(self, beat):
        return (beat + self.meta['shift']) / self.meta['rate']


def slerp(a, b, weight):
    """Per-bone spherical blend of quaternion arrays [F, B, 4] with weights [F]."""
    dot = np.sum(a * b, axis=-1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    dot = np.clip(np.abs(dot), 0, 1)
    theta = np.arccos(dot)
    w = weight[:, None, None]
    small = theta < 1e-4
    sin = np.where(small, 1, np.sin(theta))
    wa = np.where(small, 1 - w, np.sin((1 - w) * theta) / sin)
    wb = np.where(small, w, np.sin(w * theta) / sin)
    return normalize(a * wa + b * wb)


def turn(quat, hips, degrees):
    """Rotate the whole body about the vertical axis."""
    if not degrees:
        return quat
    out = quat.copy()
    out[:, hips] = (R.from_euler('y', degrees, degrees=True) * R.from_quat(quat[:, hips])).as_quat()
    return out


def build(blocks, rig):
    counts = [b['counts'] for b in blocks]
    edges = np.concatenate([[0], np.cumsum(counts)])
    frames = int(edges[-1]) * PER_BEAT + TAIL + 1
    x = np.arange(frames) / PER_BEAT  # clip position in counts
    hips = rig.index['Hips']

    def play(i):
        block = blocks[i]
        source = Source.get(block['src'])
        shot = source.shot_at(block['from'] + .5)
        quat, height, quality = source.sample(shot, block['from'] + (x - edges[i]), block.get('mirror', False))
        return turn(quat, hips, block.get('yaw', 0)), height, quality

    quat, height, quality = play(0)
    report = []
    for i in range(1, len(blocks)):
        previous, block = blocks[i - 1], blocks[i]
        # Back-to-back counts are continuous footage only inside one shot of the source.
        source = Source.get(block['src'])
        joined = (block['src'] == previous['src'] and block.get('mirror', False) == previous.get('mirror', False) and
                  abs(block['from'] - previous['from'] - previous['counts']) < 1e-6 and block.get('yaw', 0) == previous.get('yaw', 0) and
                  source.shot_at(previous['from'] + .5) is source.shot_at(block['from'] + .5))
        if joined:
            continue
        incoming = play(i)
        weight = np.clip((x - (edges[i] - BLEND_LEAD - BLEND_HALF)) / (2 * BLEND_HALF), 0, 1)
        weight = weight * weight * weight * (weight * (weight * 6 - 15) + 10)
        at = int(edges[i] * PER_BEAT)
        gap = 2 * np.degrees(np.arccos(np.clip(np.abs(np.sum(quat[at] * incoming[0][at], axis=-1)), 0, 1)))
        report.append({'at_count': int(edges[i]), 'largest_joint_gap_deg': float(gap.max()), 'joint': rig.names[int(gap.argmax())], 'mean_gap_deg': float(gap.mean())})
        quat = slerp(quat, incoming[0], weight)
        height = height * (1 - weight) + incoming[1] * weight
        quality = np.minimum(quality, incoming[2]) * ((weight > 0) & (weight < 1)) + np.where(weight >= 1, incoming[2], quality) * ((weight <= 0) | (weight >= 1))
    for b in range(quat.shape[1]):
        quat[:, b] = continuous(quat[:, b])
    return quat, height, {'counts': int(edges[-1]), 'seconds': float(edges[-1] / 2 + SEAM), 'splices': report, 'quality': float(np.mean(quality))}


def to_clip(blocks, name, rig):
    quat, height, info = build(blocks, rig)
    clip = clip_json(rig, quat, height, name=name)
    clip['duration'] = info['seconds']
    return clip, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sheet'); parser.add_argument('--only')
    parser.add_argument('--source'); parser.add_argument('--from', dest='start', type=float); parser.add_argument('--counts', type=int)
    parser.add_argument('--mirror', action='store_true'); parser.add_argument('--yaw', type=float, default=0); parser.add_argument('--out')
    args = parser.parse_args()
    rig = Rig()
    if args.source:
        source = Source.get(args.source)
        clip, info = to_clip([{'src': args.source, 'from': args.start, 'counts': args.counts, 'mirror': args.mirror, 'yaw': args.yaw}], 'review', rig)
        write_clip(args.out, clip)
        print(json.dumps({**info, 'video_start': source.source_time(args.start), 'review_rate': source.meta['rate'] / 2}))
        return
    sheet = json.loads(Path(args.sheet).read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    only = set(args.only.split(',')) if args.only else None
    for dance in sheet['dances']:
        if only and dance['id'] not in only:
            continue
        clip, info = to_clip(dance['blocks'], dance['label'], rig)
        write_clip(OUT / f"{dance['id']}.json", clip)
        (OUT / f"{dance['id']}.info.json").write_text(json.dumps({'id': dance['id'], **info, 'blocks': dance['blocks']}, indent=1))
        worst = max((s['largest_joint_gap_deg'] for s in info['splices']), default=0)
        print(f"{dance['id']}: {info['counts']} counts, {info['seconds']:.2f} s, {len(info['splices'])} splices (largest joint gap {worst:.0f} deg), quality {info['quality']:.2f}")


if __name__ == '__main__':
    main()
