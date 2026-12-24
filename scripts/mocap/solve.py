"""Turn a camera-space SMPL capture (capture.py) into a take on the shared dance rig.

    python solve.py CAPTURE.npz TAKE.npz [--cuts] [--planted] [--trunk]

Steps: reject and bridge bad frames, split at video cuts, find the floor and
build a gravity-aligned world, low-pass each continuous shot, retarget joint
rotations onto the canonical Mixamo rest pose, and derive a hip height that
keeps the supporting foot on the floor while preserving real airtime.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
SMPL_PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21])
SMPL_CHILD = {1: 4, 2: 5, 3: 6, 4: 7, 5: 8, 6: 9, 7: 10, 8: 11, 9: 12, 12: 15, 13: 16, 14: 17, 16: 18, 17: 19, 18: 20, 19: 21, 20: 22, 21: 23}
SMPL_MIRROR = np.array([0, 2, 1, 3, 5, 4, 6, 8, 7, 9, 11, 10, 12, 14, 13, 15, 17, 16, 19, 18, 21, 20, 23, 22])
BONE_TO_SMPL = {
    'Hips': 0, 'LeftUpLeg': 1, 'RightUpLeg': 2, 'Spine': 3, 'LeftLeg': 4, 'RightLeg': 5, 'Spine1': 6, 'LeftFoot': 7,
    'RightFoot': 8, 'Spine2': 9, 'LeftToeBase': 10, 'RightToeBase': 11, 'Neck': 12, 'LeftShoulder': 13, 'RightShoulder': 14,
    'Head': 15, 'LeftArm': 16, 'RightArm': 17, 'LeftForeArm': 18, 'RightForeArm': 19, 'LeftHand': 20, 'RightHand': 21,
}
BONE_CHILD = {
    'Spine': 'Spine1', 'Spine1': 'Spine2', 'Spine2': 'Neck', 'Neck': 'Head',
    **{f'{s}{a}': f'{s}{b}' for s in ('Left', 'Right') for a, b in [('Shoulder', 'Arm'), ('Arm', 'ForeArm'), ('ForeArm', 'Hand'), ('Hand', 'HandMiddle1'), ('UpLeg', 'Leg'), ('Leg', 'Foot'), ('Foot', 'ToeBase')]},
}
# Low-pass cutoffs (Hz). Hands, feet and the head are the noisiest estimates.
CUTOFF = {0: 7.0, 1: 8.0, 2: 8.0, 4: 8.5, 5: 8.5, 7: 6.0, 8: 6.0, 10: 4.0, 11: 4.0, 12: 5.0, 15: 5.0, 20: 5.0, 21: 5.0, 22: 3.0, 23: 3.0}
DEFAULT_CUTOFF = 7.0


def normalize(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Rig:
    def __init__(self):
        data = json.loads((HERE / 'rig.json').read_text())
        self.bones = data['bones']
        self.names = [b['name'] for b in self.bones]
        self.index = {n: i for i, n in enumerate(self.names)}
        self.parent = [self.index[b['parent']] if b['parent'] else -1 for b in self.bones]
        self.world = R.from_quat([b['world'] for b in self.bones])
        self.parent_world = R.from_quat([b['parentWorld'] for b in self.bones])
        self.local = R.from_quat([b['rotation'] for b in self.bones])
        self.offset = np.array([b['position'] for b in self.bones])
        self.fingers = {self.index[n]: R.from_quat(q) for n, q in data['fingers'].items()}
        self.track_order = data['trackOrder']
        self.rest = np.zeros((len(self.bones), 3))
        for i, p in enumerate(self.parent):
            self.rest[i] = (self.rest[p] if p >= 0 else 0) + self.parent_world[i].apply(self.offset[i])
        # Sole contact points in each foot's rest frame: heel, ball, toe tip.
        self.soles = []
        for side in ('Left', 'Right'):
            foot, toe = self.index[f'{side}Foot'], self.index[f'{side}ToeBase']
            for bone, point in [(foot, [self.rest[foot][0], 0, self.rest[foot][2] - .045]), (foot, [self.rest[toe][0], 0, self.rest[toe][2]]), (toe, [self.rest[toe][0], 0, self.rest[toe][2] + .075])]:
                self.soles.append((bone, self.world[bone].inv().apply(np.array(point) - self.rest[bone])))

    def forward(self, local, hips=None):
        """World rotations and joint positions for local rotations [T, B] (scipy Rotation list per bone)."""
        frames = len(local[0])
        world, position = [None] * len(self.bones), np.zeros((len(self.bones), frames, 3))
        for i, p in enumerate(self.parent):
            if p < 0:
                world[i] = self.parent_world[i] * local[i]
                position[i] = self.rest[i] if hips is None else hips
            else:
                world[i] = world[p] * local[i]
                position[i] = position[p] + world[p].apply(self.offset[i])
        return world, position

    def sole_points(self, world, position):
        return np.stack([position[bone] + world[bone].apply(point) for bone, point in self.soles])  # [6, T, 3]


def lowpass(values, fps, cutoff):
    if len(values) < 8 or cutoff >= fps * .45:
        return values
    b, a = butter(2, cutoff / (fps / 2))
    return filtfilt(b, a, values, axis=0, padlen=min(3 * max(len(a), len(b)), len(values) - 1))


def continuous(q):
    q = q.copy()
    dots = np.sum(q[1:] * q[:-1], axis=1)
    q[1:] *= np.cumprod(np.where(dots < 0, -1.0, 1.0))[:, None]
    return q


def smooth_rotations(matrices, fps, cutoff):
    q = continuous(R.from_matrix(matrices).as_quat())
    q = lowpass(q, fps, cutoff)
    return R.from_quat(normalize(q)).as_matrix()


def find_cuts(joints, pelvis, fps):
    """Frame indices where a new shot starts (jump cuts between takes)."""
    relative = joints - pelvis[:, None]
    step = np.linalg.norm(np.diff(relative, axis=0), axis=2).mean(1)  # mm per frame
    jump = np.linalg.norm(np.diff(pelvis, axis=0), axis=1)
    cuts = []
    for t in range(len(step)):
        typical = np.median(step[max(0, t - 6):t + 7])
        # A cut is a single-frame leap far above the motion around it. The size
        # of that leap does not depend on frame rate, so neither does the test.
        if (step[t] > 70 and step[t] > 3.2 * typical) or (jump[t] > 220 and jump[t] > 4 * np.median(jump[max(0, t - 6):t + 7]) + 40):
            cuts.append(t + 1)
    return cuts


def bridge(pose_matrices, joints, good):
    """Interpolate frames where the dancer was lost or the estimate is unreliable."""
    index = np.arange(len(good))
    known = index[good]
    if len(known) == len(index):
        return pose_matrices, joints
    nearest = np.clip(np.searchsorted(known, index), 1, len(known) - 1)
    lo, hi = known[nearest - 1], known[nearest]
    weight = np.clip((index - lo) / np.maximum(hi - lo, 1), 0, 1)
    out_pose, out_joints = pose_matrices.copy(), joints.copy()
    for t in index[~good]:
        w = weight[t]
        for j in range(pose_matrices.shape[1]):
            pair = R.from_matrix(pose_matrices[[lo[t], hi[t]], j])
            delta = (pair[0].inv() * pair[1]).as_rotvec()
            out_pose[t, j] = (pair[0] * R.from_rotvec(delta * w)).as_matrix()
        out_joints[t] = joints[lo[t]] * (1 - w) + joints[hi[t]] * w
    return out_pose, out_joints


def find_floor(joints, fps, shots):
    """Up direction and floor height (camera space) from where the feet rest."""
    toes = joints[:, [10, 11]]
    speed = np.zeros(toes.shape[:2])
    for a, b in shots:
        if b - a > 2:
            speed[a:b] = np.linalg.norm(np.gradient(toes[a:b], axis=0), axis=2) * fps
        else:
            speed[a:b] = 1e9
    prior = np.array([0, -1.0, 0])
    points = toes[speed < 220]
    if len(points) < 30:
        points = toes.reshape(-1, 3)
    height = points @ prior
    points = points[height < np.percentile(height, 45)]
    best = None
    for pitch in np.radians(np.arange(-30, 30.01, .5)):
        for roll in np.radians(np.arange(-6, 6.01, 1)):
            normal = R.from_euler('xz', [pitch, roll]).apply(prior)
            h = points @ normal
            spread = 1.4826 * np.median(np.abs(h - np.median(h)))
            cost = spread + .3 * np.degrees(np.hypot(pitch, 2 * roll))
            if best is None or cost < best[0]:
                best = (cost, normal, pitch, roll, spread)
    _, normal, pitch, roll, spread = best
    floor = np.median(points @ normal)
    depth = np.ptp(points @ np.array([0, 0, 1.0]))
    return normal, floor, {'pitch': float(np.degrees(pitch)), 'roll': float(np.degrees(roll)), 'spread_mm': float(spread), 'stance_points': int(len(points)), 'depth_range_mm': float(depth)}


# Share of body mass carried near each SMPL joint (pelvis and trunk dominate).
MASS = {0: .22, 3: .12, 6: .1, 9: .1, 12: .02, 15: .07, 1: .05, 2: .05, 4: .06, 5: .06, 7: .02, 8: .02, 16: .025, 17: .025, 18: .02, 19: .02, 20: .01, 21: .01}


def find_floor_planted(joints, fps):
    """Up direction and floor height for a figure whose feet stay planted (exercise demos).

    Feet that never move mark only two spots on the floor, which cannot fix a
    plane. Balance does: through a slow, controlled repetition the body's centre
    of mass stays above its feet, so the mean direction from the feet to the
    centre of mass is up. The line between the two planted toes lies in the
    floor, so the estimate is then made perpendicular to it.
    """
    weights = np.array(list(MASS.values())) / sum(MASS.values())
    mass = (joints[:, list(MASS)] * weights[None, :, None]).sum(1)
    # Mid-foot of each foot: halfway between the ankle and the ball of the foot.
    support = (joints[:, [7, 8]] + joints[:, [10, 11]]).mean(1) / 2
    up = normalize((mass - support).mean(0))
    toes = joints[:, 10] - joints[:, 11]
    speed = np.linalg.norm(np.gradient(joints[:, [10, 11]], axis=0), axis=2).max(1) * fps
    planted = speed < 150
    across = normalize(np.median(toes[planted] if planted.sum() > 10 else toes, axis=0))
    # Both toes on the floor: remove the part of `up` that runs along the line between them,
    # unless one foot is clearly off the floor (the line then climbs more than 20 degrees).
    climb = np.degrees(np.arcsin(abs(float(up @ across))))
    if climb < 20:
        up = normalize(up - (up @ across) * across)
    # A camera is held level: up has no sideways part in the picture. Two toes can only say otherwise when they
    # stand far apart across the picture (a lunge seen from the side); with the feet under the hips, a centimetre
    # of error in one toe would roll the whole figure two degrees. So with a narrow stance, keep the camera level
    # and let the toes decide the pitch only if one stands well behind the other.
    stance = np.median(np.linalg.norm(toes[planted] if planted.sum() > 10 else toes, axis=1))
    wide = float(np.clip((abs(across[0]) * stance - 250) / 400, 0, 1))
    pitch = np.arctan2(-up[2], -up[1])
    if abs(across[2]) * stance > 150 and climb < 20:
        pitch = np.arctan2(across[1], -across[2]) if across[2] < 0 else np.arctan2(-across[1], across[2])
    level = np.array([0, -np.cos(pitch), -np.sin(pitch)])
    up = normalize(wide * up + (1 - wide) * level)
    points = joints[:, [10, 11]][planted if planted.sum() > 10 else slice(None)].reshape(-1, 3)
    height = points @ up
    floor = np.percentile(height, 20)
    prior = np.array([0, -1.0, 0])
    return up, floor, {'pitch': float(np.degrees(np.arctan2(-up[2], -up[1]))), 'roll': float(np.degrees(np.arctan2(up[0], -up[1]))), 'spread_mm': float(1.4826 * np.median(np.abs(height - np.median(height)))),
                       'stance_points': int(len(points)), 'depth_range_mm': float(np.ptp(points[:, 2])), 'toe_line_climb_deg': float(climb), 'toes_apart_across_picture_mm': float(abs(across[0]) * stance), 'from_camera_up_deg': float(np.degrees(np.arccos(np.clip(up @ prior, -1, 1))))}


def world_basis(normal):
    x = normalize(np.array([1.0, 0, 0]) - normal * normal[0])
    return np.stack([x, normal, np.cross(x, normal)])  # rows: world X (image right), Y (up), Z (toward camera)


def align(a, b):
    """Shortest rotation taking unit vector a to b."""
    axis = np.cross(a, b)
    s, c = np.linalg.norm(axis), float(a @ b)
    if s < 1e-9:
        return R.identity()
    return R.from_rotvec(axis / s * np.arctan2(s, c))


def align_each(a, b):
    """Shortest rotations taking unit vectors a[T] to b[T]."""
    axis = np.cross(a, b)
    s, c = np.linalg.norm(axis, axis=1), np.sum(a * b, axis=1)
    return R.from_rotvec(axis / np.maximum(s, 1e-12)[:, None] * np.arctan2(s, c)[:, None])


def smpl_forward(world_rotations, rest):
    """Joint positions [T, 24, 3] relative to the pelvis, from world rotations and the fitted rest skeleton."""
    out = np.zeros((len(world_rotations), 24, 3))
    for j, p in enumerate(SMPL_PARENTS):
        if p >= 0:
            out[:, j] = out[:, p] + np.einsum('tij,j->ti', world_rotations[:, p], rest[j] - rest[p])
    return out


# SMPL places its spine, neck and collar joints differently from the dance rig: its chain zigzags
# (spine2 to spine3 runs 27 degrees forward, spine3 to neck 13 degrees back) and its segments have
# other lengths. Pointing the rig's bones along that zigzag carries the chest and the head several
# centimetres forward of where they were filmed.
TRUNK = ('Spine', 'Spine1', 'Spine2', 'Neck', 'LeftShoulder', 'RightShoulder')


def retarget(world_rotations, rest, rig, trunk=False):
    """SMPL world rotations [T, 24, 3, 3] and rest joints [24, 3] to rig-local rotations.

    Limbs copy the captured bone directions. With `trunk`, the spine, neck and collars instead turn
    by the captured amount from the rig's own rest pose, and the two lumbar bones lean together so
    that the line from mid-hip to the base of the neck points exactly where it did in the capture.
    """
    frames = len(world_rotations)
    target = {}
    for name, joint in BONE_TO_SMPL.items():
        i = rig.index[name]
        correction = R.identity()
        if name in BONE_CHILD and not (trunk and name in TRUNK):
            wanted = normalize(rest[SMPL_CHILD[joint]] - rest[joint])
            source = normalize(rig.rest[rig.index[BONE_CHILD[name]]] - rig.rest[i])
            correction = align(source, wanted)
        target[i] = R.from_matrix(world_rotations[:, joint]) * correction * rig.world[i]
    if trunk:
        captured = smpl_forward(world_rotations, rest)
        line = normalize(captured[:, 12] - (captured[:, 1] + captured[:, 2]) / 2)
        hips, spine, spine1, spine2, neck = (rig.index[n] for n in ('Hips', 'Spine', 'Spine1', 'Spine2', 'Neck'))
        mid = (rig.offset[rig.index['LeftUpLeg']] + rig.offset[rig.index['RightUpLeg']]) / 2
        # Mid-hip to neck = fixed part (pelvis and chest keep their captured rotation) + the lumbar part, which may lean.
        fixed = target[hips].apply(rig.offset[spine] - mid) + target[spine2].apply(rig.offset[neck])
        lumbar = target[spine].apply(rig.offset[spine1]) + target[spine1].apply(rig.offset[spine2])
        along = np.sum(line * fixed, axis=1)
        reach = along + np.sqrt(np.maximum(along ** 2 - np.sum(fixed ** 2, axis=1) + np.sum(lumbar ** 2, axis=1), 0))
        lean = align_each(normalize(lumbar), normalize(reach[:, None] * line - fixed))
        target[spine], target[spine1] = lean * target[spine], lean * target[spine1]
    world, local = [None] * len(rig.bones), [None] * len(rig.bones)
    for i, name in enumerate(rig.names):
        parent = world[rig.parent[i]] if rig.parent[i] >= 0 else R.from_quat(np.tile(rig.parent_world[i].as_quat(), (frames, 1)))
        if i in target:
            world[i] = target[i]
            local[i] = parent.inv() * world[i]
        else:
            # Fingers ride on the hand in a relaxed curl.
            local[i] = R.from_quat(np.tile(rig.fingers.get(i, rig.local[i]).as_quat(), (frames, 1)))
            world[i] = parent * local[i]
    return local


def mirror(world_rotations, rest):
    """Left/right reflection of a take in SMPL space."""
    flip = np.diag([-1.0, 1, 1])
    return flip @ world_rotations[:, SMPL_MIRROR] @ flip, (rest * [-1, 1, 1])[SMPL_MIRROR]


def hip_height(rig, local, captured, fps, shots):
    """Hip height (rig units) that rests the lowest sole on the floor, plus measured airtime."""
    world, position = rig.forward(local, hips=np.zeros(3))
    grounded = -rig.sole_points(world, position)[:, :, 1].min(0)
    height = grounded.copy()
    air = np.zeros(len(grounded))
    for a, b in shots:
        if b - a < 6:
            continue
        excess = captured[a:b] - grounded[a:b]
        excess = lowpass(excess - np.percentile(excess, 30), fps, 5.0)
        air[a:b] = np.maximum(0, excess - .025)
        height[a:b] = lowpass(grounded[a:b] + air[a:b], fps, 9.0)
    return height, air, grounded


def solve(capture_path, split_cuts=False, verbose=True, planted=False, trunk=False):
    d = np.load(capture_path)
    fps, frames = float(d['fps']), len(d['valid'])
    valid = d['valid'] & np.isfinite(d['pose']).all((1, 2))
    unc = np.nan_to_num(d['unc'], nan=1e3)
    body_unc = unc.mean(1)
    limit = max(2.2 * np.median(body_unc[valid]), 90)
    good = valid & (body_unc < limit)
    pose = R.from_rotvec(np.nan_to_num(d['pose']).reshape(-1, 3)).as_matrix().reshape(frames, 24, 3, 3)
    joints = np.nan_to_num(d['joints'])
    # Re-encoded uploads repeat frames; a repeat is a stall, not a pose.
    repeated = np.zeros(frames, bool)
    repeated[1:] = (np.abs(np.diff(joints, axis=0)).max((1, 2)) < 3.0) & good[1:] & good[:-1]
    present = good.copy()
    good &= ~repeated
    pose, joints = bridge(pose, joints, good)

    # Shots: continuous stretches between jump cuts (edited compilations only:
    # in one continuous performance a leap that size is a spin or a jump) and long dropouts.
    cuts = find_cuts(joints, joints[:, 0], fps) if split_cuts else []
    gap_start = None
    for t in range(frames):
        if not present[t] and gap_start is None:
            gap_start = t
        if present[t] and gap_start is not None:
            if t - gap_start > fps * .35:
                cuts += [gap_start, t]
            gap_start = None
    edges = sorted(set([0, frames] + [c for c in cuts if 0 < c < frames]))
    shots = [(a, b) for a, b in zip(edges[:-1], edges[1:])]

    # Camera-space world rotations, then the fitted rest skeleton by unposing.
    world = np.zeros_like(pose)
    for j, p in enumerate(SMPL_PARENTS):
        world[:, j] = pose[:, j] if p < 0 else world[:, p] @ pose[:, j]
    rest = np.zeros((24, 3))
    for j, p in enumerate(SMPL_PARENTS):
        if p >= 0:
            offsets = np.einsum('tji,tj->ti', world[good][:, p], (joints[good][:, j] - joints[good][:, p]))
            rest[j] = rest[p] + np.median(offsets, axis=0)

    normal, floor, floor_info = find_floor_planted(joints[good], fps) if planted else find_floor(joints[good], fps, [(0, int(good.sum()))])
    basis = world_basis(normal)
    rig = Rig()
    leg = np.linalg.norm(rest[4] - rest[1]) + np.linalg.norm(rest[7] - rest[4])
    rig_leg = np.linalg.norm(rig.offset[rig.index['LeftLeg']]) + np.linalg.norm(rig.offset[rig.index['LeftFoot']])
    scale = rig_leg / leg  # rig units per millimetre

    # Smooth the local pose within each shot, then rebuild world rotations in the gravity frame.
    smooth = pose.copy()
    for a, b in shots:
        for j in range(24):
            smooth[a:b, j] = smooth_rotations(pose[a:b, j], fps, CUTOFF.get(j, DEFAULT_CUTOFF))
    smooth[:, 0] = basis @ smooth[:, 0]
    world = np.zeros_like(smooth)
    for j, p in enumerate(SMPL_PARENTS):
        world[:, j] = smooth[:, j] if p < 0 else world[:, p] @ smooth[:, j]

    pelvis = (joints[:, 0] @ basis.T)
    pelvis[:, 1] -= floor
    root = pelvis * scale
    for a, b in shots:
        root[a:b] = lowpass(root[a:b], fps, 6.0)
    local = retarget(world, rest, rig, trunk)
    height, air, grounded = hip_height(rig, local, root[:, 1], fps, shots)
    # Captured joints in the gravity frame: rig units, floor at height zero.
    placed = smpl_forward(world, rest) * scale + root[:, None]

    quat = np.stack([rotation.as_quat() for rotation in local], axis=1)  # [T, B, 4]
    mirrored = np.stack([rotation.as_quat() for rotation in retarget(*mirror(world, rest), rig, trunk)], axis=1)
    for i in range(quat.shape[1]):
        quat[:, i] = continuous(quat[:, i])
        mirrored[:, i] = continuous(mirrored[:, i])
    info = {'frames': frames, 'fps': fps, 'missing': int((~good).sum()), 'repeated': int(repeated.sum()), 'shots': len(shots), 'scale': float(scale * 1000), 'floor': floor_info,
            'air_max': float(air.max()), 'median_uncertainty': float(np.median(body_unc[valid]))}
    if verbose:
        print(json.dumps(info))
    return {
        'quat': quat.astype(np.float32), 'quat_mirror': mirrored.astype(np.float32), 'height': height.astype(np.float32), 'air': air.astype(np.float32), 'root': root.astype(np.float32),
        'smpl_world': world.astype(np.float32), 'smpl_rest': rest.astype(np.float32), 'joints': placed.astype(np.float32), 'good': present, 'unc': body_unc.astype(np.float32),
        'shots': np.array(shots), 'fps': fps, 'start': float(d['start']), 'info': json.dumps(info),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('capture')
    parser.add_argument('take')
    parser.add_argument('--cuts', action='store_true', help='split at jump cuts (edited compilation videos)')
    parser.add_argument('--planted', action='store_true', help='the feet stay planted (exercise demos): find up from balance instead of from where moving feet rest')
    parser.add_argument('--trunk', action='store_true', help='keep the captured line from hips to neck instead of copying the directions of SMPL spine joints (exercise demos)')
    args = parser.parse_args()
    np.savez_compressed(args.take, **solve(args.capture, split_cuts=args.cuts, planted=args.planted, trunk=args.trunk))


if __name__ == '__main__':
    main()
