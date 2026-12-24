"""Write a solved exercise take as a clip that plays exactly as filmed.

    python exercise_clip.py TAKE.npz OUT.json [--name "Barbell Deadlift"] [--symmetric] [--once]

Dances are resampled on a beat grid and stay on the spot. An exercise demo is
the opposite: the timing is the clip's own, and the feet must stay planted
while the hips travel (a squat sits back, a lunge sinks between the feet).

The library clips are loops of one slow repetition, so the take is treated as
one period. Every joint is low-passed around the loop (the last frame runs
into the first), which removes the estimator's frame-to-frame jitter and the
jump at the seam without touching the movement: a repetition lasts seconds,
the jitter lives above 3 Hz. The clip ends on a copy of its first frame, so
its duration is the period. For every frame it also carries how firmly each
foot is on the floor, from the captured height of the ball of the foot; the
player (exercise.ts) pins planted feet and bends the toes there.

Two things are corrected before smoothing, because the estimator's body is not a character's: collars are kept
within what a collarbone does (limit_collars) and elbows and knees are made to hinge (hinge_limbs). Neither moves
where any bone points.

--symmetric is for lifts done with both hands alike (a press, a squat with
dumbbells). Where an arm points is seen in the picture and stays as captured;
how the wrist is turned is not, because the equipment hides the hand. So the
turn of each wrist and the twist of each forearm become the average of that
side and the other side's mirror image. --once keeps a take that does not
repeat as filmed (ends are not joined).

--supinate is for curls done palms up. A filmed person's forearm turn is the estimate the picture says least
about (the dumbbell covers the hand), and a curl came out held like a hammer curl. Each forearm is turned about its
own length until the palm faces the way the elbow folds (forward with the arm hanging, the shoulder at the top).
"""
import argparse
import json

import numpy as np
from scipy.signal import butter, filtfilt
from scipy.spatial.transform import Rotation as R

from clipio import Rig, clip_json, resample, write_clip
from solve import continuous, normalize

FPS = 30
# Low-pass cutoffs in Hz. The wrists are the least certain estimate and carry the equipment, so
# they are held steadiest; a wrist does not articulate quickly under load.
CUTOFF = {'Hand': 1.6, 'Head': 2.4, 'Neck': 2.4, 'ForeArm': 2.6, 'Shoulder': 2.6}
DEFAULT_CUTOFF = 3.0


def around(values, cutoff, loop):
    """Zero-phase low-pass of one period [T, ...]; with `loop` the filter runs across the seam."""
    b, a = butter(2, cutoff / (FPS / 2))
    if not loop:
        return filtfilt(b, a, values, axis=0, padlen=min(3 * max(len(a), len(b)), len(values) - 1))
    count = len(values)
    return filtfilt(b, a, np.concatenate([values] * 3), axis=0)[count:2 * count]


def halfway(a, b):
    return a * R.from_rotvec((a.inv() * b).as_rotvec() / 2)


def twist_about(rotation, axis):
    """The part of each rotation that turns about `axis`, a unit vector in the bone's own frame."""
    q = rotation.as_quat()
    twist = np.concatenate([(q[:, :3] @ axis)[:, None] * axis[None], q[:, 3:]], 1)
    size = np.linalg.norm(twist, axis=1, keepdims=True)
    return R.from_quat(np.where(size > 1e-9, twist / np.maximum(size, 1e-9), np.array([0, 0, 0, 1.0])))


# How far a collarbone may turn from rest, in degrees. The estimator shares an overhead reach between collar and
# shoulder the way SMPL's body does: 40 to 60 degrees at the collar, with a roll about its own length. On a character
# the collar carries the whole shoulder girdle (trapezius, upper chest, shoulder blade, the top of the lat), so that
# much turn balloons the back under a raised arm and wrings the deltoid. A real collarbone lifts about 30 degrees.
COLLAR = {'lift': 30.0, 'drop': 10.0, 'forward': 22.0, 'back': 18.0}


def limit_collars(rig, quat):
    """Keep each collar within COLLAR, without its roll. The upper arm takes over what the collar gives up, so every
    arm still points and turns exactly as captured; only the shoulder joint sits where a shoulder can be."""
    chest = rig.world[rig.index['Spine2']].inv()
    up, forward = chest.apply([0, 1.0, 0]), chest.apply([0, 0, 1.0])
    ease = lambda value, low, high: np.where(value >= 0, high * np.tanh(value / high), -low * np.tanh(-value / low))
    most = 0.0
    for side in ('Left', 'Right'):
        collar, arm = rig.index[f'{side}Shoulder'], rig.index[f'{side}Arm']
        rest, captured = rig.local[collar], R.from_quat(quat[:, collar])
        along = normalize(rest.apply(rig.offset[arm]))
        turn = captured * rest.inv()                                    # from rest, in the chest's frame
        swing = (turn * twist_about(turn, along).inv()).as_rotvec()
        ahead = normalize(forward - (forward @ along) * along)
        above = normalize(np.cross(ahead, along)); above *= np.sign(above @ up)
        lift_axis, forward_axis = np.cross(along, above), np.cross(along, ahead)  # turning about each carries the collar that way
        lift, reach = swing @ lift_axis, swing @ forward_axis
        most = max(most, float(np.degrees(np.hypot(lift, reach)).max()))
        held = np.radians(ease(np.degrees(lift), COLLAR['drop'], COLLAR['lift']))[:, None] * lift_axis + np.radians(ease(np.degrees(reach), COLLAR['back'], COLLAR['forward']))[:, None] * forward_axis
        limited = R.from_rotvec(held) * rest
        quat[:, arm] = continuous((limited.inv() * captured * R.from_quat(quat[:, arm])).as_quat())
        quat[:, collar] = continuous(limited.as_quat())
    return most


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# The rest pose of the rig is a T pose facing +z with y up: an elbow folds the forearm forward, a knee the shin back.
# In it, upper bone x lower bone of a slightly bent limb points along these axes (the hinge).
HINGES = [('Arm', 'ForeArm', 'Hand', {'Left': [0, -1.0, 0], 'Right': [0, 1.0, 0]}), ('UpLeg', 'Leg', 'Foot', {'Left': [1.0, 0, 0], 'Right': [1.0, 0, 0]})]


def hinge_limbs(rig, quat):
    """Make elbows and knees hinge. The estimator's body lets them turn freely, and it shares a limb's roll between
    the joints almost at will: an elbow came out bent up to 30 degrees off the upper arm's own hinge. On a character
    that bends the joint sideways through its own anatomy (the point of the elbow off the outside of the bend, a
    twisted pit inside it). Where a limb is bent enough to say which way it bends, its upper bone is turned about
    its own length until its hinge lies across the bend, and the lower bone becomes a pure hinge on it. Every bone
    still points exactly where it was captured, and the hand or foot keeps its captured turn, so what the lower bone
    gave up shows as the turn between forearm and hand, where a forearm really turns. Returns the largest roll moved."""
    frames = len(quat); world, position = rig.forward([R.from_quat(quat[:, i]) for i in range(quat.shape[1])])
    most = 0.0
    for upper, lower, end, hinges in HINGES:
        for side in ('Left', 'Right'):
            u, l, e = (rig.index[side + name] for name in (upper, lower, end))
            along, fold = normalize(position[l] - position[u]), normalize(position[e] - position[l])
            bend = np.arccos(np.clip(np.sum(along * fold, axis=1), -1, 1)); firm = smoothstep((np.degrees(bend) - 10) / 20)
            axis = normalize(np.cross(along, fold))
            # where the upper bone's own hinge points now, and how far about the bone it lies from the bend's axis
            own = (world[u] * rig.world[u].inv()).apply(np.array(hinges[side]))
            turn = np.arctan2(np.sum(np.cross(own, axis) * along, axis=1), np.sum(own * axis, axis=1)) * firm
            most = max(most, float(np.degrees(np.abs(turn)).max()))
            parent = world[rig.parent[u]]
            new_upper = R.from_rotvec(along * turn[:, None]) * world[u]
            hinged = R.from_rotvec(axis * bend[:, None]) * new_upper * rig.world[u].inv() * rig.world[l]
            # blend toward the pure hinge as the bend becomes definite (both rotations point the bone the same way)
            new_lower = world[l] * R.from_rotvec((world[l].inv() * hinged).as_rotvec() * firm[:, None])
            quat[:, u] = continuous((parent.inv() * new_upper).as_quat()); quat[:, l] = continuous((new_upper.inv() * new_lower).as_quat())
            quat[:, e] = continuous((new_lower.inv() * world[e]).as_quat())
    return most


def supinate(rig, quat):
    """Turn each forearm about its own length so the palm faces the way its elbow folds. Where every bone points is
    unchanged; the hand keeps its turn relative to the forearm. Returns each side's mean turn (degrees)."""
    count = quat.shape[1]; world, position = rig.forward([R.from_quat(quat[:, i]) for i in range(count)])
    hinge_of = HINGES[0][3]
    before = []
    for side in ('Left', 'Right'):
        u, f, h = (rig.index[side + name] for name in ('Arm', 'ForeArm', 'Hand'))
        along = normalize(position[h] - position[f])
        hinge = (world[u] * rig.world[u].inv()).apply(np.array(hinge_of[side]))   # the elbow's hinge, in the world
        target = normalize(np.cross(hinge, along))                                # where a forearm folding moves to
        palm = (world[h] * rig.world[h].inv()).apply(np.array([0, -1.0, 0]))      # T pose: palms face down
        palm = normalize(palm - np.sum(palm * along, axis=1, keepdims=True) * along)
        turn = np.arctan2(np.sum(np.cross(palm, target) * along, axis=1), np.sum(palm * target, axis=1))
        before.append(np.degrees(np.abs(turn)).mean())
        new_forearm = R.from_rotvec(along * turn[:, None]) * world[f]
        quat[:, f] = continuous((world[u].inv() * new_forearm).as_quat())
    return [round(float(b), 1) for b in before]


def cutoff_for(name):
    for key, value in CUTOFF.items():
        if name.endswith(key):
            return value
    return DEFAULT_CUTOFF


parser = argparse.ArgumentParser()
parser.add_argument('take'); parser.add_argument('out')
parser.add_argument('--name', default='exercise'); parser.add_argument('--once', action='store_true'); parser.add_argument('--symmetric', action='store_true'); parser.add_argument('--supinate', action='store_true')
args = parser.parse_args()
loop = not args.once

take = np.load(args.take)
if 'joints' not in take:
    raise SystemExit(f'{args.take} has no captured joints: solve it again (solve.py --planted --trunk)')
rig = Rig()
fps = float(take['fps'])
source = np.arange(len(take['quat'])) / fps
times = np.arange(int(np.floor(source[-1] * FPS + 1e-6)) + 1) / FPS
quat, height = resample(take['quat'], take['height'], source, times)
collar_turn = limit_collars(rig, quat)
hinge_roll = hinge_limbs(rig, quat)
uneven = 0.0
if args.symmetric:
    # The take also holds the whole body mirrored left to right: a bone there is the mirror image of its opposite.
    mirrored, _ = resample(take['quat_mirror'], take['height'], source, times)
    limit_collars(rig, mirrored)
    hinge_limbs(rig, mirrored)
    for side in ('Left', 'Right'):
        hand, forearm = rig.index[f'{side}Hand'], rig.index[f'{side}ForeArm']
        own, other = R.from_quat(quat[:, hand]), R.from_quat(mirrored[:, hand])
        uneven = max(uneven, float(np.degrees((own.inv() * other).magnitude()).mean()))
        quat[:, hand] = continuous(halfway(own, other).as_quat())
        # The forearm keeps its direction (its swing) and shares only the turn about its own length.
        axis = normalize(rig.offset[hand])
        own, other = R.from_quat(quat[:, forearm]), R.from_quat(mirrored[:, forearm])
        swing = own * twist_about(own, axis).inv()
        quat[:, forearm] = continuous((swing * halfway(twist_about(own, axis), twist_about(other, axis))).as_quat())
turned = supinate(rig, quat) if args.supinate else None
joints = np.stack([np.interp(times, source, take['joints'][:, j, axis]) for j in range(24) for axis in range(3)], 1).reshape(len(times), 24, 3)

seam_before = float(np.degrees((R.from_quat(quat[0]).inv() * R.from_quat(quat[-1])).magnitude()).max())
removed = np.zeros(quat.shape[1])
for index, name in enumerate(rig.names):
    if np.abs(quat[:, index] - quat[0, index]).max() < 1e-9:
        continue
    # Signs must agree round the whole loop before the components are filtered.
    tiled = continuous(np.concatenate([quat[:, index]] * 2))[:len(quat)]
    smooth = normalize(around(tiled, cutoff_for(name), loop))
    removed[index] = np.degrees((R.from_quat(quat[:, index]).inv() * R.from_quat(smooth)).magnitude()).max()
    quat[:, index] = smooth
height = around(height, DEFAULT_CUTOFF, loop)

# How firmly each foot is planted: 1 while the ball of the foot is within about 4 cm of the floor, 0 once it is 8 cm up.
ball = joints[:, [10, 11], 1]
contacts = np.clip(around(np.clip((.09 - ball) / .04, 0, 1), 2.0, loop), 0, 1)

if loop:
    quat, height, contacts = (np.concatenate([values, values[:1]]) for values in (quat, height, contacts))
clip = clip_json(rig, quat, height, fps=FPS, name=args.name)
clip['contacts'] = np.round(contacts, 3).tolist()
clip['loop'] = loop
write_clip(args.out, clip)
seam = float(np.degrees((R.from_quat(quat[0]).inv() * R.from_quat(quat[-2 if loop else -1])).magnitude()).max())
worst = np.argsort(-removed)[:3]
print(json.dumps({'out': args.out, 'frames': len(times), 'seconds': round(float(clip['duration']), 3), 'loop': loop,
                  'left_planted': round(float(contacts[:, 0].mean()), 2), 'right_planted': round(float(contacts[:, 1].mean()), 2),
                  'largest_joint_gap_at_loop_deg': {'before': round(seam_before, 1), 'after': round(seam, 1)},
                  'most_smoothed_deg': {rig.names[i]: round(float(removed[i]), 1) for i in worst}, 'collar_turn_captured_deg': round(collar_turn, 1), 'roll_moved_onto_hinges_deg': round(hinge_roll, 1),
                  **({'wrists_differed_deg': round(uneven, 1)} if args.symmetric else {}), **({'forearms_turned_deg': turned} if turned else {})}))
