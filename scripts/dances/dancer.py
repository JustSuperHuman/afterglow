"""The dance rig and the keyframing vocabulary every style is written in. Runs inside Blender.

The armature is the studio's canonical dance rig (scripts/mocap/rig.json) with animator controls on
top: reverse-foot controls and pole vectors drive the legs by IK, a balance bone carries the weight
over the feet, and a chest, a rib and a look control drive the spine through constraints. Arms and
fingers are keyed forwards. A move keys the controls on musical counts; Blender's own easing,
constraints and IK do the rest, so any move can be opened and reworked by hand.

Space: X is the dancer's left, Y up, Z the way they face. The armature object stands it up for Blender.
Counts: count 0 is the first beat. 120 BPM, 30 frames a count.
"""
import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

HERE = Path(__file__).resolve().parent
RIG = json.loads((HERE.parent / 'mocap/rig.json').read_text())
FPS, COUNT = 60, 30  # frames a second, frames a count
SIDES = {'L': ('Left', 1), 'R': ('Right', -1)}
THIGH, SHIN = .4308, .4190
FINGERS = ('Thumb', 'Index', 'Middle', 'Ring', 'Pinky')

# (base, middle, tip) curl of each finger in degrees, then its spread away from the middle finger.
HANDS = {
    'flat': dict(Thumb=(4, 4, 4, 0), Index=(0, 2, 2, 0), Middle=(0, 2, 2, 0), Ring=(0, 2, 2, 0), Pinky=(0, 3, 3, 0)),
    'blade': dict(Thumb=(18, 12, 10, -12), Index=(3, 3, 2, -2), Middle=(3, 3, 2, 0), Ring=(3, 3, 2, 2), Pinky=(4, 4, 3, 4)),
    'soft': dict(Thumb=(8, 10, 8, 0), Index=(12, 18, 9, 3), Middle=(18, 22, 11, 0), Ring=(23, 25, 12, -1), Pinky=(26, 26, 13, -3)),
    'fist': dict(Thumb=(34, 34, 42, -10), Index=(78, 92, 58, 0), Middle=(82, 96, 60, 0), Ring=(84, 96, 60, 0), Pinky=(86, 94, 58, 0)),
    'splay': dict(Thumb=(-8, 0, 0, 14), Index=(-6, 4, 3, 13), Middle=(-6, 3, 3, 1), Ring=(-5, 4, 3, -11), Pinky=(-6, 5, 4, -23)),
    'point': dict(Thumb=(30, 30, 30, -8), Index=(0, 3, 2, 0), Middle=(76, 90, 55, 0), Ring=(80, 92, 55, 0), Pinky=(82, 90, 55, 0)),
    'claw': dict(Thumb=(6, 26, 26, 6), Index=(8, 48, 38, 9), Middle=(8, 50, 38, 1), Ring=(8, 48, 38, -8), Pinky=(8, 46, 36, -17)),
    # Vogue: the index leads and the rest fan after it.
    'fan': dict(Thumb=(16, 10, 6, 2), Index=(-10, 4, 2, 7), Middle=(12, 10, 5, 0), Ring=(20, 12, 6, -4), Pinky=(4, 8, 4, -14)),
    'gun': dict(Thumb=(-16, -4, -4, 16), Index=(0, 2, 2, 0), Middle=(4, 6, 4, 0), Ring=(80, 92, 55, 0), Pinky=(82, 90, 55, 0)),
    # Tutting: fingers square to the palm.
    'hook': dict(Thumb=(8, 6, 4, 0), Index=(84, 4, 2, 0), Middle=(84, 4, 2, 0), Ring=(84, 4, 2, 0), Pinky=(84, 4, 2, 0)),
    'cup': dict(Thumb=(14, 14, 10, 4), Index=(30, 26, 14, 1), Middle=(32, 28, 14, 0), Ring=(33, 28, 14, 0), Pinky=(34, 28, 14, -2)),
}

# How a key is reached. (Blender interpolation, easing, default travel time in counts)
EASES = {
    'snap': ('QUAD', 'EASE_IN_OUT', .26), 'hit': ('BACK', 'EASE_OUT', .32), 'whip': ('QUAD', 'EASE_IN_OUT', .5),
    'soft': ('SINE', 'EASE_IN_OUT', .8), 'fall': ('QUAD', 'EASE_IN', .4), 'rise': ('QUAD', 'EASE_OUT', .5),
    'line': ('LINEAR', 'AUTO', .5), 'bang': ('CUBIC', 'EASE_OUT', .28), 'flow': ('BEZIER', 'AUTO', None),
}

# How much faster than its average each easing runs at its quickest.
PEAK = {'snap': 2, 'hit': 3.6, 'whip': 2, 'soft': 1.57, 'fall': 2, 'rise': 2, 'line': 1, 'bang': 3}
FASTEST = 34  # degrees a joint may turn in one sixtieth of a second at 120 BPM
REACH = .2  # metres a hand may cover in the same time: the speed of a quick punch

# Forearm and hand follow the upper arm by this many counts, twice over for the hand.
LAGS = {'soft': .05, 'whip': .05, 'flow': .05, 'rise': .04}


def _matrix(position, quaternion):
    return Matrix.LocRotScale(Vector(position), Quaternion((quaternion[3], *quaternion[:3])), None)


def smooth(x):
    x = min(1., max(0., x))
    return x * x * (3 - 2 * x)


def wide(a, b):
    """Degrees between two rotations, counting the rush a straight blend makes through the middle of a wide one."""
    half = math.acos(min(1, abs(a.dot(b))))
    return 2 * math.degrees(half) * (1 if half < .1 else 2 * math.tan(half / 2) / half)


def humanly(turned, ease, dur, room, sweep=0):
    """Never quicker than a body can be: more time if there is some, a gentler start if there is not.
    `sweep`: how far the hand would travel at the quickest rate of the way, in metres."""
    if ease not in PEAK:
        return ease, dur
    dur = EASES[ease][2] if dur is None else dur
    needed = max(turned / FASTEST, sweep / REACH) / COUNT
    if needed * PEAK[ease] > room and PEAK[ease] > PEAK['soft']:
        ease = 'soft'
    return ease, min(max(dur, needed * PEAK[ease]), max(.05, room))


class Dancer:
    """The armature with its controls, ready to be keyed."""

    def __init__(self):
        self.rest = {}
        for bone in RIG['bones']:
            parent = self.rest.get(bone['parent'])
            here = (parent.translation if parent else Vector()) + _matrix((0, 0, 0), bone['parentWorld']).to_3x3() @ Vector(bone['position'])
            self.rest[bone['name']] = _matrix(here, bone['world'])
        self.parents = {b['name']: b['parent'] for b in RIG['bones']}
        self.deform = [b['name'] for b in RIG['bones']]
        data = bpy.data.armatures.new('Dancer')
        self.object = bpy.data.objects.new('Dancer', data)
        self.object.rotation_euler = (math.pi / 2, 0, 0)
        bpy.context.scene.collection.objects.link(self.object)
        bpy.context.view_layer.objects.active = self.object
        self._build()

    def _build(self):
        rest, data = self.rest, self.object.data
        bpy.ops.object.mode_set(mode='EDIT')
        bones = data.edit_bones

        def add(name, matrix, parent=None, length=.1):
            bone = bones.new(name)
            axes = matrix.to_3x3()
            bone.head = matrix.translation
            bone.tail = matrix.translation + axes.col[1] * length
            bone.align_roll(axes.col[2])
            if parent:
                bone.parent = bones[parent]
            return bone

        at = lambda x, y, z: Matrix.Translation((x, y, z))
        hips = rest['Hips'].translation
        add('turn', at(0, 0, 0), length=.3)
        add('lift', at(0, 0, 0), 'turn', .25)
        add('balance', at(*hips), 'lift', .2)
        add('cog', at(*hips), 'balance', .16)
        add('chest', at(0, 1.2, 0), 'lift', .12)
        add('ribs', at(0, 1.3, 0), 'lift', .1)
        add('beat', at(0, 1.1, 0), 'lift', .08)
        add('look', rest['Head'], 'lift', .2)
        for name in self.deform:
            children = [b for b in self.deform if self.parents[b] == name]
            along = max([(rest[c].translation - rest[name].translation).length for c in children] or [.05])
            add(name, rest[name], self.parents[name] or 'cog', max(.02, along if name != 'Spine2' else .18))
        for s, (side, _) in SIDES.items():
            toe, ankle, hip = rest[f'{side}ToeBase'].translation, rest[f'{side}Foot'].translation, rest[f'{side}UpLeg'].translation
            add(f'foot.{s}', at(toe.x, 0, toe.z), 'lift', .12)
            add(f'dig.{s}', at(ankle.x, 0, ankle.z - .045), f'foot.{s}', .08)
            add(f'heel.{s}', at(toe.x, 0, toe.z), f'dig.{s}', .1)
            add(f'ankle.{s}', rest[f'{side}Foot'], f'heel.{s}', .1)
            add(f'toe.{s}', rest[f'{side}ToeBase'], f'dig.{s}', .07)
            add(f'shrug.{s}', rest[f'{side}Shoulder'], 'lift', .09)
            add(f'aim.{s}', at(ankle.x, .3, .3), 'lift', .08)
            add(f'hipbase.{s}', at(*hip), 'Hips', .06)
            add(f'knee.{s}', at(hip.x, hip.y + .32, hip.z + 1.1), f'hipbase.{s}', .06)
        bpy.ops.object.mode_set(mode='POSE')
        pose = self.object.pose.bones
        for bone in pose:
            bone.rotation_mode = 'QUATERNION' if bone.name in self.rest else 'ZXY'

        def copy(owner, target, influence, space='LOCAL', mix='REPLACE', flip=(False, False, False), axes=(True, True, True)):
            c = pose[owner].constraints.new('COPY_ROTATION')
            c.target, c.subtarget, c.influence, c.owner_space, c.target_space, c.mix_mode = self.object, target, influence, space, space, mix
            c.invert_x, c.invert_y, c.invert_z = flip
            c.use_x, c.use_y, c.use_z = axes
            return c

        # The chest control spreads over three joints; the rib control bends the lower and upper spine
        # against each other, so the ribcage slides while the head and hips stay put.
        for bone, share, rib in (('Spine', .28, .55), ('Spine1', .36, -.62), ('Spine2', .36, -.5)):
            copy(bone, 'chest', share, mix='ADD')
            copy(bone, 'ribs', abs(rib), mix='ADD', flip=(rib < 0,) * 3)
            copy(bone, 'beat', share, mix='ADD')
        copy('Neck', 'look', .45, 'POSE')
        copy('Head', 'look', .92, 'POSE')
        for s, (side, _) in SIDES.items():
            copy(f'hipbase.{s}', f'aim.{s}', 1, 'POSE')
            ik = pose[f'{side}Leg'].constraints.new('IK')
            ik.target, ik.subtarget, ik.pole_target, ik.pole_subtarget = self.object, f'ankle.{s}', self.object, f'knee.{s}'
            ik.chain_count, ik.iterations, ik.pole_angle = 2, 200, math.pi / 2
            copy(f'{side}Foot', f'ankle.{s}', 1, 'POSE')
            # The toes stay flat while the heel peels, and follow the foot in the air.
            copy(f'{side}ToeBase', f'toe.{s}', 1, 'POSE')
            copy(f'{side}Shoulder', f'shrug.{s}', 1, mix='AFTER')
        controls = data.collections.new('Controls')
        body = data.collections.new('Body')
        for bone in data.bones:
            (body if bone.name in self.rest else controls).assign(bone)
            bone.use_deform = bone.name in self.rest
        self._pole_angles()

    def _pole_angles(self):
        """Solve the pole angle that leaves the standing knees pointing forwards."""
        pose = self.object.pose.bones
        for s, (side, _) in SIDES.items():
            ik = next(c for c in pose[f'{side}Leg'].constraints if c.type == 'IK')
            pose['cog'].location = (0, -.15, 0)
            best = None
            for angle in np.arange(-180, 180, 15):
                ik.pole_angle = math.radians(angle)
                bpy.context.view_layer.update()
                knee = self.posed(f'{side}Leg').translation
                hip = self.posed(f'{side}UpLeg').translation
                score = knee.z - 4 * abs(knee.x - hip.x)
                if best is None or score > best[0]:
                    best = (score, angle)
            ik.pole_angle = math.radians(best[1])
            pose['cog'].location = (0, 0, 0)
        bpy.context.view_layer.update()

    def posed(self, name):
        return self.object.evaluated_get(bpy.context.evaluated_depsgraph_get()).pose.bones[name].matrix


def vector(side, v):
    """(out, up, forward) for one arm, in the dancer's space."""
    v = Vector((v[0] * SIDES[side][1], v[1], v[2]))
    return v.normalized()


def frame(a, b):
    """An orthonormal frame with its first axis on `a` and its second as near `b` as it can be."""
    a = a.normalized()
    b = (b - a * a.dot(b)).normalized()
    return Matrix((a, b, a.cross(b))).transposed()


class Move:
    """One move (or a chain of them): sparse keys on musical counts."""

    def __init__(self, dancer, counts, stance=.12, open=12, bend=.05, facing=0):
        self.dancer, self.counts = dancer, counts
        self.scalar, self.arms, self.hands = {}, {'L': [], 'R': []}, {'L': [], 'R': []}
        self.steps = {'L': [], 'R': []}
        self.jumps, self.turns, self.grooves = [], [], []
        self.lateral, self.laterals = .72, None
        self.home = dict(stance=stance, open=open, bend=bend, facing=facing)
        self.facing = facing  # degrees the whole move is turned to the dancer's left
        for s in 'LR':
            k = SIDES[s][1]
            self.steps[s].append(dict(t=0, x=k * stance, y=0, z=.0, yaw=k * open, pitch=0, roll=0, dur=0, lift=0, planted=True, ease='soft', base=True))
        self.key('bend', 0, bend, 'flow')

    # ---- body
    def key(self, channel, t, value, ease='soft', dur=None):
        self.scalar.setdefault(channel, []).append([t, value, ease, dur])
        return self

    def _many(self, prefix, t, values, ease, dur):
        for name, value in values.items():
            self.key(f'{prefix}.{name}', t, value, ease, dur)
        return self

    def bend(self, t, depth, ease='soft', dur=None):
        return self.key('bend', t, depth, ease, dur)

    def hips(self, t, ease='soft', dur=None, **values):
        """x, y, z in metres; pitch (forward), yaw and roll (towards the left) in degrees."""
        return self._many('hips', t, values, ease, dur)

    def chest(self, t, ease='soft', dur=None, **values):
        """pitch, yaw, roll in degrees; pop pushes the ribs forward and side slides them left, about -1 to 1."""
        return self._many('chest', t, values, ease, dur)

    def head(self, t, ease='soft', dur=None, **values):
        return self._many('head', t, values, ease, dur)

    def shrug(self, t, both=None, L=None, R=None, ease='hit', dur=None):
        for s, v in (('L', both if L is None else L), ('R', both if R is None else R)):
            if v is not None:
                self.key(f'shrug.{s}', t, v, ease, dur)
        return self

    def weight(self, t, w, ease='soft', dur=None):
        """1 stands on the left foot, -1 on the right."""
        return self.key('weight', t, w, ease, dur)

    def groove(self, bounce=0, rate=1, phase=0, chest=0, sway=0, twist=0, head=0, start=None, end=None):
        """What rides under the steps: `bounce` metres of knee drop on every count, `chest` degrees of nod with it,
        `sway` and `twist` degrees of hips across two counts."""
        self.grooves.append(dict(bounce=bounce, rate=rate, phase=phase, chest=chest, sway=sway, twist=twist, head=head, start=0 if start is None else start, end=self.counts if end is None else end))
        return self

    # ---- feet
    def _foot(self, side, t):
        held = [s for s in self.steps[side] if s['t'] < t - 1e-6 or s.get('base')]
        return max(held, key=lambda s: s['t'])

    def step(self, side, t, x=None, z=None, yaw=None, lift=.07, dur=.5, w=.55, ease='soft', heel=None, y=0, pitch=0, roll=0, planted=True):
        """The foot leaves at t - dur and lands on t. x is measured outwards from the middle."""
        k, last = SIDES[side][1], self._foot(side, t)
        at = dict(t=t, x=last['x'] if x is None else k * x, y=y, z=last['z'] if z is None else z, yaw=last['yaw'] if yaw is None else k * yaw, pitch=pitch, roll=k * roll, dur=dur, lift=lift, planted=planted, ease=ease)
        self.steps[side].append(at)
        if w is not None:
            self.key('weight', t - dur, -k * .75, 'soft', min(.6, dur + .1))
            self.key('weight', t, k * w if planted else -k * .85, 'soft', dur)
        if heel is not None:
            self.key(f'heel.{side}', t, heel, 'soft', dur)
        return self

    def tap(self, side, t, x=None, z=None, yaw=None, heel=28, **more):
        """A touch on the ball of the foot; the weight stays where it was."""
        return self.step(side, t, x, z, yaw, w=None, heel=heel, **{'dur': .4, 'lift': .05, **more})

    def slide(self, side, t, x=None, z=None, yaw=None, dur=1, w=None, heel=None, ease='soft'):
        """The foot stays on the floor and travels."""
        self.step(side, t, x, z, yaw, lift=0, dur=dur, w=None, ease=ease, heel=heel)
        if w is not None:
            self.key('weight', t, SIDES[side][1] * w, 'soft', dur)
        return self

    def air(self, side, t, x=None, y=.3, z=None, yaw=None, pitch=0, dur=.5, ease='soft', roll=0, w=.85):
        """Hold the foot in the air at t: a kick, a knee lift, a leg extension. pitch > 0 points the toes."""
        k = SIDES[side][1]
        self.step(side, t, x, z, yaw, lift=0, dur=dur, w=None, ease=ease, y=y, pitch=pitch, roll=roll, planted=False)
        self.key(f'heel.{side}', t, 0, 'soft', dur)
        if w is not None:
            self.key('weight', t - dur, -k * .8, 'soft', .5)
            self.key('weight', t, -k * w, 'soft', dur)
        return self

    def heel(self, side, t, degrees, ease='soft', dur=.4):
        for s in ('LR' if side == 'B' else side):
            self.key(f'heel.{s}', t, degrees, ease, dur)
        return self

    def dig(self, side, t, degrees, ease='soft', dur=.4):
        """Toes up, heel down."""
        for s in ('LR' if side == 'B' else side):
            self.key(f'dig.{s}', t, degrees, ease, dur)
        return self

    def swivel(self, side, t, yaw, about='ball', dur=.4, ease='snap'):
        """Turn a standing foot on its ball or its heel."""
        k, last = SIDES[side][1], self._foot(side, t)
        x, z, new = last['x'], last['z'], k * yaw
        if about == 'heel':
            arm = .184
            a, b = math.radians(last['yaw']), math.radians(new)
            x += arm * (math.sin(b) - math.sin(a)); z += arm * (math.cos(b) - math.cos(a))
        self.steps[side].append(dict(t=t, x=x, y=0, z=z, yaw=new, pitch=0, roll=0, dur=dur, lift=0, planted=True, ease=ease, pivot=about == 'ball'))
        return self

    def knee(self, side, t, out, ease='soft', dur=None):
        """Degrees the knee opens past the toes."""
        for s in ('LR' if side == 'B' else side):
            self.key(f'knee.{s}', t, out, ease, dur)
        return self

    def jump(self, start, land, height=.12, dip=.07):
        self.jumps.append((start, land, height))
        self.bend(start - .3, self.home['bend'] + dip, 'soft', .4).bend(start, .012, 'rise', .28)
        self.bend(land, .03, 'soft', .2).bend(land + .25, self.home['bend'] + dip, 'rise', .25).bend(land + .8, self.home['bend'], 'soft', .5)
        for s in 'LR':
            self.heel(s, start, 38, 'soft', .25).heel(s, land, 30, 'soft', .3).heel(s, land + .22, 0, 'soft', .22)
        return self

    def turn(self, start, end, degrees, pivot=None, ease='whip'):
        """Turn the whole dancer about one foot ('L', 'R') or the spot between them. Positive turns to the left."""
        self.turns.append((start, end, degrees, pivot, ease))
        return self

    # ---- arms
    def arm(self, side, t, U, F, P=None, H=None, ease='snap', dur=None, lag=None, chest=False):
        """Upper arm, forearm, palm and hand directions as (out, up, forward)."""
        lag = LAGS.get(ease, 0) if lag is None else lag
        for s in ('LR' if side == 'B' else side):
            self.arms[s].append(dict(t=t, U=U, F=F, P=P, H=H, ease=ease, dur=dur, lag=lag, chest=chest))
        return self

    def ripple(self, side, t, joints, droop=-.05, forward=.1):
        """Shape an arm held out to the side by how high its fingertips, wrist, elbow and shoulder ride."""
        tip, wrist, elbow, shoulder = joints
        aim = lambda a, b, length: (math.sqrt(max(.05, 1 - min(.9, abs((b - a) / length)) ** 2)), (b - a) / length + droop, forward)
        self.arm(side, t, U=aim(shoulder, elbow, .254), F=aim(elbow, wrist, .268), H=aim(wrist, tip, .16), P=(0, -1, .12), ease='flow', lag=0)
        for s in ('LR' if side == 'B' else side):
            self.arms[s][-1]['wave'] = True
        return self

    def reach(self, side, t, at, elbow=(1, -.4, -.3), P=None, H=None, ease='snap', dur=None, lag=None, chest=False):
        """Put the wrist at (out, height, forward) in metres, the elbow towards a direction."""
        lag = LAGS.get(ease, 0) * .5 if lag is None else lag
        for s in ('LR' if side == 'B' else side):
            self.arms[s].append(dict(t=t, at=at, elbow=elbow, P=P, H=H, ease=ease, dur=dur, lag=lag, chest=chest))
        return self

    def hand(self, side, t, shape, ease='soft', dur=.4):
        for s in ('LR' if side == 'B' else side):
            self.hands[s].append((t, shape, ease, dur))
        return self

    # ---- phrase tools
    def mirrored(self, offset=None):
        """Dance everything so far again on the other side, starting at `offset` (default: half way)."""
        offset = self.counts / 2 if offset is None else offset
        swap, odd = {'L': 'R', 'R': 'L'}, {'hips.x', 'hips.yaw', 'hips.roll', 'chest.yaw', 'chest.roll', 'chest.side', 'head.yaw', 'head.roll', 'weight'}
        inside = lambda t: t < offset - 1e-6
        added = {}
        for channel, keys in self.scalar.items():
            name, _, side = channel.partition('.')
            target = f'{name}.{swap[side]}' if side in swap else channel
            sign = -1 if channel in odd else 1
            added[target] = [[t + offset, v * sign, e, d] for t, v, e, d in keys if inside(t)]
        for channel, keys in added.items():
            self.scalar.setdefault(channel, []).extend(keys)
        for pair in (self.arms, self.hands):
            copies = {s: [({**k, 't': k['t'] + offset} if isinstance(k, dict) else (k[0] + offset, *k[1:])) for k in pair[swap[s]] if inside(k['t'] if isinstance(k, dict) else k[0])] for s in 'LR'}
            for s in 'LR':
                pair[s].extend(copies[s])
        copies = {s: [{**k, 't': k['t'] + offset, 'x': -k['x'], 'yaw': -k['yaw'], 'roll': -k['roll'], 'base': False, 'home': bool(k.get('base') or k.get('home'))} for k in self.steps[swap[s]] if inside(k['t'])] for s in 'LR'}
        for s in 'LR':
            self.steps[s].extend(copies[s])
        self.jumps += [(a + offset, b + offset, h) for a, b, h in self.jumps if inside(a)]
        self.turns += [(a + offset, b + offset, -d, swap.get(p, p), e) for a, b, d, p, e in self.turns if inside(a)]
        return self

    @classmethod
    def chain(cls, dancer, parts):
        """Dance several moves in a row. Each one starts from its own first position, reached like any other step."""
        out = cls(dancer, sum(p.counts for p in parts), **parts[0].home)
        out.scalar, out.steps, out.laterals = {}, {'L': [], 'R': []}, []
        channels = {c for p in parts for c in p.scalar}
        at = 0
        for i, part in enumerate(parts):
            n, last = part.counts, i == len(parts) - 1
            out.laterals.append((at, part.lateral))
            for channel in channels:
                keys = sorted(part.scalar.get(channel, []), key=lambda k: k[0])
                inside = [k for k in keys if k[0] < n - 1e-6]
                wrap = [k for k in keys if k[0] >= n - 1e-6]
                first = [k for k in inside if abs(k[0]) < 1e-6]
                if wrap and not first or wrap:
                    start = wrap[-1][1]
                elif first:
                    start = first[-1][1]
                elif inside:
                    a, b = inside[-1], inside[0]  # What the loop would be doing as it comes round.
                    start = a[1] if b[2] != 'flow' else a[1] + (b[1] - a[1]) * (n - a[0]) / max(1e-6, n - a[0] + b[0])
                else:
                    start = 6 if channel.startswith('knee') else out.home['bend'] if channel == 'bend' else 0
                quick = (wrap or first or [[0, 0, 'soft', .5]])[-1]
                out.scalar.setdefault(channel, []).append([at, start, quick[2] if quick[2] != 'flow' or i else 'flow', quick[3]])
                out.scalar[channel] += [[t + at, v, e, d] for t, v, e, d in inside if t > 1e-6]
            for s in 'LR':
                arms = sorted(part.arms[s], key=lambda k: k['t']) or [dict(t=0, U=(.25, -1, .05), F=(.12, -1, .22), P=None, H=None, ease='soft', dur=None, lag=0, chest=False)]
                hands = sorted(part.hands[s], key=lambda k: k[0]) or [(0, 'soft', 'soft', .4)]
                late = [k for k in arms if k['t'] >= n - 1e-6]
                first = late[-1] if late else arms[0] if arms[0]['t'] < 1e-6 else {**arms[-1], 'ease': 'soft', 'dur': .6}
                out.arms[s] += [{**first, 't': at}] + [{**k, 't': k['t'] + at} for k in arms if 1e-6 < k['t'] < n - 1e-6]
                late = [k for k in hands if k[0] >= n - 1e-6]
                first = late[-1] if late else hands[0] if hands[0][0] < 1e-6 else hands[-1]
                out.hands[s] += [(at, *first[1:])] + [(k[0] + at, *k[1:]) for k in hands if 1e-6 < k[0] < n - 1e-6]
                steps = part.steps[s]
                late = [k for k in steps if abs(k['t'] - n) < 1e-6]
                chosen = [k for k in steps if abs(k['t']) < 1e-6 and not k.get('base')]
                first = (late or chosen or [k for k in steps if k.get('base')])[-1]
                out.steps[s] += [{**first, 't': at, 'base': i == 0}] + [{**k, 't': k['t'] + at, 'base': False} for k in steps if 1e-6 < k['t'] < n - 1e-6]
            out.jumps += [(a + at, b + at, h) for a, b, h in part.jumps]
            out.turns += [(a + at, b + at, d, p, e) for a, b, d, p, e in part.turns]
            out.grooves += [{**g, 'start': g['start'] + at, 'end': g['end'] + at, 'phase': g['phase'] + at} for g in part.grooves]
            following = parts[(i + 1) % len(parts)].facing
            if abs(following - part.facing) > 1:
                out.turns.append((at + n - .55, at + n, following - part.facing, None, 'soft'))
            at += n
        out.facing = parts[0].facing
        return out

    def reflect(self):
        out = Move(self.dancer, self.counts, **self.home)
        empty = Move(self.dancer, self.counts, **self.home)
        empty.scalar, empty.steps = {}, {'L': [], 'R': []}
        half = Move.__new__(Move); half.__dict__.update({**empty.__dict__, 'scalar': {k: list(v) for k, v in self.scalar.items()}, 'steps': {s: list(self.steps[s]) for s in 'LR'}, 'arms': {s: list(self.arms[s]) for s in 'LR'}, 'hands': {s: list(self.hands[s]) for s in 'LR'}, 'jumps': list(self.jumps), 'turns': list(self.turns), 'counts': self.counts})
        n = self.counts
        half.mirrored(n)
        late = lambda t: t >= n - 1e-6
        out.scalar = {c: [[t - n, v, e, d] for t, v, e, d in keys if late(t)] for c, keys in half.scalar.items()}
        out.steps = {s: [{**k, 't': k['t'] - n, 'base': abs(k['t'] - n) < 1e-6 and k['dur'] == 0} for k in half.steps[s] if late(k['t'])] for s in 'LR'}
        out.arms = {s: [{**k, 't': k['t'] - n} for k in half.arms[s] if late(k['t'])] for s in 'LR'}
        out.hands = {s: [(k[0] - n, *k[1:]) for k in half.hands[s] if late(k[0])] for s in 'LR'}
        out.jumps = [(a - n, b - n, h) for a, b, h in half.jumps if late(a)]
        out.turns = [(a - n, b - n, d, p, e) for a, b, d, p, e in half.turns if late(a)]
        out.grooves, out.lateral, out.facing = [dict(g) for g in self.grooves], self.lateral, -self.facing
        return out

    def arm_wave(self, start, end, first='L', height=.17, width=.26, droop=-.05, through=True, hand='soft'):
        """A wave from one set of fingertips to the other (or to the chest), solved from the curve it draws."""
        order = 'LR' if first == 'L' else 'RL'
        joints = (0, .16, .428, .682)  # fingertips, wrist, elbow, shoulder
        span = .85
        n = max(4, round((end - start) * 6))
        for i in range(n + 1):
            u = i / n
            crest = -width * 1.3 + u * ((2 if through else 1) * span + width * 2.6)
            for which, s in enumerate(order):
                place = lambda j: joints[j] if which == 0 else 2 * span - joints[j]
                rise = lambda j: height * math.exp(-((place(j) - crest) / width) ** 2)
                tip, wrist, elbow, shoulder = (rise(j) for j in range(4))
                self.ripple(s, start + (end - start) * u, (tip, wrist, elbow, shoulder), droop)
                self.key(f'shrug.{s}', start + (end - start) * u, shoulder * 150, 'flow')
        self.hand('B', start, hand)
        return self

    def body_wave(self, start, end, up=False, size=1):
        """Head, chest, belly, hips, knees, one after the other; `up` sends it the other way."""
        at = lambda u: start + (end - start) * ((1 - u) if up else u)
        points = [
            ('head.pitch', ((0, 0), (.14, -16), (.34, 14), (.6, 0))), ('chest.pop', ((.1, 0), (.34, .95), (.58, -.8), (.82, 0))),
            ('hips.z', ((.3, 0), (.5, -.045), (.74, .065), (1, 0))), ('hips.pitch', ((.3, 0), (.5, 12), (.74, -13), (1, 0))),
            ('bend', ((.4, self.home['bend']), (.72, self.home['bend'] + .1), (1, self.home['bend'])))]
        for channel, keys in points:
            for u, v in keys:
                base = self.home['bend'] if channel == 'bend' else 0
                self.key(channel, at(u), base + (v - base) * size, 'flow')
        return self

    # ------------------------------------------------------------------ into Blender
    def _segments(self, keys, default):
        """Wrap a channel round its loop and turn arrivals into Blender keys: (count, value, interpolation, easing)."""
        n = self.counts
        keys = sorted(([k[0] % n if k[0] > n + 1e-6 and n < 1e5 else k[0], *k[1:]] for k in keys), key=lambda k: k[0])
        merged = []
        for k in keys:
            if merged and abs(merged[-1][0] - k[0]) < 1e-4:
                merged[-1] = k
            else:
                merged.append(k)
        merged = [k for k in merged if -1e-6 <= k[0] or k[0] >= -n]
        wrapped = sorted([[t + shift, v, e, d] for t, v, e, d in merged for shift in (-n, 0, n)], key=lambda k: k[0])
        # A key at the loop's end and one at its start are the same moment: the later one wins.
        clean = []
        for k in wrapped:
            if clean and abs(clean[-1][0] - k[0]) < 1e-3:
                clean[-1] = k
            else:
                clean.append(k)
        out = []
        for i, (t, v, ease, dur) in enumerate(clean):
            kind, easing, usual = EASES[ease]
            if i:
                before = clean[i - 1]
                if ease == 'flow':
                    out[-1][2:4] = ['BEZIER', 'AUTO']
                else:
                    length = usual if dur is None else dur
                    leave = t - length
                    if leave > before[0] + .02:
                        out[-1][2:4] = ['BEZIER', 'AUTO']
                        out.append([leave, before[1], kind, easing])
                    else:
                        out[-1][2:4] = [kind, easing]
            out.append([t, v, 'BEZIER', 'AUTO'])
        return out or [[0, default, 'BEZIER', 'AUTO']]

    def _open(self, keys):
        """Segments of keys that are already laid out over neighbouring loops."""
        held, self.counts = self.counts, 10 ** 6
        try:
            return self._segments(keys, 0)
        finally:
            self.counts = held

    def _action(self, name):
        old = bpy.data.actions.get(name)
        if old:
            bpy.data.actions.remove(old)
        action = bpy.data.actions.new(name)
        action.use_fake_user = True
        slot = action.slots.new(id_type='OBJECT', name='Dancer')
        strip = action.layers.new('Dance').strips.new(type='KEYFRAME')
        self.bag = strip.channelbag(slot, ensure=True)
        ob = self.dancer.object
        ob.animation_data_create()
        ob.animation_data.action, ob.animation_data.action_slot = action, slot
        return action

    def _curve(self, bone, prop, index, keys, scale=1.):
        path = f'pose.bones["{bone}"].{prop}'
        held = self.bag.fcurves.find(path, index=index)
        if held:
            self.bag.fcurves.remove(held)
        curve = self.bag.fcurves.new(path, index=index)
        curve.keyframe_points.add(len(keys))
        for point, (t, v, kind, easing) in zip(curve.keyframe_points, keys):
            point.co = (t * COUNT, v * scale)
            point.interpolation = kind
            point.easing = easing
            point.back = .9
            point.handle_left_type = point.handle_right_type = 'AUTO_CLAMPED'
        curve.update()
        return curve

    def write(self, name):
        """Key the move onto the rig as an action of its own."""
        n, action, rad = self.counts, self._action(name), math.pi / 180
        channel = lambda key, default=0: self._segments(self.scalar.get(key, []), default)
        # Feet first: the balance is worked out from where they stand.
        feet, self.wander, turned = {}, np.zeros(2), max([b for _, b, *_ in self.turns], default=None)
        if self.turns:
            self._turning(n)
        for s in 'LR':
            k = SIDES[s][1]
            rest = self.dancer.rest[f'{SIDES[s][0]}ToeBase'].translation
            unique = {}
            for st in sorted(self.steps[s], key=lambda st: (st['t'], not (st.get('base') or st.get('home')))):
                unique[round(st['t'] % n if abs(st['t'] - n) > 1e-6 else 0, 4)] = {**st, 't': st['t'] if abs(st['t'] - n) > 1e-6 else 0}
            steps = sorted(unique.values(), key=lambda st: st['t'])
            if steps and abs(steps[0]['t']) < 1e-6 and steps[0].get('base') and len(steps) > 1:
                # Arrive home at the loop point the way the next step would.
                last = steps[-1]
                late = turned is None or last['t'] >= turned - 1e-6
                gone = (0, 0) if late else self.wander
                if abs(last['x'] - gone[0] - steps[0]['x'] + 0) + abs(last['z'] - gone[1] - steps[0]['z']) > .02 or not last['planted']:
                    steps[0] = {**steps[0], 'dur': .5, 'lift': .05 if last['planted'] else 0}
                elif abs(last['yaw'] - steps[0]['yaw']) > 2:
                    steps[0] = {**steps[0], 'dur': .4, 'pivot': True}
            for i, st in enumerate(steps):
                if i and not st['dur']:
                    before = steps[i - 1]
                    far = abs(st['x'] - before['x']) + abs(st['z'] - before['z']) > .02 or not before['planted']
                    steps[i] = {**st, 'dur': .45, 'lift': (.045 if before['planted'] else 0) if far else 0, 'pivot': not far, 'ease': 'soft'}
            for prop, comp, field, scale, offset in (('location', 0, 'x', 1, -rest.x), ('location', 2, 'z', 1, 0), ('rotation_euler', 1, 'yaw', rad, 0), ('rotation_euler', 0, 'pitch', rad, 0), ('rotation_euler', 2, 'roll', -rad, 0)):
                drift = {'x': self.wander[0], 'z': self.wander[1]}.get(field, 0)
                # After the last turn the feet land where the floor has got to, and every loop starts from there.
                keys = [[st['t'] + n * turn, st[field] - drift * (turn + (turned is not None and st['t'] >= turned - 1e-6)), st['ease'], st['dur']] for turn in (-1, 0, 1) for st in steps]
                self._curve(f'foot.{s}', prop, comp, [[t, v + offset, i, e] for t, v, i, e in self._open(keys)], scale)
            rise = []
            for i, st in enumerate(steps):
                before = steps[i - 1]
                if st['lift'] and st['dur']:
                    rise.append([st['t'] - st['dur'] * .5, max(st['lift'], (before['y'] + st['y']) / 2 + st['lift'] * .5), 'rise', st['dur'] * .5])
                    rise.append([st['t'], st['y'], 'fall', st['dur'] * .5])
                else:
                    rise.append([st['t'], st['y'], st['ease'], st['dur']])
            self._curve(f'foot.{s}', 'location', 1, self._segments(rise, 0))
            self._curve(f'heel.{s}', 'rotation_euler', 0, channel(f'heel.{s}'), rad)
            self._curve(f'dig.{s}', 'rotation_euler', 0, channel(f'dig.{s}'), -rad)
            yaws = self.bag.fcurves.find(f'pose.bones["foot.{s}"].rotation_euler', index=1)
            out = self._curve(f'aim.{s}', 'rotation_euler', 1, channel(f'knee.{s}', 6), k * rad)
            grid = np.arange(-1, n + 1.001, .125)
            self._curve(f'aim.{s}', 'rotation_euler', 1, [[t, .82 * yaws.evaluate(t * COUNT) + out.evaluate(t * COUNT), 'BEZIER', 'AUTO'] for t in grid])
            feet[s] = steps
        self.feet = feet
        for index, axis in enumerate('xyz'):
            self._curve('cog', 'location', index, channel(f'hips.{axis}'))
        for index, (axis, sign) in enumerate((('pitch', 1), ('yaw', 1), ('roll', -1))):
            self._curve('cog', 'rotation_euler', index, channel(f'hips.{axis}'), sign * rad)
            self._curve('chest', 'rotation_euler', index, channel(f'chest.{axis}'), sign * rad)
            self._curve('look', 'rotation_euler', index, channel(f'head.{axis}'), sign * rad)
        self._curve('ribs', 'rotation_euler', 0, channel('chest.pop'), 24 * rad)
        self._curve('ribs', 'rotation_euler', 2, channel('chest.side'), -22 * rad)
        self._balance(n, feet, channel, rad)
        self._arms(n)
        if not self.turns:
            self._turning(n)
        action.frame_start, action.frame_end, action.use_frame_range, action.use_cyclic = 0, n * COUNT, True, True
        for t in range(int(n) + 1):
            marker = action.pose_markers.new(str(t + 1))
            marker.frame = t * COUNT
        return action

    def aloft(self, t):
        """Height of a jump at count t, and whether the feet have left the floor."""
        n = self.counts
        for a, b, h in self.jumps:
            for shift in (-n, 0, n):
                u = (t - a - shift) / (b - a)
                if 0 < u < 1:
                    return 4 * h * u * (1 - u)
        return 0.

    def planted(self, side, t, sliding=False):
        """How firmly a foot stands still at count t, or with `sliding` how firmly it is on the floor at all."""
        n, steps, value = self.counts, self.feet[side], 1.
        t %= n
        if self.aloft(t) > .004:
            return 0.
        for a, b, _, pivot, _ in self.turns:  # Only the foot being turned on stands still.
            if not sliding and pivot != side and any(a < t + shift < b for shift in (-n, 0, n)):
                return 0.
        for i, st in enumerate(steps):
            following = steps[(i + 1) % len(steps)]
            for shift in (-n, 0, n):
                a, b = st['t'] - st['dur'] + shift, st['t'] + shift
                if st['dur'] and not st.get('pivot') and not (sliding and not st['lift']) and a - .06 < t < b + .06:
                    value = min(value, max(0, (a - t) / .06, (t - b) / .06))
                if not st['planted']:
                    end = following['t'] + (n if following['t'] <= st['t'] else 0) + shift
                    if a <= t <= end:
                        value = 0.
        return float(min(1., value))

    def _balance(self, n, feet, channel, rad):
        """Carry the weight over the feet, no higher than the legs can reach."""
        evaluate = lambda bone, prop, i: self.bag.fcurves.find(f'pose.bones["{bone}"].{prop}', index=i)
        weight = self._curve('beat', 'location', 0, channel('weight'))
        bend = self._curve('beat', 'location', 1, channel('bend', self.home['bend']))
        grid = np.arange(-1.5, n + 1.501, .125)
        track = {s: [evaluate(f'foot.{s}', 'location', i) for i in range(3)] + [evaluate(f'heel.{s}', 'rotation_euler', 0), evaluate(f'foot.{s}', 'rotation_euler', 1)] for s in 'LR'}
        hips = self.dancer.rest['Hips'].translation
        rows, settled = [], max([b for _, b, *_ in self.turns], default=None)
        if settled is not None:
            settled = min(settled, n - 1)
        for t in grid:
            f = t * COUNT
            w = (weight.evaluate(f) + 1) / 2
            place = {}
            for s in 'LR':
                side, k = SIDES[s]
                toe = self.dancer.rest[f'{side}ToeBase'].translation
                x, y, z, heel, yaw = (c.evaluate(f) for c in track[s])
                # The ankle sits behind the ball of the foot and rises as the heel peels.
                back = .139 * math.cos(heel) - .088 * math.sin(heel)
                place[s] = (x + toe.x - back * math.sin(yaw), y + .088 * math.cos(heel) + .139 * math.sin(heel), z + toe.z - back * math.cos(yaw), self.planted(s, t))
            # Turns leave the dancer's own middle a little to one side; the sway is measured from there.
            home = 0 if settled is None else -self.wander[0] * (math.floor(t / n) + smooth((t % n - settled + 1) / 2))
            x = home + (place['L'][0] * w + place['R'][0] * (1 - w) - home) * (self.lateral if not self.laterals else [v for a, v in self.laterals if a <= t % n + 1e-6][-1])
            z = place['L'][2] * w + place['R'][2] * (1 - w) + .012
            rows.append([x, z, w, place, f])
        held = lambda values, i: values[min(len(values) - 1, max(0, i))]
        blur = lambda values, sigma: np.array([sum(held(values, i + j) * math.exp(-.5 * (j / sigma) ** 2) for j in range(-6, 7)) for i in range(len(values))]) / sum(math.exp(-.5 * (j / sigma) ** 2) for j in range(-6, 7))
        x, z = blur([r[0] for r in rows], 1.5), blur([r[1] for r in rows], 1.8)
        reach = (THIGH + SHIN) * .992
        ceiling = []
        shift = {a: evaluate('cog', 'location', i) for i, a in enumerate('xyz')}
        for i, (_, _, w, place, f) in enumerate(rows):
            top = 1.05
            for s in 'LR':
                px, py, pz, firm = place[s]
                k = SIDES[s][1]
                if firm < .35:
                    continue
                side = math.hypot(px - (x[i] + shift['x'].evaluate(f) + k * .095), pz - (z[i] + shift['z'].evaluate(f)))
                top = min(top, py + math.sqrt(max(.04, reach ** 2 - side ** 2)) + .048)
            ceiling.append(top)
        low = [min(held(ceiling, i + j) for j in (-1, 0, 1)) for i in range(len(ceiling))]
        low = blur(low, 1.0)
        pulse, nod, twist, sway, tip = (np.zeros(len(grid)) for _ in range(5))
        for g in self.grooves:
            for i, t in enumerate(grid):
                t %= n
                if not g['start'] <= t < g['end']:
                    continue
                edge = 1. if g['start'] == 0 and g['end'] >= n else smooth(min(t - g['start'] + .5, g['end'] - t + .5))
                down = .5 + .5 * math.cos(2 * math.pi * (t - g['phase']) * g['rate'])
                pulse[i] += edge * g['bounce'] * down
                nod[i] += edge * g['chest'] * math.cos(2 * math.pi * (t - g['phase'] - .06) * g['rate'])
                tip[i] += edge * g['head'] * math.cos(2 * math.pi * (t - g['phase'] - .12) * g['rate'])
                sway[i] += edge * g['sway'] * math.sin(math.pi * (t - g['phase']) * g['rate'])
                twist[i] += edge * g['twist'] * math.cos(math.pi * (t - g['phase']) * g['rate'])
        def dense(bone, prop, index, values):
            keys = [[t, float(v), 'BEZIER', 'AUTO'] for t, v in zip(grid, values)]
            self._curve(bone, prop, index, keys)
        height = [low[i] - bend.evaluate(grid[i] * COUNT) - pulse[i] - hips.y for i in range(len(grid))]
        dense('balance', 'location', 0, x); dense('balance', 'location', 1, height); dense('balance', 'location', 2, z - hips.z)
        dense('balance', 'rotation_euler', 2, -sway * rad); dense('balance', 'rotation_euler', 1, twist * rad)
        dense('beat', 'rotation_euler', 0, nod * rad); dense('beat', 'rotation_euler', 2, sway * 1.1 * rad); dense('beat', 'rotation_euler', 1, -twist * 1.4 * rad)
        if np.abs(tip).max() > 1e-6:
            look = evaluate('look', 'rotation_euler', 0)
            dense('look', 'rotation_euler', 0, [look.evaluate(t * COUNT) + tip[i] * rad for i, t in enumerate(grid)])
        for index in (0, 1):
            held = evaluate('beat', 'location', index)
            self.bag.fcurves.remove(held)
        self._curve('lift', 'location', 1, [[t, self.aloft(t % n), 'BEZIER', 'AUTO'] for t in np.arange(-1, n + 1.001, .0625)] if self.jumps else [[0, 0, 'BEZIER', 'AUTO']])

    def _turning(self, n):
        """Turn about a planted point: the path keeps that point still on the floor."""
        base = math.radians(self.facing)
        if not self.turns:
            for prop, i, v in (('location', 0, 0), ('location', 2, 0), ('rotation_euler', 1, base)):
                self._curve('turn', prop, i, [[0, v, 'BEZIER', 'AUTO']])
            return
        spin = lambda a, v: np.array([math.cos(a) * v[0] + math.sin(a) * v[1], -math.sin(a) * v[0] + math.cos(a) * v[1]])
        shape = {'line': lambda v: v, 'whip': lambda v: 2 * v * v if v < .5 else 1 - 2 * (1 - v) ** 2, 'soft': smooth}
        where = lambda s, t: (lambda st: np.array([st['x'], st['z'] + .129]))(max([k for k in self.steps[s] if k['t'] <= t + .02] or [self.steps[s][0]], key=lambda k: (k['t'], not k.get('base'))))
        yaw, offset, rows = base, np.zeros(2), []
        for i in range(int(n * 32) + 1):
            t = i / 32
            for a, b, degrees, pivot, ease in self.turns:
                if a < t <= b + 1 / 32:
                    u = lambda x: shape[ease](min(1, max(0, (x - a) / (b - a))))
                    p = where(pivot, a) if pivot else (where('L', a) + where('R', a)) / 2
                    world = spin(yaw, p) + offset
                    yaw += math.radians(degrees) * (u(t) - u(t - 1 / 32))
                    offset = world - spin(yaw, p)
            rows.append((t, yaw, *offset))
        around, leap = yaw - base, offset
        self.faced = np.interp(np.arange(int(n * COUNT) + 1) / COUNT, [r[0] for r in rows], [r[1] for r in rows])
        self.wander = spin(-base, offset)  # Back in the dancer's own frame.
        for index, prop, i, wrap in ((1, 'rotation_euler', 1, around), (2, 'location', 0, leap[0]), (3, 'location', 2, leap[1])):
            keys = [[r[0] + n * k, r[index] + wrap * k, 'LINEAR', 'AUTO'] for k in (-1, 0, 1) for r in rows[:-1] if -1.6 <= r[0] + n * k <= n + 1.6]
            self._curve('turn', prop, i, keys)

    def _arms(self, n):
        """Turn directions and reaches into joint rotations against the chest as it is at that moment."""
        scene, dancer, rest = bpy.context.scene, self.dancer, self.dancer.rest
        for s in 'LR':
            side, k = SIDES[s]
            keys = sorted(self.arms[s], key=lambda a: a['t'])
            if not keys:
                keys = [dict(t=0, U=(.25, -1, .05), F=(.12, -1, .22), P=None, H=None, ease='flow', dur=None, lag=0, chest=False)]
            late = [{**k, 't': k['t'] - n} for k in keys if k['t'] >= n - 1e-6]  # The loop's end is its beginning.
            unique = {}
            for a in [k for k in keys if k['t'] < n - 1e-6] + late:
                unique[round(a['t'], 4)] = a
            keys = self._halfway(sorted(unique.values(), key=lambda a: a['t']))
            tracks = {b: [] for b in ('Shoulder', 'Arm', 'ForeArm', 'Hand')}
            shrug = self._curve(f'shrug.{s}', 'rotation_euler', 0, self._segments(self.scalar.get(f'shrug.{s}', []), 0), -math.pi / 180)
            for a in keys:
                scene.frame_set(int(math.floor(a['t'] * COUNT)), subframe=(a['t'] * COUNT) % 1)
                chest = dancer.posed('Spine2').copy()
                turned = dancer.posed('lift').to_3x3()
                front = turned.inverted() @ chest.to_3x3() @ rest['Spine2'].to_3x3().inverted() @ Vector((0, 0, 1))
                yaw = Matrix.Rotation(math.atan2(front.x, front.z), 3, 'Y')
                space = chest.to_3x3() @ rest['Spine2'].to_3x3().inverted() if a['chest'] else turned @ yaw
                solved = self._limb(s, a, chest, space, shrug.evaluate(a['t'] * COUNT))
                for bone, q in solved.items():
                    tracks[bone].append([a, q])
            sweeps = [self._sweep(side, tracks, i) for i in range(len(keys))]
            for order, bone in enumerate(('Shoulder', 'Arm', 'ForeArm', 'Hand')):
                last, values = None, []
                for (a, q), sweep in zip(tracks[bone], sweeps):
                    if last is not None and last.dot(q) < 0:
                        q = -q
                    last = q
                    late = a['lag'] * max(0, order - 1)
                    dur = EASES[a['ease']][2] if a['dur'] is None else a['dur']
                    ease = a['ease']
                    if values:
                        ease, dur = humanly(wide(values[-1][1], q), ease, dur, a['t'] + late - values[-1][0], sweep)
                    values.append((a['t'] + late, q, ease, dur))
                if len(values) > 1:  # The first key is reached from the last one.
                    t, q, ease, dur = values[0]
                    values[0] = (t, q, *humanly(wide(values[-1][1], q), ease, dur, t + n - values[-1][0], sweeps[0]))
                # Meet the loop's start on the same side of the sphere.
                flip = -1 if values[-1][1].dot(values[0][1]) < 0 else 1
                for c in range(4):
                    keys_c = [[t, q[c], e, d] for t, q, e, d in values]
                    segments = self._quaternion_loop(keys_c, flip)
                    self._curve(f'{side}{bone}', 'rotation_quaternion', c, segments)
            self._fingers(s, n)

    def _sweep(self, side, tracks, i, parts=10):
        """How far the hand would go from the key before to key i if it kept up its quickest stretch, against the chest."""
        rest, chain, path = self.dancer.rest, ('Shoulder', 'Arm', 'ForeArm'), []
        pairs = [(tracks[b][i - 1][1], tracks[b][i][1]) for b in chain]
        for step in range(parts + 1):
            u, at, above = step / parts, Matrix(), 'Spine2'
            for bone, (a, b) in zip(chain, pairs):
                b = -b if a.dot(b) < 0 else b
                q = Quaternion([x + (y - x) * u for x, y in zip(a, b)]).normalized()
                at = at @ rest[above].inverted() @ rest[side + bone] @ q.to_matrix().to_4x4()
                above = side + bone
            path.append((at @ rest[above].inverted() @ rest[side + 'Hand']).translation)
        return max((q - p).length for p, q in zip(path, path[1:])) * parts

    def _halfway(self, keys):
        """A half turn of the upper arm has no shortest way round. Send it through the front of the body,
        and give a quick one no less time than a shoulder needs."""
        n, out = self.counts, []
        for i, key in enumerate(keys):
            before = keys[i - 1]
            if len(keys) < 2 or 'at' in key or 'at' in before or key['ease'] == 'flow':
                out.append(key)
                continue
            gap = (key['t'] - before['t']) % n or n
            folds = [Vector(k['U']).normalized().cross(Vector(k['F']).normalized()) for k in (before, key)]
            bent = min(f.length for f in folds) > .3
            twist = math.degrees(folds[0].angle(folds[1])) if bent else 0
            swing = math.degrees(Vector(before['U']).angle(Vector(key['U'])))
            length = min(gap, max(EASES[key['ease']][2] if key['dur'] is None else key['dur'], max(twist, swing) / 510))
            key = {**key, 'dur': length}
            if twist > 100:
                u = (Vector(before['U']).normalized() + Vector(key['U']).normalized()) + Vector((.15, 0, .25))
                f = (Vector(before['F']).normalized() + Vector(key['F']).normalized()) + Vector((0, 0, 1.1))
                p = None
                if before['P'] and key['P']:
                    p = tuple(Vector(before['P']).normalized() + Vector(key['P']).normalized() + Vector((-.2, 0, 0)))
                out.append(dict(t=key['t'] - length / 2, U=tuple(u), F=tuple(f), P=p, H=None, ease='fall', dur=length / 2, lag=0, chest=key['chest']))
                key.update(ease='rise', dur=length / 2, lag=0)
            out.append(key)
        return sorted(({**k, 't': k['t'] % n if k['t'] < 0 else k['t']} for k in out), key=lambda k: k['t'])

    def _quaternion_loop(self, keys, flip):
        n = self.counts
        return self._open([[t - n, v * flip, e, d] for t, v, e, d in keys] + keys + [[t + n, v * flip, e, d] for t, v, e, d in keys])

    def _limb(self, s, a, chest, space, lifted):
        side, k = SIDES[s]
        rest = self.dancer.rest
        shoulder, arm, fore, hand = (rest[f'{side}{b}'] for b in ('Shoulder', 'Arm', 'ForeArm', 'Hand'))
        world = lambda v: (space @ vector(s, v)).normalized()
        base = chest @ rest['Spine2'].inverted() @ shoulder
        def clavicle(U):
            local = space.inverted() @ U
            # Past shoulder height the collarbone climbs, and it follows a reach forwards.
            up = 24 * smooth((local.y + .1) / 1.0)
            forward = 10 * local.z
            turn = Matrix.Rotation(math.radians(up) * k, 3, 'Z') @ Matrix.Rotation(-math.radians(forward) * k, 3, 'Y')
            return (space @ turn @ space.inverted()) @ base.to_3x3()
        shrugged = Matrix.Rotation(lifted, 3, 'X')
        def joint(C):
            return base.translation + C @ shrugged @ (shoulder.to_3x3().inverted() @ (arm.translation - shoulder.translation))
        if 'at' in a:
            guess = Vector((k, 0, 0))
            for _ in range(4):
                C = clavicle(guess)
                origin = joint(C)
                floor = self.dancer.posed('lift')
                hips = self.dancer.posed('Spine2').translation
                goal = Vector((hips.x, floor.translation.y, hips.z)) + space @ Vector((a['at'][0] * k, a['at'][1], a['at'][2]))
                line = goal - origin
                l1, l2 = .2542, .2682
                d = min(line.length, (l1 + l2) * .995)
                along = line.normalized()
                pole = world(a['elbow'])
                pole = (pole - along * pole.dot(along)).normalized()
                x = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
                elbow = origin + along * x + pole * math.sqrt(max(0, l1 * l1 - x * x))
                guess = (elbow - origin).normalized()
                F = (origin + along * d - elbow).normalized()
            U = guess
        else:
            U, F = world(a['U']), world(a['F'])
        C = clavicle(U)
        # Which way the elbow folds: from the forearm when it is bent, by anatomy when it is straight.
        local = space.inverted() @ U
        free = space @ Vector((-.35 * k, .4, 1.0))
        free = (free - U * free.dot(U)).normalized()
        fold = F - U * F.dot(U)
        # A wave runs through the elbow without rolling the shoulder over at every crest.
        bent = 0 if a.get('wave') else smooth((fold.length - .09) / .35)
        d = ((fold.normalized() * bent if fold.length > 1e-5 else Vector()) + free * (1 - bent)).normalized()
        hinge = U.cross(d).normalized()
        rest_u = Vector((k, 0, 0)); rest_h = rest_u.cross(Vector((0, 0, 1)))
        upper = frame(U, hinge) @ frame(rest_u, rest_h).inverted() @ arm.to_3x3()
        hinge_f = hinge
        neutral = frame(F, hinge_f) @ frame(rest_u, rest_h).inverted()
        H = world(a['H']) if a['H'] else F
        n0 = neutral @ Vector((0, -1, 0))
        P = world(a['P']) if a['P'] else n0
        flat = P - F * P.dot(F)
        if flat.length < .25:  # The palm faces along the forearm: read the twist from the hand instead.
            flat = n0
        flat.normalize()
        twist = math.atan2(F.dot(n0.cross(flat)), n0.dot(flat))
        share = max(-1.6, min(1.6, twist)) * .6
        lower = Matrix.Rotation(share, 3, F) @ neutral @ fore.to_3x3()
        palm = P - H * P.dot(H)
        if palm.length < .15:
            palm = n0 - H * n0.dot(H)
        wrist = frame(H, palm.normalized()) @ frame(rest_u, Vector((0, -1, 0))).inverted() @ hand.to_3x3()
        local = lambda parent, child, rp, rc: ((rp.to_3x3().inverted() @ rc.to_3x3()).inverted() @ (parent.inverted() @ child)).to_quaternion()
        return {
            'Shoulder': local(chest.to_3x3(), C, rest['Spine2'], shoulder), 'Arm': local(C @ shrugged, upper, shoulder, arm),
            'ForeArm': local(upper, lower, arm, fore), 'Hand': local(lower, wrist, fore, hand),
        }

    def _fingers(self, s, n):
        side, k = SIDES[s]
        keys = sorted(self.hands[s], key=lambda h: h[0]) or [(0, 'soft', 'soft', .4)]
        for finger in FINGERS:
            for joint in range(3):
                bone = f'{side}Hand{finger}{joint + 1}'
                values, last = [], None
                for t, shape, ease, dur in keys:
                    curl = HANDS[shape][finger]
                    q = Euler((math.radians(curl[joint]), 0, 0)).to_quaternion()
                    if joint == 0:
                        q = Quaternion((0, 0, 1), math.radians(curl[3]) * -k * (-1)) @ q
                    if last is not None and last.dot(q) < 0:
                        q = -q
                    last = q
                    values.append((t, q, ease, dur))
                for c in range(4):
                    self._curve(bone, 'rotation_quaternion', c, self._segments([[t, q[c], e, d] for t, q, e, d in values], 0))
