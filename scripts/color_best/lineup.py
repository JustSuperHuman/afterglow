"""Every saved version of a Color dancer in the same poses, light and camera, each driven by its own correctives.

    .cache/mocap/venv/Scripts/python.exe scripts/color_best/lineup.py prepare <who> [tag ...]
    blender -b --factory-startup --python scripts/color_best/lineup.py -- render <who> <tag> [shot,shot] [px] [clay]
    .cache/mocap/venv/Scripts/python.exe scripts/color_best/lineup.py sheet <who> <out.jpg> <shot,shot> <tag ...>

Joint matrices come from one capture (perform/stage120). The twist and share helper joints are solved again under each
version's own rule, and its pose keys from its own extras, as its runtime does it.
"""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
W = ROOT / 'artifacts/color-refine'
B = ROOT / 'artifacts/color-best'
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts/color_studio')]
SOURCES = {
    'v3': 'artifacts/color-shoulders/pre-install', 'v4': 'artifacts/color-shoulders/pre-designer',
    'designer': 'artifacts/color-polish/original', 'nov21': 'artifacts/color-finish/before',
    'installed': 'artifacts/color-refine/baseline', 'exhibit': 'artifacts/color-refine/exhibit',
    'check203': 'artifacts/color-refine/check203'}
CAPTURE = 'stage120'
CLIPS = ['curl', 'squat', 'press', 'row', 'lunge', 'wide', 'arnold', 'deadlift', 'twist']
# name: (clip or bind, frame, centre joint or point, offset, yaw, elevation, span)
SHOTS = {
    'front': ('curl', 0, (0, -.05, .93), (0, 0, 0), 0, 3, 2.15), 'back': ('curl', 0, (0, -.05, .93), (0, 0, 0), 180, 3, 2.15),
    'side': ('curl', 0, (0, -.05, .93), (0, 0, 0), 90, 3, 2.15),
    'torso': ('curl', 0, 'Spine2', (0, 0, -.06), 0, 2, .86), 'torsoback': ('curl', 0, 'Spine2', (0, 0, -.06), 180, 2, .86),
    'face': ('curl', 0, 'Head', (0, -.04, .06), 22, 0, .40), 'neck': ('curl', 0, 'Neck', (0, 0, .0), 30, 3, .42),
    'curl': ('curl', 60, 'LeftForeArm', (0, -.03, .1), 62, 4, .56), 'curlfront': ('curl', 60, 'Spine2', (0, 0, -.05), 0, 3, .95),
    'press': ('press', 60, 'Spine2', (0, 0, .16), 0, 3, 1.05), 'pressback': ('press', 60, 'Spine2', (0, 0, .16), 180, 3, 1.05),
    'squat': ('squat', 60, 'LeftLeg', (0, .12, -.03), 88, 4, .74), 'squatfull': ('squat', 60, (0, -.08, .72), (0, 0, 0), 38, 6, 1.8),
    'row': ('row', 60, (0, -.1, .85), (0, 0, 0), 62, 8, 1.35), 'lunge': ('lunge', 60, (0, -.05, .75), (0, 0, 0), 60, 5, 1.75),
    'wide': ('wide', 60, 'Spine2', (0, 0, -.03), -25, 3, 1.05), 'hand': ('curl', 60, 'LeftHandMiddle1', (0, 0, 0), 20, 10, .26),
    'feet': ('curl', 0, 'LeftFoot', (0, -.06, -.04), 40, 18, .36), 'legs': ('curl', 0, 'LeftLeg', (-.09, 0, 0), 15, 3, 1.05),
    'elbow': ('curl', 0, 'LeftForeArm', (0, 0, 0), 150, 3, .42), 'knee': ('squat', 60, 'LeftLeg', (0, .03, 0), 60, 8, .42), 'hip': ('wide', 60, 'Hips', (0, 0, -.04), -40, 3, .6),
    'brow': ('curl', 0, 'Head', (0, -.05, .075), 5, 0, .2), 'topside': ('press', 60, 'Spine2', (0, 0, .0), 80, 3, .6),
    'strap': ('curl', 0, 'LeftShoulder', (.06, -.05, .02), 22, 8, .26), 'hairline': ('curl', 0, 'Head', (.03, -.02, .12), 40, 6, .2), 'hands': ('press', 0, 'LeftHand', (0, 0, .03), 20, 5, .3),
    'upfront': ('press', 60, 'Spine2', (0, 0, .22), 0, 0, .95), 'upback': ('press', 60, 'Spine2', (0, 0, .22), 180, 0, .95), 'upside': ('press', 60, 'Spine2', (0, 0, .2), 90, 0, .95),
    'upq': ('press', 60, 'Spine2', (0, 0, .2), 45, 0, .95), 'upqback': ('press', 60, 'Spine2', (0, 0, .2), 135, 0, .95), 'uppit': ('press', 60, 'LeftArm', (.03, 0, -.03), 20, -12, .5),
    'mid35': ('press', 20, 'Spine2', (0, 0, .15), 0, 0, 1.1), 'mid35back': ('press', 20, 'Spine2', (0, 0, .15), 180, 0, 1.1),
    'legsback': ('curl', 0, 'LeftLeg', (-.09, 0, 0), 180, 3, 1.05), 'arm': ('curl', 0, 'LeftForeArm', (0, 0, 0), 40, 3, .72)}


def link(who, tag):
    d = B / 'versions' / tag; d.mkdir(parents=True, exist_ok=True)
    f = d / f'{who}.glb'
    if not f.exists(): os.link(ROOT / SOURCES[tag] / f'{who}.glb', f)
    return f


def prepare(who, tags):
    import numpy as np, studio, color_finish, motion
    from color_glb import Glb
    studio.W = B / 'versions'
    # Models older than the reach and bend correctives: read as having none.
    real = Glb.__init__
    def patched(self, *a, **k):
        real(self, *a, **k)
        for n in self.gltf['nodes']:
            if n.get('name') == 'Body':
                e = n.setdefault('extras', {})
                e.setdefault('afterglow_arm_correctives', '{"left":[],"right":[]}')
                e.setdefault('afterglow_reach_correctives', '{"left":[],"right":[]}'); e.setdefault('afterglow_bend_correctives', '[]')
    Glb.__init__ = patched
    kw, rw = color_finish.skin.key_weights, color_finish.skin.reach_weights
    color_finish.skin.key_weights = lambda rows, a: kw(rows, a) if len(rows) else []
    color_finish.skin.reach_weights = lambda rows, *a: rw(rows, *a) if len(rows) else []
    for tag in tags:
        if tag in SOURCES: link(who, tag)
        a = studio.Model(who, tag, weld=False)
        prof = a.profile
        if prof is None:
            up = a.settings.get('afterglow_upperarm_twist', [0, .5])
            prof = dict(motion.original); prof['Upperarm'] = (up, [0., 0.])
        prof = {k: v for k, v in prof.items() if k != 'Thumb'}        # the captured poses already carry the grip
        out = B / 'perform' / tag / who; out.mkdir(parents=True, exist_ok=True)
        for clip in CLIPS:
            src = dict(np.load(W / 'perform' / CAPTURE / who / f'{clip}.npz'))
            names = src['names'].tolist(); order = [names.index(j) for j in a.joints]
            m = src['mat'][:, order].astype(float)
            m = motion.helper_rotations(a, m, prof)
            if 'bendPlane' not in prof:
                for s in ('Left', 'Right'):
                    for h, p, c in (('Elbow', 'Arm', 'ForeArm'), ('Knee', 'UpLeg', 'Leg')):
                        i, j, k = a.idx[s + p], a.idx[s + c], a.idx[f'CC_Base_{s[0]}_{h}ShareBone']
                        q = studio.quat(studio.relative(m, j, i)); half = studio.norm(q + np.array([1, 0, 0, 0]))
                        r = m[:, i, :3, :3] @ studio.skin.quat_mat(half)
                        m[:, k, :3, :3] = r; m[:, k, :3, 3] = studio.position(m[:, j], a.jp[k]) - r @ a.jp[k]
            w = np.stack([a.weights(x) for x in m])
            np.savez(out / f'{clip}.npz', mat=m.astype('f'), names=np.array(a.joints), gear=src['gear'][:, :0], kit=np.array([], dtype='U1'), shapes=np.array(a.names), w=w.astype('f'))
        print(who, tag, len(a.names), 'keys', flush=True)


def render(who, tag, shots, px=640, clay=False):
    import bpy, stage
    stage.W = B / 'versions'
    # Import through the studio stage, then point it at this version's own clips.
    s = stage.Stage(who, tag, 'none', px, 32, 1., True, join_seams=True)
    s.folder = B / 'perform' / tag / who
    if clay:
        m = bpy.data.materials.new('Clay'); m.use_nodes = True
        b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (.42, .40, .38, 1); b.inputs['Roughness'].default_value = .55
        for o in bpy.context.scene.objects:
            if o.type == 'MESH' and not o.get('cyclorama') and o.name.startswith(('Body', 'Head')):
                for sl in o.material_slots: sl.material = m
    out = B / 'look' / who / (tag + ('-clay' if clay else '') + os.environ.get('LABEL', ''))
    off_keys = [v for v in os.environ.get('ZERO', '').split(',') if v]               # ZERO=ResponseLeftHip,... mutes keys, to find what a fault comes from
    for name in shots:
        clip, i, c, off, yaw, el, span = SHOTS[name]
        s.pose(clip, i); s.expression()
        for k in s.keys:
            if any(v in k.name for v in off_keys): k.value = 0
        if off_keys: bpy.context.view_layer.update()
        if isinstance(c, str): c = tuple(s.point(c) + off)
        s.take(out / f'{name}.png', (c, yaw, el, span))


def sheet(who, out, shots, tags):
    import cv2, numpy as np
    rows = []
    for name in shots:
        row = []
        for t in tags:
            im = cv2.imread(str(B / 'look' / who / t / f'{name}.png'))
            if im is None: im = np.zeros((640, 640, 3), 'u1')
            cv2.putText(im, f'{t} {name}', (10, 26), 0, .75, (255, 255, 255), 2, cv2.LINE_AA); row.append(im)
        rows.append(np.hstack(row))
    cv2.imwrite(out, np.vstack(rows), [1, 88]); print(out, rows[0].shape)


if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    if a[0] == 'prepare': prepare(a[1], a[2:] or list(SOURCES))
    elif a[0] == 'render': render(a[1], a[2], a[3].split(',') if len(a) > 3 and a[3] != 'all' else list(SHOTS), int(a[4]) if len(a) > 4 else 640, 'clay' in a)
    else: sheet(a[1], a[2], a[3].split(','), a[4:])
