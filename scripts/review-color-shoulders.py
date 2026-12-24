"""Clay review of a rebuilt Color dancer through the runtime's own maths: bind + arms-down corrective + skin.

    python scripts/review-color-shoulders.py --character mr-color [--poses a,b] [--views a,b] [--close] [--label x]
        [--mark] [--cell 420] [--work artifacts/color-shoulders]

Writes <work>/<character>/review/<label>/<pose>-<view>.png and <label>.jpg (contact sheet). Poses name where the
upper arm points; `e<deg>` is a plain sideways elevation. --mark tints the rebuilt skin.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import color_skin as cskin

ROOT = Path(__file__).resolve().parents[1]
BLENDER = os.environ.get('BLENDER_PATH') or str(ROOT / '.cache/blender/blender-5.2.3-windows-x64/blender.exe')
FULL = {'front': dict(az=0, el=3, dist=2.7, target=[0, 0, 1.30]), 'back': dict(az=180, el=3, dist=2.7, target=[0, 0, 1.30]),
        'oblique': dict(az=40, el=8, dist=2.7, target=[0, 0, 1.30]), 'side': dict(az=90, el=3, dist=2.7, target=[0, 0, 1.30]),
        'low': dict(az=25, el=-35, dist=2.6, target=[0, 0, 1.35])}
CLOSE = {'Lfront': dict(az=15, el=3, dist=1.0, target=[.19, 0, -.07]), 'Lback': dict(az=165, el=3, dist=1.0, target=[.19, 0, -.07]),
         'Llow': dict(az=30, el=-45, dist=1.0, target=[.21, 0, -.09]), 'Rfront': dict(az=-15, el=3, dist=1.0, target=[-.19, 0, -.07]),
         'Rback': dict(az=195, el=3, dist=1.0, target=[-.19, 0, -.07]), 'Rlow': dict(az=-30, el=-45, dist=1.0, target=[-.21, 0, -.09])}


def elevation(deg, clav=None):
    t = np.radians(deg); d = dict(dir=(np.cos(t), 0, np.sin(t)))
    if clav: d['clav'] = clav
    return {'both': d}


POSES = dict(cskin.POSES)
POSES.update({f'e{e}': elevation(e) for e in (-72, -60, -50, -40, -20)})
POSES.update({'e20': elevation(20, (5, 0)), 'e60': elevation(60, (18, 0)), 'fwd45': {'both': dict(dir=(.7, -.7, 0), clav=(0, 8))},
              'pump': {'both': dict(dir=(.35, -.5, .8), elbow=70, elbow_to=(0, 0, 1), clav=(16, 4))},
              'reach': {'L': dict(dir=(.3, -.2, .93), clav=(26, 0)), 'R': dict(dir=(.55, -.1, -.82))},
              # collarbone travel as the dances use it (up to about 24 degrees from the chest)
              'retract': {'both': dict(dir=(.95, .2, .2), clav=(-6, -19))}, 'shrug': {'both': dict(dir=(.45, 0, -.9), clav=(22, 0))},
              'protract': {'both': dict(dir=(.6, -.8, -.1), clav=(4, 22))}, 'drop': {'both': dict(dir=(.3, 0, -.95), clav=(-12, 6))}})
DEFAULT = ['down', 'e-50', 'apose', 'tpose', 'up45', 'overhead', 'forward', 'cross', 'back', 'flex', 'hips']


class Model:
    """The rebuilt body as the runtime deforms it."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=True); self.z = z
        self.skel = cskin.Skeleton(z); self.bind = z['bind']; self.idx = z['idx']; self.w = z['w']; self.F = z['tris']
        self.dq = z['dq']; self.down = z['down']; self.side = z['side']; self.keys = {c: float(z['elev_' + c]) for c in 'LR'}
        self.raised = [(float(e), z['raised'][i].astype(float)) for i, e in enumerate(z['raised_elev'])] if 'raised' in getattr(z, 'files', z) else []
        self.reach = [((float(az), float(z['reach_elevation'][i])), z['reach'][i].astype(float)) for i, az in enumerate(z['reach_azimuth'])] if 'reach' in getattr(z, 'files', z) else []
        up = self.skel.h('CC_Base_NeckTwist01') - self.skel.h('CC_Base_Spine01'); self.up = up / np.linalg.norm(up)
        out = np.array([1.0, 0, 0]); out -= self.up * (out @ self.up); self.out = out / np.linalg.norm(out); self.forward = np.cross(self.out, self.up)

    def shape(self, spec):
        G = self.skel.pose(self.skel.arm_local(spec)); P = self.bind.copy()
        for c, sign in (('L', 1), ('R', -1)):
            ia, ie = self.skel.idx[f'CC_Base_{c}_Upperarm'], self.skel.idx[f'CC_Base_{c}_Forearm']
            pa = G[ia][:3, :3] @ self.skel.head[ia] + G[ia][:3, 3]; pe = G[ie][:3, :3] @ self.skel.head[ie] + G[ie][:3, 3]
            d = (pe - pa) / np.linalg.norm(pe - pa)
            e = np.degrees(np.arcsin(np.clip(d @ self.up, -1, 1)) - np.arcsin(np.clip(self.skel.arm_dir(c) @ self.up, -1, 1)))
            shapes = [(self.keys[c], self.down)] + self.raised              # the runtime's keys: arms down below the bind, raised arms above it
            for weight, (_, delta) in zip(cskin.key_weights([k for k, _ in shapes], e), shapes):
                if weight: P += weight * delta * (self.side * sign > 0)[:, None]
            if self.reach and not getattr(self, 'no_reach', False):      # forward reach: by azimuth in the chest's frame
                for weight, (_, delta) in zip(cskin.reach_weights([k for k, _ in self.reach], d, self.up, sign * self.out, self.forward), self.reach):
                    if weight: P += weight * delta * (self.side * sign > 0)[:, None]
        return cskin.skin(P, self.idx, self.w, G, self.dq)


def sheet(label, out_dir, poses, views, cell):
    try: font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 16)
    except Exception: font = ImageFont.load_default()
    im = Image.new('RGB', (cell * len(poses), (cell + 22) * len(views)), (18, 20, 24)); d = ImageDraw.Draw(im)
    for r, v in enumerate(views):
        for c, p in enumerate(poses):
            f = out_dir / f'{p}-{v}.png'
            if not f.exists(): continue
            im.paste(Image.open(f).convert('RGB').resize((cell, cell), Image.LANCZOS), (c * cell, r * (cell + 22) + 22))
            d.text((c * cell + 6, r * (cell + 22) + 2), f'{label}  {p}  {v}', fill=(230, 230, 230), font=font)
    path = out_dir.parent / f'{label}.jpg'; im.save(path, quality=90); return path


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--character', required=True); ap.add_argument('--work', type=Path, default=ROOT / 'artifacts/color-shoulders')
    ap.add_argument('--poses'); ap.add_argument('--views'); ap.add_argument('--close', action='store_true'); ap.add_argument('--label')
    ap.add_argument('--twist', help='override the upper-arm twist shares, e.g. 0,0.5'); ap.add_argument('--mark', action='store_true'); ap.add_argument('--no-reach', action='store_true', help='leave out the forward-reach correctives'); ap.add_argument('--cell', type=int, default=420); ap.add_argument('--res', type=int, default=800)
    a = ap.parse_args()
    m = Model(a.work / a.character / 'rebuild.npz')
    m.no_reach = a.no_reach
    if a.twist: m.skel.upperarm_twist = tuple(float(v) for v in a.twist.split(','))
    poses = a.poses.split(',') if a.poses else DEFAULT
    shoulder = float(m.skel.h('CC_Base_L_Upperarm')[2])
    vs = {k: dict(v, target=[v['target'][0], v['target'][1], v['target'][2] + shoulder]) for k, v in CLOSE.items()} if a.close else FULL
    views = a.views.split(',') if a.views else (['Lfront', 'Lback', 'Llow'] if a.close else ['front', 'back', 'oblique'])
    label = a.label or ('close' if a.close else 'full')
    out_dir = a.work / a.character / 'review' / label; out_dir.mkdir(parents=True, exist_ok=True)
    data = {'f': m.F}; items = []
    if a.mark:
        col = np.zeros((len(m.bind), 3), np.float32) + [.62, .55, .5]; col[m.z['domain']] = [.62, .6, .4]; col[m.z['fill']] = [.85, .45, .35]; data['c'] = col
    for p in poses:
        data['v_' + p] = m.shape(POSES[p])
        items.append(dict(npz=str(out_dir / 'meshes.npz'), v='v_' + p, f='f', color='c' if a.mark else None, out=str(out_dir / p), views=[dict(name=v, lens=70, **vs[v]) for v in views]))
    np.savez(out_dir / 'meshes.npz', **data)
    (out_dir / 'job.json').write_text(json.dumps(dict(res=[a.res, a.res], items=items)))
    r = subprocess.run([BLENDER, '-b', '--factory-startup', '--python-exit-code', '1', '--python', str(ROOT / 'scripts/render-color-clay.py'), '--', str(out_dir / 'job.json')], capture_output=True, text=True)
    os.remove(out_dir / 'meshes.npz')
    if 'RENDER DONE' not in r.stdout: print(r.stdout[-3000:], r.stderr[-3000:]); sys.exit(1)
    print('SHEET', sheet(label, out_dir, poses, views, a.cell))


if __name__ == '__main__':
    main()
