"""Audit a Color dancer's skin in real poses: creases, stretched and squeezed skin, by body region.

    python scripts/audit-color-poses.py --character mr-color [--clips slug,slug] [--frames 10] [--glb path] [--sheet out.jpg]

Every exercise clip under assets/reference/motions/exercises/clips is posed in the review player (planted feet, grip,
hands on hips: scripts/mocap/pose-dump.mjs), and the Body of the model file is skinned here exactly as the player's
shader does it: pose correctives, linear skin and the per-vertex dual-quaternion share. Against the bind pose it reports
  creases    edges where the skin folds sharply inward that did not in the bind (fold over 100 degrees, 50 more than bound)
  stretched  triangles more than 1.8 times longer along one direction
  squeezed   triangles less than half as long along one direction
each as a share of the region's skin, with the frame where it is worst. --sheet renders, in clay, the worst frame of
each of the three most creased regions.
"""
import argparse, json, os, struct, subprocess, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import color_skin as cskin

ROOT = Path(__file__).resolve().parents[1]
BLENDER = os.environ.get('BLENDER_PATH') or str(ROOT / '.cache/blender/blender-5.2.3-windows-x64/blender.exe')
COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NUM = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
PROPS = {'barbell-deadlift-grey-female': 'barbell', 'barbell-bent-over-row-grey-female': 'barbell', 'lunge-grey-female': '', 'twist-squat-grey-female': ''}
# Region of a vertex: the first entry whose keys match the joint that moves it most.
REGIONS = (('shoulder', ('Shoulder', 'UpperarmTwist01', 'RibsTwist', 'Breast')), ('upper arm', ('UpperarmTwist02', 'LeftArm', 'RightArm')), ('elbow', ('ElbowShare', 'ForeArm')),
           ('forearm and wrist', ('ForearmTwist', 'Hand')), ('hip', ('UpLeg', 'ThighTwist', 'Pelvis', 'Hips')), ('knee', ('KneeShare', 'LeftLeg', 'RightLeg')),
           ('shin and foot', ('CalfTwist', 'Foot', 'Toe')), ('waist and back', ('Spine', 'Waist')), ('neck and head', ('',)))


class Glb:
    def __init__(self, path):
        with open(path, 'rb') as f:
            f.read(12); n, _ = struct.unpack('<II', f.read(8)); self.gltf = json.loads(f.read(n)); n, _ = struct.unpack('<II', f.read(8)); self.blob = f.read(n)

    def view(self, bvi, dt, n, count, extra=0):
        bv = self.gltf['bufferViews'][bvi]; off = bv.get('byteOffset', 0) + extra; size = np.dtype(dt).itemsize * n; stride = bv.get('byteStride') or size
        if stride != size:
            raw = np.frombuffer(self.blob, np.uint8, count=stride * (count - 1) + size, offset=off)
            return raw[(np.arange(count)[:, None] * stride + np.arange(size)[None]).ravel()].view(dt).reshape(count, n).copy()
        return np.frombuffer(self.blob, dt, count=count * n, offset=off).reshape(count, n).copy()

    def accessor(self, i):
        acc = self.gltf['accessors'][i]; n = NUM[acc['type']]; dt = COMP[acc['componentType']]
        out = self.view(acc['bufferView'], dt, n, acc['count'], acc.get('byteOffset', 0)) if 'bufferView' in acc else np.zeros((acc['count'], n), dt)
        if 'sparse' in acc:
            sp = acc['sparse']; ind = self.view(sp['indices']['bufferView'], COMP[sp['indices']['componentType']], 1, sp['count'], sp['indices'].get('byteOffset', 0))[:, 0]
            out[ind] = self.view(sp['values']['bufferView'], dt, n, sp['count'], sp['values'].get('byteOffset', 0))
        return out


class Body:
    """The Body mesh of a dancer's GLB: every primitive joined, with its skin and pose correctives."""

    def __init__(self, path):
        g = Glb(path); gl = g.gltf; mesh = next(m for m in gl['meshes'] if 'Body' in m['name']); node = next(n for n in gl['nodes'] if n.get('mesh') == gl['meshes'].index(mesh))
        skin = gl['skins'][node['skin']]; self.joints = [gl['nodes'][j]['name'] for j in skin['joints']]; names = mesh.get('extras', {}).get('targetNames', [])
        self.heads = np.linalg.inv(g.accessor(skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1).astype(np.float64))[:, :3, 3]   # where each joint rests
        self.shapes = {n: i for i, n in enumerate(names) if n.startswith(('ArmPose', 'Bend'))}; P, J, W, D, F, T = [], [], [], [], [], {n: [] for n in self.shapes}; base = 0
        for prim in mesh['primitives']:
            at = prim['attributes']; p = g.accessor(at['POSITION']).astype(np.float64); P.append(p); J.append(g.accessor(at['JOINTS_0']).astype(np.int64)); w = g.accessor(at['WEIGHTS_0']).astype(np.float64)
            W.append(w / w.sum(1, keepdims=True)); D.append(g.accessor(at['_DQS'])[:, 0].astype(np.float64) if '_DQS' in at else np.zeros(len(p)))
            F.append(g.accessor(prim['indices']).reshape(-1, 3).astype(np.int64) + base); base += len(p)
            for n, i in self.shapes.items(): T[n].append(g.accessor(prim['targets'][i]['POSITION']).astype(np.float64))
        self.P, self.J, self.W, self.D, self.F = np.concatenate(P), np.concatenate(J), np.concatenate(W), np.concatenate(D), np.concatenate(F)
        self.T = {n: np.concatenate(v) for n, v in T.items()}
        # The GLB splits vertices along UV seams: weld them by position, so that every edge has both its faces.
        _, first, weld = np.unique(np.round(self.P, 6), axis=0, return_index=True, return_inverse=True); self.first = first; Fw = weld.ravel()[self.F]
        self.Fw = Fw[(Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])]
        best = self.J[np.arange(len(self.P)), self.W.argmax(1)][first]; region = np.array([next(k for k, (_, keys) in enumerate(REGIONS) if any(key in name for key in keys)) for name in self.joints])
        self.label = region[best]

    def posed(self, frame):
        """Welded vertex positions in the model's own space for one frame of a pose dump."""
        # three.js draws sum(w * joint) * vertex in the stage's space, which is the model's own up to the stage's uniform
        # scale: take that scale out, so lengths compare with the bind.
        G = np.stack([np.array(frame['joints'][n]).reshape(4, 4).T for n in self.joints]); scale = np.cbrt(np.abs(np.linalg.det(G[0, :3, :3]))); G[:, :3] /= scale; P = self.P.copy()
        for n, weight in frame['morphs'].items():
            if weight and n in self.T: P += weight * self.T[n]
        self.at = np.einsum('nij,nj->ni', G[:, :3, :3], self.heads) + G[:, :3, 3]                                 # where each joint is now
        return cskin.skin(P, self.J, self.W, G, self.D)[self.first]


def folds(P, F):
    """Per edge: the fold between its two faces in degrees, positive where the skin folds inward (a valley)."""
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20); c = P[F].mean(1)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); f = np.tile(np.arange(len(F)), 3); key = np.sort(e, 1); order = np.lexsort((key[:, 1], key[:, 0])); key, f = key[order], f[order]
    same = (key[1:] == key[:-1]).all(1); a, b = f[:-1][same], f[1:][same]
    angle = np.degrees(np.arccos(np.clip((n[a] * n[b]).sum(1), -1, 1))); valley = ((c[b] - c[a]) * n[a]).sum(1) > 0
    return key[:-1][same], np.where(valley, angle, -angle)


def stretches(P0, P1, F):
    """Longest and shortest stretch of every triangle from P0 to P1."""
    def frame(a, b):
        e1 = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12); nrm = np.cross(a, b); nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12); e2 = np.cross(nrm, e1)
        return np.stack([np.stack([(a * e1).sum(1), (b * e1).sum(1)], 1), np.stack([(a * e2).sum(1), (b * e2).sum(1)], 1)], 1)
    M0 = frame(P0[F[:, 1]] - P0[F[:, 0]], P0[F[:, 2]] - P0[F[:, 0]]); M1 = frame(P1[F[:, 1]] - P1[F[:, 0]], P1[F[:, 2]] - P1[F[:, 0]])
    ok = np.abs(np.linalg.det(M0)) > 1e-14; s = np.ones((len(F), 2)); s[ok] = np.linalg.svd(M1[ok] @ np.linalg.inv(M0[ok]), compute_uv=False)
    return s[:, 0], s[:, 1]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--character', required=True); ap.add_argument('--clips'); ap.add_argument('--frames', type=int, default=10); ap.add_argument('--glb')
    ap.add_argument('--sheet'); ap.add_argument('--clip-dir', default='assets/reference/motions/exercises/clips'); ap.add_argument('--json')
    ap.add_argument('--at', help='centre the sheet on this joint (e.g. LeftForeArm) instead of the region'); ap.add_argument('--dist', type=float, default=1.5)
    ap.add_argument('--show', help='what the sheet shows instead of the three most creased regions: region:measure pairs, e.g. knee:stretched,hip:squeezed')
    a = ap.parse_args(); glb = Path(a.glb) if a.glb else ROOT / 'assets/public/models' / f'{a.character}.glb'; body = Body(glb)
    rest = body.P[body.first]; edge, bound = folds(rest, body.Fw); er = body.label[edge[:, 0]]; fr = body.label[body.Fw[:, 0]]
    work = ROOT / '.cache/mocap/audit'; work.mkdir(parents=True, exist_ok=True)
    clips = sorted((ROOT / a.clip_dir).glob('*.json')) if not a.clips else [ROOT / a.clip_dir / f'{c}.json' for c in a.clips.split(',')]
    worst = {r[0]: dict(creases=0.0, stretched=0.0, squeezed=0.0, where={}) for r in REGIONS}; keep = {}; joints = {}
    for clip in clips:
        period = json.loads(clip.read_text())['duration']; times = ','.join('%.3f' % (period * i / a.frames) for i in range(a.frames)); out = work / f'{a.character}-{clip.stem}.json'
        prop = PROPS.get(clip.stem, 'dumbbells'); cmd = ['node', 'scripts/mocap/pose-dump.mjs', str(clip), a.character, times, str(out)] + ([prop] if prop else [])
        if a.glb: cmd += ['', str(glb)] if not prop else [str(glb)]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        if r.returncode: print(r.stdout[-800:], r.stderr[-1500:]); sys.exit(1)
        for frame in json.loads(out.read_text()):
            P = body.posed(frame); _, now = folds(P, body.Fw); s1, s2 = stretches(rest, P, body.Fw)
            found = {'creases': ((now > 100) & (now - bound > 50), er), 'stretched': (s1 > 1.8, fr), 'squeezed': (s2 < .5, fr)}
            for k, (name, _) in enumerate(REGIONS):
                for what, (flag, region) in found.items():
                    share = float(flag[region == k].mean()) if (region == k).any() else 0.0
                    if share > worst[name][what]: worst[name][what] = share; worst[name]['where'][what] = f"{clip.stem} at {frame['time']:.2f} s"; keep[(name, what)] = P; joints[(name, what)] = body.at.copy()
    short = lambda text: text.replace('-grey-female', '').replace('-fullcolor-female', '').replace('dumbbell-', '').replace('standing-', '')[:30]
    print(f'{a.character}: {len(clips)} clips x {a.frames} frames, {len(rest)} vertices ({glb.name})')
    print('  %-18s %-40s %-40s %s' % ('region', 'creased edges (worst frame)', 'stretched over 1.8x', 'squeezed under half'))
    for name, w in worst.items():
        cell = lambda what: '%5.2f%%  %s' % (100 * w[what], short(w['where'].get(what, '')))
        print('  %-18s %-40s %-40s %s' % (name, cell('creases'), cell('stretched'), cell('squeezed')))
    if a.json: Path(a.json).write_text(json.dumps(worst, indent=1))
    if a.sheet:
        ranked = [tuple(pair.split(':')) for pair in a.show.split(',')] if a.show else [(n, 'creases') for _, n in sorted(((w['creases'], n) for n, w in worst.items()), reverse=True)[:3]]
        ranked = [pair for pair in ranked if pair in keep]; data = {'f': body.Fw}; items = []
        for i, (name, what) in enumerate(ranked):
            P = keep[(name, what)]; centre = joints[(name, what)][body.joints.index(a.at)] if a.at else P[body.label == [r[0] for r in REGIONS].index(name)].mean(0); data[f'v{i}'] = np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)
            target = [float(centre[0]), float(-centre[2]), float(centre[1])]
            items.append(dict(npz=str(work / 'sheet.npz'), v=f'v{i}', f='f', color=None, out=str(work / f'sheet-{i}'), views=[dict(name=nm, az=az, el=8, dist=a.dist, target=target, lens=70) for nm, az in (('front', 0), ('left', 90), ('back', 180), ('right', 270))]))
        np.savez(work / 'sheet.npz', **data); (work / 'sheet.json').write_text(json.dumps(dict(res=[700, 700], items=items)))
        r = subprocess.run([BLENDER, '-b', '--factory-startup', '--python-exit-code', '1', '--python', str(ROOT / 'scripts/render-color-clay.py'), '--', str(work / 'sheet.json')], capture_output=True, text=True)
        if 'RENDER DONE' not in r.stdout: print(r.stdout[-1500:], r.stderr[-1500:]); sys.exit(1)
        from PIL import Image, ImageDraw
        im = Image.new('RGB', (4 * 500, 500 * len(ranked)), (18, 20, 24)); d = ImageDraw.Draw(im)
        for i, (name, what) in enumerate(ranked):
            for j, nm in enumerate(('front', 'left', 'back', 'right')):
                im.paste(Image.open(work / f'sheet-{i}-{nm}.png').convert('RGB').resize((500, 500)), (j * 500, i * 500)); d.text((j * 500 + 6, i * 500 + 4), f"{name} {what}: {short(worst[name]['where'].get(what, ''))} {nm}", fill=(240, 240, 240))
        im.save(a.sheet, quality=90); print('  sheet', a.sheet)


if __name__ == '__main__':
    main()
