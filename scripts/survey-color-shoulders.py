"""Where a rebuilt Color dancer's shoulder cuts through itself, over the directions an arm can point.

    python scripts/survey-color-shoulders.py --character mr-color [--work artifacts/color-shoulders] [--sheet out.jpg]

The rebuilt body (<work>/<character>/rebuild.npz) is posed as the runtimes pose it (review-color-shoulders.py: skin,
arms-down, raised and forward-reach correctives) with the upper arm at every azimuth and elevation of a grid, the
collar following as it does in the captured exercises. For each pose it counts the pairs of triangles of the shoulder
girdle that cut each other and are not neighbours: skin passing through skin. Clay renders hide this; a number does
not. Before the forward-reach keys and the unfolded nipples Mr. Color's grid added up to 25,900 pairs, after to 5,300,
all of them thin lines where the arm lies against the chest. --sheet renders the three worst poses with the cut
skin in red.

Run under Blender by itself (it needs Blender's BVH): this file is both the survey and the Blender job.
"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BLENDER = os.environ.get('BLENDER_PATH') or str(ROOT / '.cache/blender/blender-5.2.3-windows-x64/blender.exe')
AZIMUTHS = (-45, 0, 30, 60, 90); ELEVATIONS = (-70, -45, -20, 0, 30)


def cuts(job):
    """Blender side: for every shape of the job, the pairs of triangles that cut each other."""
    from mathutils.bvhtree import BVHTree
    z = np.load(job['npz']); F = z['f'].astype(np.int64); sel = np.where(z['mask'])[0]; Fs = F[sel]; out = {}
    for key in job['keys']:
        V = z[key].astype(np.float64); tree = BVHTree.FromPolygons(V.tolist(), Fs.tolist(), epsilon=0.0)
        pairs = np.array(tree.overlap(tree), dtype=np.int64).reshape(-1, 2); pairs = pairs[pairs[:, 0] < pairs[:, 1]]
        a, b = Fs[pairs[:, 0]], Fs[pairs[:, 1]]; pairs = pairs[~(a[:, :, None] == b[:, None, :]).any((1, 2))]   # neighbours share a vertex
        mark = np.zeros(len(V), np.float32); mark[Fs[pairs.ravel()].ravel()] = 1; out['x_' + key] = mark
        print('CUTS %s %d' % (key, len(pairs)), flush=True)
    np.savez(job['out'], **out)


def collar(az, el):
    """Collar lift and forward turn that go with an arm direction, as measured in the captured exercises."""
    lift = float(np.clip(5 + .3 * el, -9, 28)) if el <= 0 else float(np.interp(el, [0, 35, 60], [5, 21, 26]))
    return lift, float(np.clip(.22 * az, -10, 22) * min(1.0, 1.6 * np.cos(np.radians(el))))


def main():
    import argparse, importlib.util
    ap = argparse.ArgumentParser(); ap.add_argument('--character', required=True); ap.add_argument('--work', type=Path, default=ROOT / 'artifacts/color-shoulders'); ap.add_argument('--sheet')
    a = ap.parse_args(); spec = importlib.util.spec_from_file_location('review', ROOT / 'scripts/review-color-shoulders.py'); review = importlib.util.module_from_spec(spec); spec.loader.exec_module(review)
    m = review.Model(a.work / a.character / 'rebuild.npz'); z = m.z; names = [str(n) for n in z['bone_names']]
    girdle = np.array([any(k in n for k in ('Clavicle', 'Upperarm', 'RibsTwist', 'Breast', 'Spine02', 'Spine01', 'Elbow')) for n in names])
    mask = ((z['w'] * girdle[z['idx']]).sum(1)[m.F] > .5).all(1); data = {'f': m.F, 'mask': mask}; keys = []
    for el in ELEVATIONS:
        for az in AZIMUTHS:
            p, e = np.radians(az), np.radians(el); key = 'p_%d_%d' % (az, el); keys.append(key)
            data[key] = m.shape({'both': dict(dir=(np.cos(e) * np.cos(p), -np.cos(e) * np.sin(p), np.sin(e)), clav=collar(az, el))})
    work = ROOT / '.cache/mocap/audit'; work.mkdir(parents=True, exist_ok=True); np.savez(work / 'survey.npz', **data)
    (work / 'survey.json').write_text(json.dumps(dict(npz=str(work / 'survey.npz'), keys=keys, out=str(work / 'survey-cuts.npz'))))
    r = subprocess.run([BLENDER, '-b', '--factory-startup', '--python-exit-code', '1', '--python', str(Path(__file__).resolve()), '--', str(work / 'survey.json')], capture_output=True, text=True)
    count = {line.split()[1]: int(line.split()[2]) for line in r.stdout.splitlines() if line.startswith('CUTS ')}
    if len(count) != len(keys): print(r.stdout[-2000:], r.stderr[-2000:]); sys.exit(1)
    print('%s: pairs of triangles of the shoulder girdle that cut each other (%d triangles looked at)' % (a.character, int(mask.sum())))
    print('   elevation / azimuth ' + ''.join('%7d' % az for az in AZIMUTHS))
    for el in ELEVATIONS: print('   %18d ' % el + ''.join('%7d' % count['p_%d_%d' % (az, el)] for az in AZIMUTHS))
    print('   total %d' % sum(count.values()))
    if a.sheet:
        from PIL import Image
        worst = sorted(keys, key=lambda k: -count[k])[:3]; marks = np.load(work / 'survey-cuts.npz'); res = 800
        for k in worst:
            col = np.zeros((len(m.bind), 3), np.float32) + [.62, .55, .5]; col[marks['x_' + k] > 0] = [.95, .15, .1]; data['c_' + k] = col
        np.savez(work / 'survey.npz', **data); views = (('oblique', 55, 10), ('front', 5, 0), ('low', 40, -40), ('side', 95, 0))
        items = [dict(npz=str(work / 'survey.npz'), v=k, f='f', color='c_' + k, out=str(work / f'survey-{k}'),
                      views=[dict(name=n, az=az, el=el, dist=1.05, target=[.2, -.14, 1.36], lens=50) for n, az, el in views]) for k in worst]
        (work / 'survey-sheet.json').write_text(json.dumps(dict(res=[res, res], items=items)))
        r = subprocess.run([BLENDER, '-b', '--factory-startup', '--python-exit-code', '1', '--python', str(ROOT / 'scripts/render-color-clay.py'), '--', str(work / 'survey-sheet.json')], capture_output=True, text=True)
        if 'RENDER DONE' not in r.stdout: print(r.stdout[-1500:], r.stderr[-1500:]); sys.exit(1)
        im = Image.new('RGB', (res * len(views), res * len(worst)))
        for i, k in enumerate(worst):
            for j, (n, _, _) in enumerate(views): im.paste(Image.open(work / f'survey-{k}-{n}.png').convert('RGB'), (j * res, i * res))
        im.save(a.sheet, quality=90); print('   sheet', a.sheet, '(rows: %s as azimuth_elevation)' % ', '.join(k[2:] for k in worst))


if __name__ == '__main__':
    if '--' in sys.argv and sys.argv[sys.argv.index('--') + 1].endswith('.json'): cuts(json.load(open(sys.argv[sys.argv.index('--') + 1])))
    else: main()
