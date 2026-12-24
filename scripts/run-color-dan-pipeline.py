"""Rebuild Mr. Color v3 (Dan-structured torso and shoulders) end to end.

    python scripts/run-color-dan-pipeline.py [--from STEP] [--install]

Steps (each reads only the previous steps' outputs; the v2 source .blend files are never modified):
  rebuild   Blender  scripts/rebuild-color-dan-torso.py   Dan's layout, A pose, casts onto the sculpt
  fit       Python   scripts/fit-color-dan-torso.py       A-pose rest surface and arms-down ground truth
  textures  Python   scripts/transfer-color-dan-textures.py (source maps, old ink, reviewed runtime atlases)
  skin      Python   scripts/compose-color-dan-skin.py    clean repaired skin and normals
  tattoos   Python   scripts/apply-color-dan-tattoos.py   tattoos laid onto the v3 skin
  model     Blender  scripts/build-color-dan-model.py     model/mrcolor_v3_acc.blend and model/mrcolor_v3.blend
  export    Blender  scripts/prepare-color-dancers.py     dance GLB with correctives -> artifacts/mr-color-dan-rebuild/export
--install copies the exported GLB to assets/public/models/mr-color.glb.
"""
import argparse, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'artifacts/mr-color-dan-rebuild'
TEX3 = ROOT / 'assets/characters/mr-color/hybrid/tex_v3'
BLENDER = os.environ.get('BLENDER_PATH') or str(ROOT / '.cache/blender/blender-5.2.3-windows-x64/blender.exe')
STEPS = ['rebuild', 'fit', 'textures', 'skin', 'tattoos', 'model', 'export']
ap = argparse.ArgumentParser(); ap.add_argument('--from', dest='start', choices=STEPS, default=STEPS[0]); ap.add_argument('--install', action='store_true')
args = ap.parse_args()


def run(*cmd):
    print('>', ' '.join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True)


def blender(script, *extra):
    run(BLENDER, '-b', '--factory-startup', '--disable-autoexec', '--python-exit-code', '1', '--python', ROOT / 'scripts' / script, '--', *extra)


def py(script, *extra):
    run(sys.executable, ROOT / 'scripts' / script, *extra)


def tattoo_mesh():
    """Arms-down v3 surface (where the tattoos were designed) in the layout tattoo_apply expects."""
    z = np.load(WORK / 'stage1.npz'); s2 = np.load(WORK / 'stage2.npz')
    names = np.load(ROOT / 'assets/characters/mr-color/hybrid/dense_mesh.npz', allow_pickle=True)['mat_names']
    P = s2['Tdown'].astype(np.float64); tv = z['tv']
    n = np.cross(P[tv[:, 1]] - P[tv[:, 0]], P[tv[:, 2]] - P[tv[:, 0]]); N = np.zeros_like(P)
    for k in range(3):
        for a in range(3): N[:, a] += np.bincount(tv[:, k], weights=n[:, a], minlength=len(P))
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-20
    np.savez_compressed(WORK / 'dense_mesh_v3.npz', verts_final=P.astype(np.float32), normals=N.astype(np.float32), tri_verts=z['tv'],
                        tri_loops=z['tl'], tri_mat=z['pm'][z['tp']], loop_uv=z['uv'], mat_names=names)


for step in STEPS[STEPS.index(args.start):]:
    print(f'==== {step}', flush=True)
    if step == 'rebuild': blender('rebuild-color-dan-torso.py')
    elif step == 'fit': py('fit-color-dan-torso.py')
    elif step == 'textures':
        py('transfer-color-dan-textures.py', '--kinds', 'rough,bump,m0,m1,m2,m3,m4,red,x0,x1,x2,xred')
        py('transfer-color-dan-textures.py', '--kinds', 'base,nrm', '--out-dir', WORK / 'tex/source-base')
        py('transfer-color-dan-textures.py', '--kinds', 'tattoo', '--out-dir', WORK / 'tex/old-ink')
        py('transfer-color-dan-textures.py', '--runtime')
    elif step == 'skin': py('compose-color-dan-skin.py')
    elif step == 'tattoos':
        tattoo_mesh()
        py('apply-color-dan-tattoos.py', '--mesh', WORK / 'dense_mesh_v3.npz', '--bones', ROOT / 'assets/characters/mr-color/hybrid/bones_rest.json', '--out', TEX3)
        (TEX3 / 'Leg_tattoo.png').unlink(missing_ok=True)                 # the legs are unchanged; v3 keeps the original leg layer
    elif step == 'model':
        blender('build-color-dan-model.py', '--source', 'acc')
        blender('build-color-dan-model.py', '--source', 'base')
    elif step == 'export':
        blender('prepare-color-dancers.py', '--character', 'mr-color', '--output-dir', WORK / 'export')
if args.install:
    for dest in (ROOT / 'assets/public/models/mr-color.glb',):
        shutil.copy2(WORK / 'export/mr-color.glb', dest); print('installed', dest)
print('PIPELINE DONE')
