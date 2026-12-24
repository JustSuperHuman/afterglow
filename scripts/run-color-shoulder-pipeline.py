"""Rebuild the Color dancers' shoulders and export them for the dance runtimes.

    python scripts/run-color-shoulder-pipeline.py [--character mr-color|ms-color] [--from STEP] [--install]

Steps, each reading only what the earlier ones wrote under artifacts/color-shoulders/ (source .blend files are read only):
  dump        Blender  scripts/dump-color-body.py           reference body and each sculpt: mesh, weights, skeleton
  visibility  Blender  scripts/measure-color-visibility.py  which skin the arms-down sculpt hides
  rebuild     Python   scripts/rebuild-color-shoulders.py   sculpt adjustments, T-pose bind, arms-down and raised-arm correctives
  skin        Python   scripts/repair-color-hidden-skin.py  skin maps for the skin that was hidden
  export      Blender  scripts/prepare-color-dancers.py     dance GLB -> artifacts/color-shoulders/export
--install copies the exported GLBs to assets/public/models/.

Sources: Mr. Color is the untouched dressed v2 sculpt; Ms. Color is the October 15 model in F:/Color-Models (set
MS_COLOR_BLEND to use another copy). The reference is the CC4 body both were built on.
"""
import argparse, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'artifacts/color-shoulders'
BLENDER = os.environ.get('BLENDER_PATH') or str(ROOT / '.cache/blender/blender-5.2.3-windows-x64/blender.exe')
SOURCES = {'mr-color': ROOT / 'assets/characters/mr-color/model/mrcolor_v2_acc.blend',
           'ms-color': Path(os.environ.get('MS_COLOR_BLEND') or 'F:/Color-Models/ms-color/b/model/mscolor.blend')}
REFERENCE = ROOT / 'assets/characters/shared/dan-ref/Dan.blend'
# Mr. Color's torso (lats, back) comes from his October 12-15 model; his arms stay those of the October 7 sculpt.
TORSO_DONOR = {'mr-color': Path(os.environ.get('MR_COLOR_TORSO_BLEND') or 'F:/Color-Models/mr-color/model/mrcolor_v2_acc.blend')}
STEPS = ['dump', 'visibility', 'rebuild', 'skin', 'export']
ap = argparse.ArgumentParser(); ap.add_argument('--character', choices=list(SOURCES)); ap.add_argument('--from', dest='start', choices=STEPS, default=STEPS[0])
ap.add_argument('--to', dest='stop', choices=STEPS, default=STEPS[-1]); ap.add_argument('--install', action='store_true')
args = ap.parse_args()
characters = [args.character] if args.character else list(SOURCES)


def run(*cmd):
    print('>', ' '.join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True)


def blender(script, *extra):
    run(BLENDER, '-b', '--factory-startup', '--disable-autoexec', '--python-exit-code', '1', '--python', ROOT / 'scripts' / script, '--', *extra)


def py(script, *extra):
    run(sys.executable, ROOT / 'scripts' / script, *extra)


for step in STEPS[STEPS.index(args.start):STEPS.index(args.stop) + 1]:
    print(f'==== {step}', flush=True)
    for kind in characters:
        (WORK / kind).mkdir(parents=True, exist_ok=True)
        if step == 'dump':
            if not (WORK / 'dan.npz').exists():
                blender('dump-color-body.py', REFERENCE, WORK / 'dan.npz', 2, '--subdiv')
                blender('extract-color-reference-skin.py', REFERENCE, WORK / 'reference-skin')
            blender('dump-color-body.py', SOURCES[kind], WORK / kind / 'body.npz', 2)
            if kind in TORSO_DONOR: blender('dump-color-body.py', TORSO_DONOR[kind], WORK / kind / 'torso-donor.npz', 2)
        elif step == 'visibility': blender('measure-color-visibility.py', WORK / kind / 'body.npz', WORK / kind / 'visibility.npy')
        elif step == 'rebuild': py('rebuild-color-shoulders.py', '--character', kind, '--work', WORK)
        elif step == 'skin': py('repair-color-hidden-skin.py', '--character', kind, '--work', WORK)
        elif step == 'export':
            blender('prepare-color-dancers.py', '--character', kind, '--output-dir', WORK / 'export', '--shoulders', WORK, '--source-blend', SOURCES[kind])
if args.install:
    for kind in characters:
        shutil.copy2(WORK / 'export' / f'{kind}.glb', ROOT / 'assets/public/models' / f'{kind}.glb'); print('installed', kind)
print('PIPELINE DONE')
