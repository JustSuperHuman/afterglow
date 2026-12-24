"""Build the studio's dance styles in Blender: key every move, bake it, check it, and save the editable file.

    blender -b --factory-startup --python scripts/dances/build.py -- --style vogue [--only vogue-hands] [--sheet folder] [--strip folder] [--blend file]

Writes one three.js clip per move to .cache/dances/<style>/, with the floor plan the stage needs: the body's path
and when each foot stands still.
"""
import argparse
import importlib
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import dancer as rigging  # noqa: E402
from dancer import COUNT, FPS, RIG, SIDES, Dancer, Move  # noqa: E402


def quaternions(m):
    """Rotation matrices [..., 3, 3] to x, y, z, w."""
    q = np.empty(m.shape[:-2] + (4,))
    t = np.trace(m, axis1=-2, axis2=-1)
    choices = np.stack([m[..., 0, 0], m[..., 1, 1], m[..., 2, 2], t], -1)
    pick = choices.argmax(-1)
    for c in range(3):
        i, j, k = c, (c + 1) % 3, (c + 2) % 3
        at = pick == c
        q[at, i] = 1 - t[at] + 2 * m[at, i, i]
        q[at, j] = m[at, j, i] + m[at, i, j]
        q[at, k] = m[at, k, i] + m[at, i, k]
        q[at, 3] = m[at, k, j] - m[at, j, k]
    at = pick == 3
    q[at, 0], q[at, 1], q[at, 2], q[at, 3] = m[at, 2, 1] - m[at, 1, 2], m[at, 0, 2] - m[at, 2, 0], m[at, 1, 0] - m[at, 0, 1], 1 + t[at]
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    flip = np.where((q[1:] * q[:-1]).sum(-1) < 0, -1., 1.)
    q[1:] *= np.cumprod(flip, 0)[..., None]
    return q


def bake(dancer, move):
    """World matrices of every joint on every frame, first and last included."""
    scene, frames = bpy.context.scene, int(move.counts * COUNT) + 1
    pose = dancer.object.pose.bones
    order = [pose.find(n) for n in dancer.deform]
    flat, out = np.empty(len(pose) * 16, np.float32), np.empty((frames, len(order), 4, 4))
    for f in range(frames):
        scene.frame_set(f)
        evaluated = dancer.object.evaluated_get(bpy.context.evaluated_depsgraph_get())
        evaluated.pose.bones.foreach_get('matrix', flat)
        out[f] = flat.reshape(-1, 4, 4)[order].transpose(0, 2, 1)
    return out


def thin(times, values, tolerance):
    """Keep the keys a straight blend between neighbours cannot reproduce."""
    keep, stack = {0, len(times) - 1}, [(0, len(times) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        u = ((times[a + 1:b] - times[a]) / (times[b] - times[a]))[:, None]
        line = values[a] * (1 - u) + values[b] * u
        if values.shape[1] == 4:
            line /= np.maximum(1e-9, np.linalg.norm(line, axis=1, keepdims=True))
            error = 2 * np.degrees(np.arccos(np.clip(np.abs((line * values[a + 1:b]).sum(1)), 0, 1)))
        else:
            error = np.abs(line - values[a + 1:b]).max(1)
        worst = int(error.argmax())
        if error[worst] > tolerance or b - a > 60:
            middle = a + 1 + (worst if error[worst] > tolerance else (b - a) // 2 - 1)
            keep.add(middle)
            stack += [(a, middle), (middle, b)]
    return sorted(keep)


def clip(dancer, move, world, name):
    names, index = dancer.deform, {n: i for i, n in enumerate(dancer.deform)}
    times = np.arange(len(world)) / FPS
    tracks = []
    path = world[:, index['Hips'], :3, 3]
    keep = thin(times, path[:, 1:2], .0012)
    rest = dancer.rest['Hips'].translation
    tracks.append(dict(name='Hips.position', type='vector', times=np.round(times[keep], 5).tolist(), values=np.round(np.stack([np.full(len(keep), rest.x), path[keep, 1], np.full(len(keep), rest.z)], 1), 5).ravel().tolist()))
    for track in RIG['trackOrder'][1:]:
        bone = track.split('.')[0]
        parent = dancer.parents[bone]
        local = world[:, index[bone], :3, :3]
        if parent:
            local = np.einsum('tji,tjk->tik', world[:, index[parent], :3, :3], local)
        q = quaternions(local)
        finger = 'Hand' in bone and bone[-1].isdigit()
        keep = thin(times, q, .5 if finger else .14)
        if finger and np.abs(q - q[0]).max() < 2e-3:
            keep = [0, len(q) - 1]
        tracks.append(dict(name=track, type='quaternion', times=np.round(times[keep], 5).tolist(), values=np.round(q[keep], 5).ravel().tolist()))
    # The floor plan, sixteen samples a count, in hip heights: the path of the body and of each ankle, and how firmly the foot is on the floor.
    samples = int(move.counts * 16)
    at = np.linspace(0, len(world) - 1, samples, endpoint=False)
    over = lambda points: {axis: np.round(np.interp(at, np.arange(len(world)), points[:, i]) / rest.y, 4).tolist() for i, axis in ((0, 'x'), (2, 'z'))}
    foot = lambda s: dict(**over(world[:, index[f'{SIDES[s][0]}Foot'], :3, 3]), firm=[round(move.planted(s, i / 16, True), 2) for i in range(samples)])
    floor = dict(rate=16, **over(path), left=foot('L'), right=foot('R'))
    if move.turns or abs(move.facing) > 1:  # Which way the body faces, in radians.
        floor['turn'] = np.round(np.interp(at, np.arange(len(world)), move.faced), 3).tolist() if move.turns else round(math.radians(move.facing), 3)
    return dict(name=name, duration=round(times[-1], 5), tracks=tracks, blendMode=2500, userData=dict(floor=floor))


def check(dancer, move, world):
    """Numbers that give a bad move away before anyone looks at it."""
    index, notes = {n: i for i, n in enumerate(dancer.deform)}, {}
    p = lambda b: world[:, index[b], :3, 3]
    slip, sink, float_ = 0, 0, 0
    for s, (side, _) in SIDES.items():
        toe = p(f'{side}ToeBase')
        firm = np.array([move.planted(s, f / COUNT) for f in range(len(world))])
        both = (firm[1:] > .99) & (firm[:-1] > .99)
        if both.any():
            step = np.linalg.norm(np.diff(toe[:, [0, 2]], axis=0), axis=1)[both]
            if (fast := float(np.percentile(step, 98) * FPS * 100)) > slip:
                slip = fast
                moving = np.where(both)[0][step >= np.percentile(step, 97)]
                notes['slid'] = f'{s}@{moving.min() / COUNT:.2f}-{moving.max() / COUNT:.2f}'
        sink = min(sink, float((toe[:, 1] - .022).min()), float((p(f'{side}Foot')[:, 1] - .075).min()))
        float_ = max(float_, float((toe[firm > .99, 1] - .022).max(initial=0)))
    turn = 0
    for bone in dancer.deform:
        if bone[-1].isdigit() and 'Hand' in bone:
            continue
        parent = dancer.parents[bone]
        local = world[:, index[bone], :3, :3]
        if parent:
            local = np.einsum('tji,tjk->tik', world[:, index[parent], :3, :3], local)
        q = quaternions(local)
        step = 2 * np.degrees(np.arccos(np.clip(np.abs((q[1:] * q[:-1]).sum(-1)), 0, 1)))
        if step.max() > turn:
            turn, notes['fastest'] = float(step.max()), f'{bone}@{step.argmax() / COUNT:.2f}'
    hand = 0
    for side in ('Left', 'Right'):
        step = np.linalg.norm(np.diff(p(f'{side}Hand'), axis=0), axis=1)
        if step.max() > hand:
            hand, notes['swung'] = float(step.max()), f'{side[0]}@{step.argmax() / COUNT:.2f}'
    # Hands and forearms against the body, as capsules.
    def gap(points, a, b, radius):
        ab = b - a
        u = np.clip(((points - a) * ab).sum(1) / (ab * ab).sum(1), 0, 1)[:, None]
        return np.linalg.norm(points - a - ab * u, axis=1) - radius
    near = []
    for side in ('Left', 'Right'):
        wrist, elbow, knuckle = p(f'{side}Hand'), p(f'{side}ForeArm'), p(f'{side}HandMiddle1')
        for what, points in (('hand', knuckle), ('wrist', wrist), ('forearm', (wrist + elbow) / 2)):
            torso = gap(points, p('Hips'), p('Spine2'), .135)
            head = gap(points, p('Neck'), p('Head') + (p('Head') - p('Neck')) * .7, .095)
            for where, g in (('body', torso), ('head', head)):
                near.append((float(g.min()), f'{side[0]} {what}/{where}@{g.argmin() / COUNT:.2f}'))
    gapped = min(near)
    loop = 2 * np.degrees(np.arccos(np.clip(np.abs((quaternions(world[:, :, :3, :3])[0] * quaternions(world[:, :, :3, :3])[-1]).sum(-1)), 0, 1))).max()
    return dict(slip=f"{slip:.1f} {notes.get('slid', '')}", sink=round(sink * 100, 1), float=round(float_ * 100, 1), turn=round(turn, 1), at=notes['fastest'], hand=f"{hand:.3f} {notes['swung']}", near=f'{gapped[0] * 100:.1f} {gapped[1]}', loop=round(float(loop), 2), hips=f"{p('Hips')[:, 1].min():.2f}-{p('Hips')[:, 1].max():.2f}", path=round(float(np.hypot(p('Hips')[:, 0], p('Hips')[:, 2]).max()), 2))


def perform(dancer, module, spec):
    """One move, or a routine that strings the style's moves together ('name' as danced, '-name' on the other side)."""
    if 'chain' not in spec:
        move = Move(dancer, spec['counts'], **spec.get('home', {}))
        spec['dance'](move)
        return move
    parts = []
    for name in spec['chain'].split():
        part = perform(dancer, module, next(m for m in module.moves if m['id'] == f"{module.prefix}-{name.lstrip('-')}"))
        parts.append(part.reflect() if name.startswith('-') else part)
    return Move.chain(dancer, parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--style', required=True)
    parser.add_argument('--only')
    parser.add_argument('--sheet')
    parser.add_argument('--frames', type=int, default=8)
    parser.add_argument('--blend')
    parser.add_argument('--strip')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    scene = bpy.context.scene
    scene.render.fps = FPS
    out = ROOT / '.cache/dances' / args.style
    out.mkdir(parents=True, exist_ok=True)
    dancer = Dancer()
    module = importlib.import_module(f'styles.{args.style}')
    only = args.only.split(',') if args.only else None
    pictures = []
    for spec in module.moves:
        if only and spec['id'] not in only:
            continue
        began = time.time()
        move = perform(dancer, module, spec)
        action = move.write(f"{module.label} / {spec['label']}")
        world = bake(dancer, move)
        report = check(dancer, move, world)
        data = clip(dancer, move, world, spec['label'])
        data['userData']['hand'] = float(report['hand'].split()[0])  # Metres in a sixtieth of a second, at 120 BPM.
        (out / f"{spec['id']}.json").write_text(json.dumps(data, separators=(',', ':')))
        np.save(out / f"{spec['id']}.npy", world.astype(np.float32))
        print(f"MOVE {spec['id']:<22}{move.counts:>4} counts {len(json.dumps(data)) // 1024:>5} KB {time.time() - began:5.1f}s ", json.dumps(report), flush=True)
        pictures.append(({**spec, 'counts': move.counts}, action))
    if not only:
        fields = ('id', 'label', 'energy', 'family', 'roles', 'mirrored')
        (out / 'moves.json').write_text(json.dumps(dict(label=module.label, tempo=module.tempo, moves=[
            {**{f: spec[f] for f in fields if f in spec}, 'counts': spec['counts'], **({'routine': True} if 'chain' in spec else {})} for spec, _ in pictures])))
    if args.strip:
        import picture
        picture.strip(dancer, next(p for p in pictures if p[0]['id'] == module.poster), Path(args.strip).resolve(), args.style)
    if args.sheet:
        import picture
        picture.sheets(dancer, pictures, Path(args.sheet) if Path(args.sheet).is_absolute() else ROOT / args.sheet, args.style, args.frames)
    if args.blend:
        Path(args.blend).parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(Path(args.blend).resolve()), compress=True)


main()
