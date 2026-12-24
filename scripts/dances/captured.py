"""Photograph a captured style's eight counts for its card, in the light the keyed styles stand in.

    blender -b --factory-startup --python scripts/dances/captured.py -- <body with poses>.glb <style>

Started by captured.mjs, which writes the body: one pose a frame, 48 frames.
"""
import sys
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import picture  # noqa: E402

source, style = sys.argv[sys.argv.index('--') + 1:]
folder = picture.ROOT / '.cache/dances/strips'
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 24
bpy.ops.import_scene.gltf(filepath=str(Path(source).resolve()))
for ob in list(bpy.data.objects):
    if ob.type != 'MESH':
        continue
    if not ob.vertex_groups:
        bpy.data.objects.remove(ob)
        continue
    ob.color = picture.CARD['shoes' if 'shoes' in ob.name else 'look' if 'look' in ob.name else 'body']
picture.studio(*picture.CARD_SIZE, **picture.CARD_VIEW)
temporary, row = folder / f'.{style}.png', []
scene.render.filepath = str(temporary)
for frame in range(48):
    scene.frame_set(frame)
    bpy.ops.render.render(write_still=True)
    row.append(picture.pixels(temporary))
picture.save(np.concatenate(row, 1), folder / f'{style}.png')
temporary.unlink(missing_ok=True)
