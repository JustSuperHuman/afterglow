"""Save the CC4 reference body's packed Body and Arm skin maps as PNG files for the hidden-skin repair.

    blender -b --factory-startup --disable-autoexec -P scripts/extract-color-reference-skin.py -- Dan.blend out_dir
"""
import bpy, sys
from pathlib import Path

src, out = sys.argv[sys.argv.index('--') + 1:][:2]; out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=src, load_ui=False, use_scripts=False)
body = bpy.data.objects['Body']
for slot in body.material_slots:
    m = slot.material
    if not m or not m.use_nodes: continue
    tile = next((t for t in ('Body', 'Arm') if f'Skin_{t}' in m.name), None)
    if not tile: continue
    for n in m.node_tree.nodes:
        if n.type != 'TEX_IMAGE' or not n.image: continue
        kind = 'base' if 'Diffuse' in n.image.name else 'nrm' if 'Normal' in n.image.name else None
        if not kind: continue
        img = n.image
        if img.size[0] == 0: print('MISSING', img.name); continue
        copy = img.copy(); copy.filepath_raw = str(out / f'{tile}_{kind}.png'); copy.file_format = 'PNG'
        try: copy.save()
        except RuntimeError:
            copy.scale(img.size[0], img.size[1]); copy.save()
        print('SAVED', tile, kind, tuple(img.size), 'packed' if img.packed_file else 'file')
