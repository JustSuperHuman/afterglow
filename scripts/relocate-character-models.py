"""Repoint copied Blender files at this workspace, leaving the originals intact."""
import bpy
import json
import os
import sys
from pathlib import Path

project = Path(__file__).resolve().parents[1]
workspace = project / 'assets/characters'
sys.path.insert(0, str(workspace / 'shared'))
from workspace_paths import legacy_path

report = []
files = ['mr-color/model/mrcolor_v2_acc.blend', 'mr-color/model/mrcolor_v2.blend', 'ms-color/model/mscolor.blend']
for relative in files:
    filename = workspace / relative
    bpy.ops.wm.open_mainfile(filepath=str(filename))
    bpy.data.use_autopack = False
    stale = []
    for image in list(bpy.data.images):
        if image.source not in {'FILE', 'TILED'}:
            continue
        original = bpy.path.abspath(image.filepath, library=image.library)
        local = legacy_path(original)
        if image.packed_file:
            # Materialize packed rig textures so future unpacking also stays local.
            import hashlib
            packed = bytes(image.packed_file.data)
            suffix = Path(original).suffix or '.png'
            target = workspace / 'shared/packed-textures' / (hashlib.sha256(packed).hexdigest()[:16] + suffix)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(packed)
            image.filepath = bpy.path.relpath(str(target), start=str(filename.parent))
        elif os.path.isfile(local):
            image.filepath = bpy.path.relpath(local, start=str(filename.parent))
        elif image.users == 0:
            stale.append(image.name)
            bpy.data.images.remove(image)
        elif image.name.endswith('.hdr'):
            # The inherited CC4 world referenced a missing file on its creator's PC.
            worlds = [world for world in bpy.data.worlds if world.node_tree and
                      any(getattr(node, 'image', None) == image for node in world.node_tree.nodes)]
            if not worlds:
                raise RuntimeError(f'Missing environment is not a world texture: {image.name}')
            for world in worlds:
                world.node_tree.nodes.clear()
                background = world.node_tree.nodes.new('ShaderNodeBackground')
                background.inputs['Color'].default_value = (0.05, 0.055, 0.065, 1)
                background.inputs['Strength'].default_value = 0.35
                output = world.node_tree.nodes.new('ShaderNodeOutputWorld')
                world.node_tree.links.new(background.outputs['Background'], output.inputs['Surface'])
            stale.append(image.name)
            bpy.data.images.remove(image)
        else:
            raise RuntimeError(f'Missing used texture: {image.name}: {original}')
    # An unpacked font may be inherited from the rig; keep an editable local copy.
    for font in bpy.data.fonts:
        if font.filepath and font.filepath != '<builtin>' and os.path.isfile(bpy.path.abspath(font.filepath)):
            import shutil
            target = workspace / 'shared/fonts' / Path(font.filepath).name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(bpy.path.abspath(font.filepath), target)
            font.filepath = bpy.path.relpath(str(target), start=str(filename.parent))
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(filename))
    report.append({'file': relative, 'removedUnusedImages': stale, 'images': len(bpy.data.images)})
(workspace / 'relocation-report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print('RELOCATED', len(report))
