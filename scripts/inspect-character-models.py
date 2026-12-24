"""Inspect editable character models without changing them. Run inside Blender."""
import bpy
import json
import os
import sys

args = sys.argv[sys.argv.index('--') + 1:]
report = []
for filename in args[1:]:
    bpy.ops.wm.open_mainfile(filepath=filename)
    images = []
    for image in bpy.data.images:
        if image.source not in {'FILE', 'TILED'}:
            continue
        resolved = bpy.path.abspath(image.filepath, library=image.library)
        images.append({'name': image.name, 'path': image.filepath,
                       'resolved': resolved, 'packed': bool(image.packed_file),
                       'exists': os.path.isfile(resolved), 'users': image.users,
                       'worlds': [{'name': world.name, 'users': world.users,
                                   'active': world == bpy.context.scene.world}
                                  for world in bpy.data.worlds if world.node_tree and
                                  any(getattr(node, 'image', None) == image for node in world.node_tree.nodes)]})
    bodies = [o for o in bpy.data.objects if o.type == 'MESH' and o.name == 'Body']
    report.append({'file': filename, 'images': images,
                   'libraries': [bpy.path.abspath(lib.filepath) for lib in bpy.data.libraries],
                   'armatures': {o.name: len(o.data.bones) for o in bpy.data.objects if o.type == 'ARMATURE'},
                   'highlightCount': len([k for k in bodies[0].keys() if k.startswith('hl_') and k != 'hl_all']) if bodies else 0,
                   'objects': [o.name for o in bpy.data.objects]})
with open(args[0], 'w', encoding='utf-8') as handle:
    json.dump(report, handle, indent=2)
print('INSPECTED', len(report), flush=True)
