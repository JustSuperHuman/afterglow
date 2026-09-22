"""Inspect downloaded Blender rigs without executing embedded scripts.

blender --background --disable-autoexec --python scripts/inspect-franchise-rig.py -- source.blend report.json
Reports authored data, skin coverage, texture availability and evaluated geometry.
This structural audit is not a claim of dance-retargeting compatibility.
"""
import bpy
import json
import math
import sys
from pathlib import Path

args = sys.argv[sys.argv.index('--') + 1:]
source, output = Path(args[0]).resolve(), Path(args[1]).resolve()
bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False, use_scripts=False)
report = {
    'file': source.name,
    'blenderVersion': bpy.app.version_string,
    'embeddedScriptsExecuted': False,
    'armatures': [], 'meshes': [], 'images': [], 'warnings': [],
    'actions': [{'name': action.name, 'frameRange': list(action.frame_range)} for action in bpy.data.actions],
    'embeddedTextNames': [text.name for text in bpy.data.texts],
}
for obj in bpy.data.objects:
    if obj.type == 'ARMATURE':
        report['armatures'].append({
            'name': obj.name, 'boneCount': len(obj.data.bones),
            'deformBoneCount': sum(bone.use_deform for bone in obj.data.bones),
            'bones': [{'name': bone.name, 'parent': bone.parent.name if bone.parent else None,
                       'deform': bone.use_deform, 'head': list(bone.head_local),
                       'tail': list(bone.tail_local)} for bone in obj.data.bones],
            'constraintCount': sum(len(bone.constraints) for bone in obj.pose.bones),
            'driverCount': len(obj.animation_data.drivers) if obj.animation_data else 0,
        })
    if obj.type == 'MESH':
        modifiers = [mod for mod in obj.modifiers if mod.type == 'ARMATURE' and mod.object]
        names = {bone.name for mod in modifiers for bone in mod.object.data.bones if bone.use_deform}
        groups = {group.index for group in obj.vertex_groups if group.name in names}
        weights = [sum(group.weight for group in vertex.groups if group.group in groups) for vertex in obj.data.vertices]
        finite = all(math.isfinite(value) for vertex in obj.data.vertices for value in vertex.co)
        report['meshes'].append({
            'name': obj.name, 'vertices': len(obj.data.vertices), 'polygons': len(obj.data.polygons),
            'visibleInRender': not obj.hide_render, 'finiteVertices': finite,
            'armatures': [mod.object.name for mod in modifiers],
            'weightedVertices': sum(weight > 1e-6 for weight in weights),
            'unweightedVertices': sum(weight <= 1e-6 for weight in weights),
            'maxWeightSum': max(weights, default=0),
            'boneParent': obj.parent_bone if obj.parent_type == 'BONE' else None,
            'materials': [slot.material.name if slot.material else None for slot in obj.material_slots],
            'shapeKeys': len(obj.data.shape_keys.key_blocks) if obj.data.shape_keys else 0,
            'modifiers': [{'name': mod.name, 'type': mod.type} for mod in obj.modifiers],
        })
for img in bpy.data.images:
    if img.type in {'RENDER_RESULT', 'COMPOSITING'}:
        continue
    filepath = Path(bpy.path.abspath(img.filepath)) if img.filepath else None
    packed = bool(img.packed_file) or len(img.packed_files) > 0
    tile_paths = [Path(str(filepath).replace('<UDIM>', str(tile.number))) for tile in img.tiles] if filepath and img.source == 'TILED' else []
    exists = all(path.exists() for path in tile_paths) if tile_paths else filepath.exists() if filepath else False
    generated = img.source in {'GENERATED', 'VIEWER'}
    report['images'].append({'name': img.name, 'size': list(img.size), 'packed': packed,
                             'source': img.source, 'available': packed or exists or generated})
    if not packed and not exists and not generated:
        report['warnings'].append(f'Missing external image: {img.name}')
for mesh in report['meshes']:
    if not mesh['finiteVertices']:
        report['warnings'].append(f'Nonfinite coordinates: {mesh["name"]}')
    if mesh['armatures'] and mesh['unweightedVertices']:
        report['warnings'].append(f'{mesh["name"]}: {mesh["unweightedVertices"]} vertices have no deform-bone weights')
report['summary'] = {
    'armatureCount': len(report['armatures']),
    'deformBones': sum(rig['deformBoneCount'] for rig in report['armatures']),
    'skinnedMeshCount': sum(bool(mesh['armatures']) for mesh in report['meshes']),
    'weightedVertices': sum(mesh['weightedVertices'] for mesh in report['meshes']),
    'missingImages': sum(not image['available'] for image in report['images']),
    'danceCompatibility': 'Not yet verified',
}
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report['summary']))
