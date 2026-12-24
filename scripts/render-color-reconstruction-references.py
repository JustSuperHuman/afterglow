"""Render read-only, canonical T-pose references for the JustImagine/Tripo graft."""
import bpy
import json
from pathlib import Path
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/color-reconstruction/references'
OUT.mkdir(parents=True, exist_ok=True)
report = []
for character in ['mr-color', 'ms-color']:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(ROOT / 'assets/public/models' / (character + '.glb')))
    scene = bpy.context.scene
    for obj in list(scene.objects):
        if obj.type != 'MESH':
            continue
        if any(s in obj.name.lower() for s in ['chain', 'pendant', 'necklace']):
            obj.hide_render = True
        for m in obj.data.materials:
            if not m or not m.use_nodes:
                continue
            bsdf = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
            if bsdf:
                bsdf.inputs['Roughness'].default_value = .72
                bsdf.inputs['Metallic'].default_value = 0
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = 12
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 1600
    scene.render.resolution_percentage = 100
    scene.world = bpy.data.worlds.new('White studio')
    scene.world.use_nodes = True
    scene.world.node_tree.nodes['Background'].inputs[0].default_value = (1, 1, 1, 1)
    scene.world.node_tree.nodes['Background'].inputs[1].default_value = .8
    scene.view_settings.view_transform = 'Standard'
    scene.render.image_settings.file_format = 'PNG'
    for loc, energy, size in [((0,-4,4),300,5), ((0,4,4),300,5)]:
        data=bpy.data.lights.new('Softbox','AREA');data.energy=energy;data.shape='DISK';data.size=size
        light=bpy.data.objects.new('Softbox',data);scene.collection.objects.link(light)
        light.location=loc;light.rotation_euler=(Vector((0,0,1))-light.location).to_track_quat('-Z','Y').to_euler()
    data=bpy.data.cameras.new('Orthographic reference');data.type='ORTHO';data.ortho_scale=2.05
    camera=bpy.data.objects.new('Orthographic reference',data);scene.collection.objects.link(camera);scene.camera=camera
    target=Vector((0,0,.92))
    for view,location in [('front',(0,-5,.92)),('back',(0,5,.92))]:
        camera.location=location;camera.rotation_euler=(target-camera.location).to_track_quat('-Z','Y').to_euler()
        path=OUT/f'{character}-{view}.png';scene.render.filepath=str(path)
        bpy.ops.render.render(write_still=True)
        report.append({'character':character,'view':view,'file':str(path)})
    print('REFERENCE_READY',character,flush=True)
(OUT/'manifest.json').write_text(json.dumps(report,indent=2))
