"""Read-only, same-camera clay comparison of the old and current Color models."""
import bpy
import json
import math
from pathlib import Path
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/color-source-comparison'
OUT.mkdir(parents=True, exist_ok=True)
reports = []
for kind, version, filename in [
    ('mr-color', 'old', ROOT/'assets/characters/mr-color/model/mrcolor_v2_acc.blend'),
    ('mr-color', 'latest', Path('F:/Color-Models/mr-color/model/mrcolor_v2_acc.blend')),
    ('ms-color', 'old', ROOT/'assets/characters/ms-color/model/mscolor.blend'),
    ('ms-color', 'latest', Path('F:/Color-Models/ms-color/b/model/mscolor.blend')),
]:
    bpy.ops.wm.open_mainfile(filepath=str(filename), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    scene.frame_set(0)
    rig = bpy.data.objects['DanRig']
    rig.data.pose_position = 'REST'
    rig.animation_data_clear()
    for obj in scene.objects:
        if obj.type == 'MESH':
            for modifier in obj.modifiers:
                if modifier.type == 'MULTIRES':
                    modifier.levels = 2
                elif modifier.type == 'PARTICLE_SYSTEM':
                    modifier.show_render = modifier.show_viewport = False
    bpy.context.view_layer.update()
    def point(name):
        return rig.matrix_world @ rig.data.bones[name].head_local
    report = {'kind':kind, 'version':version, 'source':str(filename)}
    a, h, m, i, p = [point('CC_Base_L_'+suffix) for suffix in ['Forearm','Hand','Mid1','Index1','Pinky1']]
    report['wristBend'] = math.degrees((h-a).angle(m-h))
    report['palmNormal'] = list((m-h).cross(i-p).normalized())
    report['fingerCurl'] = {}
    for finger in ['Index','Mid','Ring','Pinky']:
        q = [point(f'CC_Base_L_{finger}{j}') for j in [1,2,3]]
        report['fingerCurl'][finger] = math.degrees((q[1]-q[0]).angle(q[2]-q[1]))
    report['bones'] = [{'name':b.name, 'head':list(rig.matrix_world@b.head_local),
                        'tail':list(rig.matrix_world@b.tail_local)} for b in rig.data.bones]
    reports.append(report)
    camera_data = bpy.data.cameras.new('Rig review camera')
    camera = bpy.data.objects.new('Rig review camera', camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera_data.type = 'ORTHO'
    scene.render.engine = 'BLENDER_WORKBENCH'
    scene.display.shading.light = 'STUDIO'
    scene.display.shading.studiolight_rotate_z = .3
    scene.display.shading.color_type = 'SINGLE'
    scene.display.shading.single_color = (.54,.58,.63)
    scene.display.shading.show_shadows = True
    scene.display.shading.show_cavity = True
    scene.display.shading.cavity_type = 'BOTH'
    scene.display.shading.background_type = 'WORLD'
    scene.world.color = (.04,.04,.04)
    scene.render.resolution_x = scene.render.resolution_y = 1000
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.film_transparent = False
    parts = [
        ('body',Vector((0,0,.9)),2.03,Vector((0,-5,1.3))),
        ('hand',(h+m)/2,.29,Vector((0,-1,.25))),
        ('arm',(point('CC_Base_L_Upperarm')+h)/2,.78,Vector((0,-2,.3))),
    ]
    for part, target, scale, direction in parts:
        camera.location = target + direction
        camera.rotation_euler = (target-camera.location).to_track_quat('-Z','Y').to_euler()
        camera_data.ortho_scale = scale
        scene.render.filepath = str(OUT/f'{kind}-{version}-{part}.png')
        bpy.ops.render.render(write_still=True)
    print('SOURCE_REVIEW',kind,version,report['wristBend'],report['fingerCurl'],flush=True)
(OUT/'measurements.json').write_text(json.dumps(reports,indent=2))
