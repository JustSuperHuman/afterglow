"""Textured shoulder/torso review of a Mr. Color source model in seven arm poses (Blender 5.2, EEVEE).

    blender -b --factory-startup --python-exit-code 1 -P scripts/review-color-dan-model.py -- <model.blend> <outdir> [--clay]

Poses are solved in world space by the production rig solver, so any rest pose gives the same arm directions.
"""
import bpy, sys, math, json
from pathlib import Path
from mathutils import Vector, Matrix
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'assets/characters/shared/production-rig/scripts'))
from hugh_rig_cc import Rig

argv = sys.argv[sys.argv.index('--') + 1:]
MODEL, OUT = argv[0], Path(argv[1]).resolve(); CLAY = '--clay' in argv
OUT.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=MODEL, load_ui=False, use_scripts=False)
scene = bpy.context.scene
arm = bpy.data.objects['DanRig']; body = bpy.data.objects['Body']
arm.animation_data_clear(); arm.data.pose_position = 'POSE'
for pb in arm.pose.bones: pb.matrix_basis = Matrix.Identity(4)
for o in scene.objects:
    if o.type == 'MESH':
        for m in o.modifiers:
            if m.type == 'MULTIRES': m.levels = m.render_levels = 2
            if m.type == 'PARTICLE_SYSTEM': m.show_viewport = m.show_render = o.name == 'Body'
if body.data.shape_keys:
    rest = json.loads(body.get('rest_face', '{}'))
    for k in body.data.shape_keys.key_blocks[1:]: k.value = rest.get(k.name, 0.0)
for o in list(scene.objects):
    if o.type in ('LIGHT', 'CAMERA'): bpy.data.objects.remove(o, do_unlink=True)
w = bpy.data.worlds.new('Review world'); scene.world = w; w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = (0.05, 0.055, 0.065, 1)
root = bpy.data.objects.new('LightRoot', None); scene.collection.objects.link(root)
for name, loc, e, sz in (('Key', (-1.4, -2.6, 2.5), 150, 1.6), ('Fill', (2.2, -2.2, 1.3), 40, 3.0), ('Rim', (1.2, 2.4, 2.2), 110, 1.2), ('Rim2', (-1.6, 2.2, 1.6), 70, 1.2)):
    Ld = bpy.data.lights.new(name, 'AREA'); Ld.energy = e; Ld.size = sz
    o = bpy.data.objects.new(name, Ld); scene.collection.objects.link(o); o.parent = root
    o.location = loc; o.rotation_euler = (Vector((0, 0, 1.2)) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
cd = bpy.data.cameras.new('Cam'); cam = bpy.data.objects.new('Cam', cd); scene.collection.objects.link(cam); scene.camera = cam
cd.lens = 70; cd.sensor_fit = 'VERTICAL'; cd.sensor_height = 36
scene.render.engine = 'BLENDER_EEVEE' if 'BLENDER_EEVEE' in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items] else 'BLENDER_EEVEE_NEXT'
scene.eevee.taa_render_samples = 32
scene.view_settings.view_transform = 'Standard'
scene.render.resolution_x = scene.render.resolution_y = 900
if CLAY:
    clay = bpy.data.materials.new('Clay'); clay.use_nodes = True
    bs = clay.node_tree.nodes['Principled BSDF']; bs.inputs['Base Color'].default_value = (.42, .38, .35, 1); bs.inputs['Roughness'].default_value = .5
    for s in body.material_slots:
        if s.material and 'Eyelash' not in s.material.name: s.material = clay
solver = Rig(arm)
POSES = [('down', -80), ('apose', -29), ('tpose', 0), ('raised135', 45), ('overhead', 78), ('forward', 'fwd'), ('cross', 'cross')]
for frame, (pose, ang) in enumerate(POSES, 1):
    p = solver.new_pose()
    for side, sign in (('Left', 1), ('Right', -1)):
        if ang == 'fwd': d = Vector((sign * .2, -1, .05)).normalized(); pole = Vector((0, 0, -1))
        elif ang == 'cross': d = Vector((-sign * .45, -1, -.15)).normalized(); pole = Vector((0, 0, -1))
        else:
            e = math.radians(ang); d = Vector((sign * math.cos(e), 0, math.sin(e))); pole = Vector((0, 1, 0)) if ang < -45 else Vector((0, -1, 0))
        c = 'L' if side == 'Left' else 'R'
        sh = solver.rest[f'CC_Base_{c}_Upperarm'][1]
        p.arm_ik(side, sh + d * (solver.L[side + 'upper'] + solver.L[side + 'fore']) * .97, pole)
        p.hand(side, d, Vector((0, -1, 0)) if isinstance(ang, (int, float)) else Vector((0, 0, -1)))
    solver.key(p, frame)
SEL = [a.split('=', 1)[1].split(',') for a in argv if a.startswith('--poses=')]
for frame, (pose, ang) in enumerate(POSES, 1):
    if SEL and pose not in SEL[0]: continue
    scene.frame_set(frame); bpy.context.view_layer.update()
    tg = Vector((0, 0, 1.33))
    views = [('front', 0, 2.7, .05, tg), ('back', 180, 2.7, .05, tg), ('oblique', 40, 2.7, .15, tg), ('side', 90, 2.7, .05, tg)]
    if '--close' in argv:
        views = [('L-front', 15, .95, .05, Vector((.17, 0, 1.38))), ('L-back', 165, .95, .05, Vector((.17, 0, 1.38))), ('L-side', 80, .95, -.25, Vector((.17, 0, 1.36))),
                 ('R-front', -15, .95, .05, Vector((-.17, 0, 1.38))), ('R-back', 195, .95, .05, Vector((-.17, 0, 1.38))), ('R-side', -80, .95, -.25, Vector((-.17, 0, 1.36)))]
    for view, az, dist, rise, tg in views:
        a = math.radians(az); root.rotation_euler = (0, 0, a)
        cam.location = tg + Vector((math.sin(a), -math.cos(a), 0)) * dist + Vector((0, 0, rise))
        cam.rotation_euler = (tg - cam.location).to_track_quat('-Z', 'Y').to_euler()
        scene.render.filepath = str(OUT / f'{pose}-{view}.png')
        bpy.ops.render.render(write_still=True)
    print('POSE', pose, flush=True)
print('REVIEW DONE')
