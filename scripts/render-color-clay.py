"""Clay renders of meshes stored in npz.  blender -b --factory-startup -P scripts/render-color-clay.py -- job.json  (written by review-color-shoulders.py)
job: {res:[w,h], items:[{npz, v:'key', f:'key', color:'key'|null, out:'prefix', views:[{name, az, el, dist, target:[x,y,z], lens}]}]}"""
import bpy, sys, json, math
import numpy as np
from mathutils import Vector

job = json.load(open(sys.argv[sys.argv.index('--') + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'BLENDER_WORKBENCH'
sh = scene.display.shading
sh.light = 'STUDIO'; sh.studio_light = job.get('studio', 'studio.sl'); sh.color_type = 'MATERIAL'
sh.show_cavity = True; sh.cavity_type = 'BOTH'
sh.cavity_ridge_factor = 1.0; sh.cavity_valley_factor = 1.4; sh.curvature_ridge_factor = 1.0; sh.curvature_valley_factor = 1.2
sh.show_shadows = bool(job.get('shadows', False)); sh.show_specular_highlight = True
sh.show_object_outline = False
scene.display.render_aa = '8'
scene.render.resolution_x, scene.render.resolution_y = job.get('res', [800, 800])
w = bpy.data.worlds.new('w'); scene.world = w; w.color = (0.05, 0.055, 0.065)
scene.view_settings.view_transform = 'Standard'
cd = bpy.data.cameras.new('cam'); cam = bpy.data.objects.new('cam', cd); scene.collection.objects.link(cam); scene.camera = cam
mat = bpy.data.materials.new('clay'); mat.diffuse_color = (.62, .55, .50, 1); mat.roughness = .55; mat.metallic = 0
cache = {}
for item in job['items']:
    z = cache.get(item['npz'])
    if z is None: z = cache[item['npz']] = np.load(item['npz'])
    v = z[item.get('v', 'v')].astype(np.float32); f = z[item.get('f', 'f')].astype(np.int32)
    me = bpy.data.meshes.new('m'); me.vertices.add(len(v)); me.vertices.foreach_set('co', v.ravel())
    me.loops.add(f.size); me.polygons.add(len(f))
    me.loops.foreach_set('vertex_index', f.ravel())
    me.polygons.foreach_set('loop_start', np.arange(0, f.size, f.shape[1], dtype=np.int32))
    me.polygons.foreach_set('loop_total', np.full(len(f), f.shape[1], np.int32))
    me.update(calc_edges=True); me.polygons.foreach_set('use_smooth', np.ones(len(f), bool))
    ob = bpy.data.objects.new('o', me); scene.collection.objects.link(ob); me.materials.append(mat)
    if item.get('color'):
        col = z[item['color']].astype(np.float32)
        if col.ndim == 1: col = np.stack([col, col, col], 1)
        col = np.concatenate([col, np.ones((len(col), 1), np.float32)], 1)
        a = me.color_attributes.new('c', 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', col.ravel())
        me.color_attributes.active_color = a
        sh.color_type = 'VERTEX'
    else:
        sh.color_type = 'MATERIAL'
    for view in item['views']:
        tg = Vector(view.get('target', [0, 0, 1.3])); az = math.radians(view.get('az', 0)); el = math.radians(view.get('el', 0)); dist = view.get('dist', 2.7)
        cd.lens = view.get('lens', 70); cd.sensor_fit = 'VERTICAL'; cd.sensor_height = 36
        cam.location = tg + Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el))) * dist
        cam.rotation_euler = (tg - cam.location).to_track_quat('-Z', 'Y').to_euler()
        scene.render.filepath = item['out'] + '-' + view['name'] + '.png'
        bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(ob, do_unlink=True); bpy.data.meshes.remove(me)
print('RENDER DONE', len(job['items']))
