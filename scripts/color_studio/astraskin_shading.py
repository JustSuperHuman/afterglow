"""Audit the studio treatment of duplicated glTF fan vertices during poses.

Only render-time data are touched. The optional proxy keeps original vertex,
polygon, UV, and material order and copies the already evaluated skin. It
shares normals only across compatible, co-located body fan splits.
"""
from contextlib import contextmanager
from hashlib import sha256
import json
import time

import bpy
import numpy as np

import stage
from stage import W
from astraskin_weld import loops, degrees, unit, split_groups, install


def make_stage(args,variant):
    result = stage.Stage(*args,join_seams=variant=='merge')
    if variant=='nodes':
        start = time.monotonic()
        install(result.bo)
        bpy.context.view_layer.update()
        print('SHADE modifier load',round(time.monotonic()-start,3),flush=True)
    return result


def digest(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def describe(mesh):
    p = loops(mesh.vertices,'co','f',3)
    v = loops(mesh.loops,'vertex_index','i')
    return dict(vertices=len(p),loops=len(v),triangles=len(mesh.polygons),
                vertexOrder=digest(v),positions=digest(p),cornerPositions=digest(p[v]),
                cornerUV=digest(loops(mesh.uv_layers.active.data,'uv','f',2)),
                materials=digest(loops(mesh.polygons,'material_index','i')))


def correct_copy(mesh,grouping):
    v = loops(mesh.loops,'vertex_index','i')
    p = loops(mesh.vertices,'co','f',3)
    normals = loops(mesh.corner_normals,'vector','f',3)
    corners,target,w,reps,group,base = (grouping[k] for k in ('corners','target','weight','reps','group','base'))
    pos = p[v[reps]]
    safe = np.ones(len(base),bool)
    safe[group[np.linalg.norm(pos-pos[base[group]],axis=1)>2.e-6]]=False
    accum = np.column_stack([np.bincount(target,normals[corners,j]*w) for j in range(3)])
    common = unit(accum)
    safe[np.linalg.norm(accum,axis=1)<1.e-5] = False
    write = safe[target]
    normals[corners[write]] = common[target[write]]
    mesh.normals_split_custom_set(normals)
    mesh.update()


@contextmanager
def temporary_surface(s,variant,grouping):
    deps = bpy.context.evaluated_depsgraph_get()
    original = s.bo
    model = original.evaluated_get(deps)
    if variant!='loops':
        yield model.data
        return
    start = time.monotonic()
    mesh = bpy.data.meshes.new_from_object(model,preserve_all_data_layers=True,depsgraph=deps)
    correct_copy(mesh,grouping)
    substitute = bpy.data.objects.new('Pose shading proof',mesh)
    substitute.matrix_world = model.matrix_world.copy()
    s.s.collection.objects.link(substitute)
    original.hide_render=True
    bpy.context.view_layer.update()
    print('SHADE snapshot duration',round(time.monotonic()-start,4),flush=True)
    try:
        yield mesh
    finally:
        original.hide_render=False
        bpy.data.objects.remove(substitute,do_unlink=True)
        bpy.data.meshes.remove(mesh)
        bpy.context.view_layer.update()


def audit_begin(s,variant,out):
    mesh = s.bo.data
    start = describe(mesh)
    dqs = loops(mesh.attributes['_DQS'].data,'value','f')
    v = loops(mesh.loops,'vertex_index','i')
    start['cornerDQS'] = digest(dqs[v])
    start['keys'] = len(s.keys)
    print('SHADE',variant,'before pose',start['vertices'],'vertices',
          start['triangles'],'faces',start['keys'],'keys',flush=True)
    grouping_file = W/'skinAstraCheck'/f'{s.who}-{s.tag}-fans.npz'
    grouping_file.parent.mkdir(exist_ok=True,parents=True)
    if variant=='source' or (not grouping_file.exists() and variant!='merge'):
        grouping = split_groups(mesh)
        np.savez(grouping_file,**grouping)
    else:
        grouping = dict(np.load(grouping_file,allow_pickle=False))
    # Property of the source body object rather than its material. The bind
    # shape is stored in centimetres with a translated local origin here.
    transform = np.array(s.bo.matrix_world)
    grouping['p'] = grouping['p'] @ transform[:3,:3].T + transform[:3,3]*1000.
    out.mkdir(exist_ok=True,parents=True)
    (out/'rest.json').write_text(json.dumps(start,indent=2))
    return grouping


def audit_pose(mesh,variant,grouping,out,view):
    data = describe(mesh)
    reps,group,base,p = (grouping[k] for k in ('reps','group','base','p'))
    n = loops(mesh.corner_normals,'vector','f',3)[reps]
    angles = degrees(n,n[base[group]])
    sample = np.arange(len(reps))!=base[group]
    # Rest axes are Blender x, -z, y here.
    x,mz,y = p.T
    for name,region in {
        'body':np.ones(len(x),bool),
        'left hand':(x>772.),
        'dorsal crease':(x>823.)&(x<848.)&(y>1476.)&(mz>2.)&(mz<78.),
        'right elbow':(x<-385.)&(x>-577.)&(y>1370.),
        'left elbow':(x>385.)&(x<577.)&(y>1370.),
        'knees':(y>397.)&(y<620.),
        'shoulders':(np.abs(x)>166.)&(np.abs(x)<340.)&(y>1300.),
    }.items():
        a = angles[sample&region]
        if not len(a):continue
        data[name] = dict(samples=len(a),over5=int((a>5.).sum()),
                          degrees=np.percentile(a,[50,95,99,100]).round(4).tolist())
    print('SHADE',variant,view,{k:data[k] for k in ('body','dorsal crease','right elbow') if k in data},flush=True)
    (out/(view+'.json')).write_text(json.dumps(data,indent=2))
