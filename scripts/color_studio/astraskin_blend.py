"""Round-trip and time the live normals modifier on temporary editable rigs."""
from pathlib import Path
import json
import sys
import time

import bpy
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from stage import Stage,W
from astraskin_shading import describe,digest
from astraskin_weld import split_groups,install,loops,degrees


def evaluated(body):
    return body.evaluated_get(bpy.context.evaluated_depsgraph_get()).data


def get_objects():
    body = bpy.data.objects['Body']
    rig = next(o for o in bpy.data.objects if o.type=='ARMATURE')
    return body,rig


def drivers(body,rig):
    result = []
    for ob in (body.data.shape_keys,rig):
        rows = ob.animation_data.drivers
        assert all(f.driver.is_valid and f.driver.is_simple_expression for f in rows)
        result.append(len(rows))
    return result


def exercise(body,rig,actor):
    s = Stage.__new__(Stage)
    s.rig = rig
    s.bo = body
    s.cache = {}
    s.work = None
    s.keys = body.data.shape_keys.key_blocks
    s.folder = W/'perform'/('stage120' if actor=='ms-color' else 'formMr7')/actor
    s.props = {}
    current = body.modifiers['Continuous skin normals']
    # Avoid counting load, per-frame scene setup or first-time prop import.
    slugs = ['wide' if actor=='ms-color' else 'curl','lunge',
             'arnold' if actor=='ms-color' else 'press','squat']
    for slug in slugs:s.load(slug)
    groups = split_groups(body.data)
    outside = np.ones(len(body.data.loops),bool)
    outside[groups['corners']] = False
    sample = groups['reps']
    reference = groups['base'][groups['group']]
    t = {False:[],True:[]}
    worst = {False:[],True:[]}
    untouched = []
    for j in range(14):
        slug = slugs[j%4]
        frame = (j*13+2)%115
        checks = {}
        normals = {}
        for active in ([False,True] if j%2==0 else [True,False]):
            current.show_viewport = active
            bpy.context.view_layer.update()
            start = time.monotonic()
            s.pose(slug,frame)
            mesh = evaluated(body)
            n = loops(mesh.corner_normals,'vector','f',3)
            duration = time.monotonic()-start
            assert np.isfinite(n).all()
            assert np.abs(np.linalg.norm(n[sample],axis=1)-1.).max()<.001
            if j>=2:t[active].append(duration)
            checks[active] = digest(loops(mesh.vertices,'co','f',3))
            normals[active] = n
            worst[active].append(float(degrees(n[sample],n[sample[reference]]).max()))
        assert checks[True]==checks[False],('deformed coordinates',slug,frame)
        difference = np.abs(normals[False]-normals[True])[outside]
        untouched.append(float(difference.max()))
        print('TIMING',slug,frame,float(worst[True][-1]),untouched[-1],flush=True)
    assert max(untouched)<.0001 and max(worst[True])<.001
    return dict(frames=14,actorsRig=drivers(body,rig),
                milliseconds={str(k):(np.array(v)*1000).round(1).tolist() for k,v in t.items()},
                medianMs={str(k):round(float(np.median(v))*1000,2) for k,v in t.items()},
                maxOutsideDifference=max(untouched),
                maxAngularGap={str(k):max(v) for k,v in worst.items()})


def check(actor):
    assert actor in ('mr-color','ms-color')
    path = W/'skinAstraBest'/(actor+'.blend')
    out = W/'skinAstraPersist'
    out.mkdir(exist_ok=True)
    copy = out/(actor+'.blend')
    assert path.resolve()!=copy.resolve()
    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
    body,rig = get_objects()
    data = dict(rest=describe(evaluated(body)),base=describe(body.data),
                drivers=drivers(body,rig),sourceMiB=path.stat().st_size/2**20)
    start = time.monotonic()
    install(body)
    bpy.context.view_layer.update()
    data['installSeconds'] = time.monotonic()-start
    mesh = evaluated(body)
    assert describe(mesh)==data['rest']
    assert describe(body.data)==data['base']
    assert drivers(body,rig)==data['drivers']
    data['restNormals'] = digest(loops(mesh.corner_normals,'vector','f',3))
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(copy),compress=True)
    bpy.ops.wm.open_mainfile(filepath=str(copy),load_ui=False,use_scripts=False)
    body,rig = get_objects()
    mesh = evaluated(body)
    assert describe(mesh)==data['rest']
    assert describe(body.data)==data['base']
    assert drivers(body,rig)==data['drivers']
    assert body.modifiers[-1].type=='NODES'
    assert digest(loops(mesh.corner_normals,'vector','f',3))==data['restNormals']
    data['modifiedMiB'] = copy.stat().st_size/2**20
    data['benchmark'] = exercise(body,rig,actor)
    (out/(actor+'.json')).write_text(json.dumps(data,indent=2))
    print('TIMING verified',actor,data['benchmark']['medianMs'],flush=True)


if __name__=='__main__':
    check(sys.argv[-1])
