"""Repeatable Cycles comparisons of the two material passes.

A proof uses the production stage, cameras tracked to the working skeleton and
unchanged performance captures.  Lighting, lens, seed and sampling are shared by
the before/after pair. No contrast or colour adjustments are applied to frames.
"""
import sys
from pathlib import Path
import argparse
import numpy as np
import bpy

sys.path.insert(0, str(Path(__file__).parent))
from stage import Stage, W, angle, cinv
from sweep import arena, skin_tissue
from thorax_shoot import compose, cuts


def probe(s,settings,points):
    from mathutils import geometry
    from mathutils.bvhtree import BVHTree
    angle(s.cam,*settings)
    bpy.context.view_layer.update()
    ob = s.bo
    deps = bpy.context.evaluated_depsgraph_get()
    posed = ob.evaluated_get(deps)
    bvh = BVHTree.FromObject(ob,deps)
    corners = s.cam.data.view_frame(scene=s.s)
    world = ob.matrix_world.inverted() @ s.cam.matrix_world
    eye = world.translation
    def rest(j):
        return cinv @ (ob.matrix_world @ ob.data.vertices[j].co)*1.e3
    for point in points:
        px,py = map(int,point.split(','))
        u = (px+.5)/s.s.render.resolution_x
        v = 1.-(py+.5)/s.s.render.resolution_y
        ray = corners[2].lerp(corners[1],u).lerp(corners[3].lerp(corners[0],u),v)
        pt,_,face,_ = bvh.ray_cast(eye,(world@ray-eye).normalized())
        if pt is None:continue
        f = posed.data.polygons[face]
        tri = list(f.vertices)
        indices = np.array(f.loop_indices)
        pos = [posed.data.vertices[j].co for j in tri]
        xy = np.array([posed.data.uv_layers.active.data[j].uv for j in indices])
        coords = geometry.barycentric_transform(pt,*pos,*[rest(j) for j in tri])
        w = geometry.barycentric_transform(pt,*pos,*np.eye(3).tolist())
        uv = np.asarray(w) @ xy
        shading = np.asarray(w) @ np.array([posed.data.corner_normals[j].vector for j in indices])
        shading /= np.linalg.norm(shading)
        geometric = np.asarray(f.normal)
        glancing = np.degrees(np.arccos(np.clip(shading @ geometric,-1.,1.)))
        print('PROBE',point,f.material_index,np.round(coords,1).tolist(),
              np.round(np.array([uv[0]%1.,(1.-uv[1])%1.])*4096,2).tolist(),
              'face',face,'N',np.round(shading,4).tolist(),
              'Ng',np.round(geometric,4).tolist(),'degrees',round(glancing,2),flush=True)


def render(o):
    female = o.who == 'ms-color'
    tag = o.tag or ('exhibit' if female else 'scapula21')
    clip = o.clip or ('stage120' if female else 'formMr7')
    assert o.out.startswith('skinAstra') and '/' not in o.out and '\\' not in o.out
    out = W / o.out / o.who / o.mode
    args = o.who, tag, clip, o.width, o.samples, 1080/840, not o.cpu
    if o.shading:
        from astraskin_shading import make_stage,audit_begin,temporary_surface,audit_pose
        s = make_stage(args,o.shading)
        groups = audit_begin(s,o.shading,out)
    else:
        s = Stage(*args)
    arena(s, 'slate' if female else 'amber')
    skin_tissue(s)
    if o.mode != 'lit':
        for m in bpy.data.materials:
            if not any(x in m.name for x in ('MrColor Head', 'MrColor Body', 'MrColor Arm', 'MrColor Leg')):
                continue
            t = m.node_tree
            bsdf = next(n for n in t.nodes if n.type == 'BSDF_PRINCIPLED')
            if o.mode == 'smooth':
                # Cycles' interpolated shading normals, before the material.
                geom = t.nodes.new('ShaderNodeNewGeometry')
                value = t.nodes.new('ShaderNodeVectorMath')
                value.operation = 'ADD'
                value.inputs[1].default_value = (1.,1.,1.)
                t.links.new(geom.outputs['Normal'], value.inputs[0])
                emit = t.nodes.new('ShaderNodeEmission')
                t.links.new(value.outputs[0],emit.inputs['Color'])
                emit.inputs['Strength'].default_value = 1.6
                output = next(n for n in t.nodes if n.type=='OUTPUT_MATERIAL')
                t.links.new(emit.outputs[0],output.inputs[0])
            elif o.mode == 'matte':
                diffuse = t.nodes.new('ShaderNodeBsdfDiffuse')
                diffuse.inputs[0].default_value = (.52,.38,.27,1.)
                output = next(n for n in t.nodes if n.type=='OUTPUT_MATERIAL')
                t.links.new(diffuse.outputs[0],output.inputs[0])
            elif o.mode == 'albedo':
                emit = t.nodes.new('ShaderNodeEmission')
                t.links.new(bsdf.inputs['Base Color'].links[0].from_socket, emit.inputs['Color'])
                emit.inputs['Strength'].default_value = 3.01 if female else 3.45
                output = next(n for n in t.nodes if n.type == 'OUTPUT_MATERIAL')
                t.links.new(emit.outputs[0], output.inputs[0])
            else:
                if o.mode in ('plain', 'noNormal'):
                    for link in list(bsdf.inputs['Normal'].links):
                        t.links.remove(link)
                if o.mode in ('plain', 'noColor'):
                    for key in ('Base Color', 'Roughness'):
                        for link in list(bsdf.inputs[key].links):
                            t.links.remove(link)
                    shade = (.232,.085,.039,1.) if female else (.614,.318,.197,1.)
                    bsdf.inputs['Base Color'].default_value = shade
                    bsdf.inputs['Roughness'].default_value = .54
    # slug, frame, centre landmark(s), offset, angle, elevation, horizontal span
    press = 'arnold' if female else 'press'
    lift = 'wide' if female else 'curl'
    views = {
        'torso': (press,58,'Spine1',(0,-.074,-.045),17,2,.725),
        'oblique': (lift,23,'Spine1',(0,-.065,-.087),-55,5,.602),
        'waist': ('lunge',0,'Hips',(0,-.079,.122),5,3,.514),
        'spine': ('lunge',0,'Spine1',(0,.088,-.059),-164,8,.626),
        'back': (press,0,'Spine2',(0,.071,-.031),149,6,.789),
        'leftArm': (lift,0,'LeftForeArm',(0,0,-.069),116,8,.573),
        'rightArm': (lift,0,'RightForeArm',(0,0,-.069),-116,8,.573),
        'elbow': ('lunge',0,'LeftForeArm',(0,0,0),134,6,.406),
        'innerArm': (lift,42,'LeftForeArm',(0,-.059,.032),33,18,.536),
        'hand': (lift,1,'RightHandMiddle1',(0,0,0),-76,15,.297),
        'wrist': ('lunge',0,'LeftHand',(0,0,0),75,6,.326),
        'backhand': (press,0,'LeftHand',(0,0,0),143,6,.313),
        'legs': (lift,0,'RightLeg LeftLeg',(0,0,.069),12,5,.837),
        'hamstring': (lift,0,'RightLeg LeftLeg',(0,0,.078),168,5,.881),
        'split': ('lunge',58,'LeftLeg RightLeg',(0,0,.051),-59,6,1.03),
        'knees': ('squat',57,'LeftLeg RightLeg',(0,-.048,.056),12,8,.904),
        'knee': ('squat',55,'LeftLeg',(0,0,.031),56,14,.429),
        'calf': (lift,0,'LeftLeg LeftFoot',(0,0,0),133,6,.631),
        'shin': ('squat',54,'LeftLeg LeftFoot',(0,0,0),42,9,.619),
        'feet': (lift,0,'RightFoot LeftFoot',(0,-.059,0),22,26,.614),
        'heel': ('lunge',55,'RightFoot',(0,-.039,0),145,17,.38),
        'collar': (lift,0,'Neck',(0,0,-.036),-18,11,.52),
        'deltoid': (lift,0,'LeftArm',(0,0,-.037),69,4,.444),
        'hem': (lift,0,'LeftUpLeg',(.010,-.048,-.122),14,6,.342),
        'hemRear': (lift,0,'RightUpLeg',(-.010,.051,-.114),-151,6,.399),
        'handGrip': (lift,0,'LeftHandMiddle1',(0,0,0),105,29,.243),
        'toe': ('lunge',58,'LeftToeBase',(0,-.035,.007),-3,22,.214),
        'forearm': (lift,0,'RightForeArm RightHand',(0,0,0),-109,16,.344),
        'upperLeg': (lift,0,'LeftUpLeg LeftLeg',(0,0,-.016),73,4,.406),
        'olecranon': (lift,33,'LeftForeArm',(0,0,.022),146,6,.304),
        'trap': (press,0,'LeftArm',(0,0,.011),144,10,.42),
        'palm': ('lunge',53,'LeftHandMiddle1',(0,0,0),-173,-10,.217),
        'metacarpal': (lift,0,'LeftHandMiddle1',(0,0,.015),73,4,.22),
        'knuckles': (lift,0,'LeftHandMiddle1',(0,0,.019),170 if female else 82,-10 if female else 12,.274),
        'grasp': ('lunge',0,'LeftHandMiddle1',(0,0,.014),82,13,.231),
        'underjaw': (lift,0,'Neck',(0,-.022,-.011),-43,-10,.375),
        'nape': (lift,0,'Neck',(0,.015,-.041),139,9,.393),
        'throat': ('lunge',12,'Neck',(0,-.018,-.025),27,-6,.398),
        'neckMacro': ('lunge',12,'Neck',(.056,-.021,.017),27,-6,.176),
        'neckRight': ('lunge',12,'Neck',(-.056,-.021,.017),-27,-6,.176),
        'neckWide': ('wide',0,'Neck',(.054,-.021,.017),25,9,.220),
        'neckPress': ('press',52,'Neck',(.056,-.021,.017),27,-1,.228),
        'neckArnold': ('arnold',77,'Neck',(.056,-.021,.017),27,6,.225),
        'neckFlex': ('lunge',58,'Neck',(.056,-.021,.017),29,-4,.213),
        'strap': ('lunge',12,'Neck',(.096,-.011,-.053),27,-6,.193),
        'strapTop': ('lunge',12,'Neck',(.087,.016,-.012),46,34,.247),
        'strapOther': ('lunge',12,'Neck',(-.087,.016,-.012),-46,34,.247),
        'strapFront': ('wide',0,'Neck',(.095,-.020,-.025),17,8,.230),
        'strapSide': ('press',52,'Neck',(.087,-.019,-.021),26,18,.247),
        'toeFan': (lift,0,'RightToeBase',(0,-.026,.009),-24,27,.191),
    }
    for view in o.views:
        if view.startswith('cut'):
            i, frame = map(int, view[3:].split('_'))
            s.pose(cuts[i][0], frame)
            settings = compose(s, i, frame, 120)
        else:
            slug, frame, target, offset, az, elev, width = views[view]
            s.pose(slug, frame)
            mid = np.mean([s.point(key) for key in target.split()], axis=0)
            settings = tuple(mid + offset), az, elev, width, 101
        s.expression(.061,.06,.13,.074)
        if o.shading:
            bpy.context.view_layer.update()
            with temporary_surface(s,o.shading,groups) as mesh:
                audit_pose(mesh,o.shading,groups,out,view)
                if not o.audit_only:
                    s.take(out/(view+'.png'),settings)
        elif o.points:
            probe(s,settings,o.points)
        else:
            s.take(out/(view + '.png'), settings)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('who', choices=['mr-color','ms-color'])
    p.add_argument('views', nargs='+')
    p.add_argument('--tag')
    p.add_argument('--clip')
    p.add_argument('--mode', default='lit', choices=['lit','albedo','noNormal','noColor','plain','smooth','matte'])
    p.add_argument('--width', type=int, default=768)
    p.add_argument('--samples', type=int, default=12)
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--points',nargs='+')
    p.add_argument('--shading',choices=('source','merge','loops','nodes'))
    p.add_argument('--audit-only',action='store_true')
    render(p.parse_args(sys.argv[sys.argv.index('--')+1:]))
