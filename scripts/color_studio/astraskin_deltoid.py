"""CPU-only inspection of the visible shoulder lines in the release shot."""
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import geometry
from mathutils.bvhtree import BVHTree

sys.path.insert(0,str(Path(__file__).parent))
from arm_camera import Stage, arena, skin_tissue, lens, express, programs, angle, cinv, W
from astraskin_weld import loops


def get_rows(s,settings,box):
    angle(s.cam,*settings)
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    ob = s.bo
    mesh = ob.evaluated_get(deps).data
    tree = BVHTree.FromObject(ob,deps)
    frame = s.cam.data.view_frame(scene=s.s)
    world = ob.matrix_world.inverted() @ s.cam.matrix_world
    eye = world.translation
    source = loops(ob.data.vertices,'co','f',3).astype(float)
    posed = loops(mesh.vertices,'co','f',3).astype(float)
    triangles = loops(mesh.loops,'vertex_index','i').reshape(-1,3)
    ng = loops(mesh.polygons,'normal','f',3)
    attr = loops(mesh.polygons,'material_index','i')
    cn = loops(mesh.corner_normals,'vector','f',3).reshape(-1,3,3)
    uv = loops(mesh.uv_layers.active.data,'uv','f',2).reshape(-1,3,2)
    uv[:,:,1] = 1.-uv[:,:,1]
    t = np.array(cinv @ ob.matrix_world)
    def local(v):
        return (v@t[:3,:3].T+t[:3,3])*1000.
    def measure(left,top,width,height):
        corner = np.zeros((height,width,3))
        fid = np.full((height,width),-1,'i')
        depth = np.zeros((height,width),'f')
        for x in range(width):
            u = (x+left+.5)/s.s.render.resolution_x
            bottom = frame[2].lerp(frame[1],u)
            upper = frame[3].lerp(frame[0],u)
            for y in range(height):
                v = 1.-(y+top+.5)/s.s.render.resolution_y
                ray = (world @ bottom.lerp(upper,v)-eye).normalized()
                pt,_,face,d = tree.ray_cast(eye,ray)
                if pt is None:continue
                corner[y,x] = pt
                fid[y,x] = face
                depth[y,x] = d
        tri = posed[triangles[fid]]
        w0,w1,w2 = tri.transpose(2,0,1,3)
        a,b,c = w1-w0,w2-w0,corner-w0
        def dot(u,v):
            return np.sum(u*v,axis=-1)
        aa,ab,bb,ac,bc = dot(a,a),dot(a,b),dot(b,b),dot(a,c),dot(b,c)
        den = np.maximum(aa*bb-ab*ab,1.e-20)
        u,v = (bb*ac-ab*bc)/den,(aa*bc-ab*ac)/den
        coeff = np.stack((1.-u-v,u,v),axis=-1)
        def blend(data):
            return np.einsum('ijk,ijkl->ijl',coeff,data)
        def direction(x):
            n = x@t[:3,:3].T
            return n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1.e-15)
        return dict(face=fid, depth=depth, rest=local(blend(source[triangles[fid]])),
                    posed=local(corner), vertex=triangles[fid], normal=direction(blend(cn[fid])),
                    geometry=direction(ng[fid]), material=attr[fid], uv=blend(uv[fid]),
                    weights=coeff)
    result = [measure(*chunk) for chunk in box]
    return {name:np.stack([d[name] for d in result]) for name in result[0]}


def inspect():
    who = 'ms-color'
    s = Stage(who,'contour19','staged19',1080,8,1080/840,False,join_seams=True)
    assert s.s.cycles.device=='CPU'
    arena(s,'slate')
    skin_tissue(s)
    slug = 'release'
    move = next((m for m in programs[who] if m.slug==slug),programs[who][0])
    n = len(s.load(slug)['mat'])
    s.pose(slug,90)
    express(s,move,0,90,n)
    settings = lens(s,7,90/(n-1))
    boxes = [[329,70,168,173],[612,70,168,173]]
    values = get_rows(s,settings,boxes)
    folder = W/'skinAstraCheck'
    np.savez_compressed(folder/'deltoid19.npz',box=boxes,**values)
    for j in range(2):
        i = 416 if j==0 else 699
        t = (j,155-70,i-boxes[j][0])
        print('POSE',i,155,values['rest'][t].round(2),values['material'][t],values['face'][t],flush=True)
    if '--proof' not in sys.argv:return
    r = s.s.render
    r.use_border = True
    r.use_crop_to_border = True
    r.border_min_x = 328./1080
    r.border_max_x = 781./1080
    r.border_min_y = 1.-244./840.
    r.border_max_y = 1.-69./840.
    s.s.cycles.denoising_use_gpu = False
    for mode in ('full','plain'):
        if mode=='plain':
            for material in bpy.data.materials:
                if not material.use_nodes:continue
                tree = material.node_tree
                bsdf = next((n for n in tree.nodes if n.type=='BSDF_PRINCIPLED'),None)
                if bsdf is None:continue
                for key in ('Normal','Base Color','Roughness','Subsurface Weight'):
                    for link in list(bsdf.inputs[key].links):
                        tree.links.remove(link)
                bsdf.inputs['Base Color'].default_value = (.232,.085,.039,1.)
                bsdf.inputs['Roughness'].default_value = .54
                bsdf.inputs['Subsurface Weight'].default_value = 0.
        s.take(folder/f'deltoid19-{mode}.png',settings)


if __name__=='__main__':
    inspect()
