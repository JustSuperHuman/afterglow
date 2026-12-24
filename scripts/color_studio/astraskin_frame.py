"""Read-only comparison of GLB tangents with Blender's OpenGL UV frame."""
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from color_glb import Glb

root = Path(__file__).resolve().parents[2] / 'artifacts/color-refine'


def loops(data, name, dtype, n=1):
    out = np.empty(len(data)*n,dtype=dtype)
    data.foreach_get(name,out)
    return out.reshape(len(data),n) if n>1 else out


def report(tag,who):
    path = root/tag/(who+'.glb')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    ob = bpy.data.objects['Body']
    mesh = ob.data
    mesh.calc_tangents()
    sign = loops(mesh.loops,'bitangent_sign','f')
    tex = loops(mesh.uv_layers.active.data,'uv','f',2)
    indices = np.repeat(loops(mesh.polygons, 'material_index', 'i'),3)
    glb = Glb(path)
    for j in range(5):
        pr = next(p for m in glb.gltf['meshes'] for p in m['primitives'] if p['material']==j)
        tri = glb.accessor(pr['indices']).ravel()
        uv = glb.accessor(pr['attributes']['TEXCOORD_0'])[tri].copy()
        uv[:,1] = 1.-uv[:,1]
        w = glb.accessor(pr['attributes']['TANGENT'])[tri,3]
        # Face order is guaranteed by verified texcoords here, not assumed.
        sel = indices==j
        if sel.sum()!=len(w):
            print('FRAME',j,'size mismatch',sel.sum(),len(w))
            continue
        uv_ok = (np.abs(tex[sel]-uv).max(1)<1.e-5)
        same = sign[sel]*w > 0
        print('FRAME',who,j,'corners',len(w),'same UV',uv_ok.sum(),'same W',(same&uv_ok).sum(),
              'opposite W',((~same)&uv_ok).sum(),flush=True)


if __name__ == '__main__':
    report(*sys.argv[sys.argv.index('--')+1:])
