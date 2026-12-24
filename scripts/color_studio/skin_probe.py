"""Map selected proof pixels back to the original skin coordinates and UVs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent))
from thorax_shoot import *
from mathutils import geometry
from mathutils.bvhtree import BVHTree

regions=[(7,60,[(394,252),(398,271),(404,277),(410,292),(413,295),(421,311),(389,295),(410,305),
              (382,485),(364,469),(417,487),(356,535),(414,544),(374,591),(410,576),(467,584),(494,605),(540,617)]),
         (0,0,[(320,467),(300,471),(380,475),(400,484),(431,478),(427,515),(410,543),(367,520)]),
         (1,60,[(576,401),(577,428),(579,443),(599,423),(607,405),(642,426),(533,438),(545,408)])]

stage=Stage('mr-color',sys.argv[-2],sys.argv[-1],1080,28,1080/840,False)
for c,k,pts in regions:
    slug=cuts[c][0]
    stage.pose(slug,k)
    angle(stage.cam,*compose(stage,c,k,120))
    bpy.context.view_layer.update()
    ob=stage.bo
    deps=bpy.context.evaluated_depsgraph_get()
    obj=ob.evaluated_get(deps)
    bvh=BVHTree.FromObject(ob,deps)
    corners=stage.cam.data.view_frame(scene=stage.s)
    world=ob.matrix_world.inverted()@stage.cam.matrix_world
    eye=world.translation
    def pos(v):return cinv@(ob.matrix_world@ob.data.vertices[v].co)*1.e3
    print('CAM',c,k,flush=True)
    for x,y in pts:
        u=(x+.5)/1080
        v=1.-(y+.5)/840
        d=corners[2].lerp(corners[1],u).lerp(corners[3].lerp(corners[0],u),v)
        pt,n,i,dist=bvh.ray_cast(eye,(world@d-eye).normalized())
        if pt is None:continue
        face=obj.data.polygons[i]
        tri=list(face.vertices)
        rest=geometry.barycentric_transform(pt,*[obj.data.vertices[j].co for j in tri],*[pos(j)for j in tri])
        mat=ob.data.materials[face.material_index].name
        print('PROBE',x,y,mat,np.round(rest,2).tolist(),flush=True)
