"""Keep shading continuous on coincident glTF fan splits after deformation.

Blender-only final modifier for the Color body. Existing UVs, corner and
vertex order, all custom data and authored hard edges remain in place.
"""
import bpy
import numpy as np


def loops(data, name, dtype, n=1):
    out = np.empty(len(data)*n,dtype=dtype)
    data.foreach_get(name,out)
    return out.reshape(len(data),n) if n>1 else out


def unit(n):
    return n/np.maximum(np.linalg.norm(n,axis=-1,keepdims=True),1.e-8)


def degrees(a,b):
    chord = np.linalg.norm(a-b,axis=-1)
    return np.degrees(2*np.arcsin(np.clip(chord/2.,0.,1.)))


def split_groups(mesh):
    """Find splits in the bind mesh once, preserving genuine hard edges."""
    p = loops(mesh.vertices,'co','f',3)
    v = loops(mesh.loops,'vertex_index','i')
    mat = loops(mesh.polygons,'material_index','i').repeat(3)
    candidate = np.flatnonzero((mat>=1)&(mat<=3))
    vert,first = np.unique(v[candidate],return_index=True)
    _,group,count = np.unique(p[vert],axis=0,return_inverse=True,return_counts=True)
    split = count[group.reshape(-1)]>1
    reps = candidate[first[split]]
    vert = vert[split]
    _,base,group = np.unique(p[vert],axis=0,return_index=True,return_inverse=True)
    group = group.reshape(-1)
    normals = loops(mesh.corner_normals,'vector','f',3)[reps]
    # The raw file's matched normals may differ slightly in Blender's packed
    # representation. Ignore any group whose artist normals differ materially.
    compatible = np.ones(len(base),bool)
    compatible[group[degrees(normals,normals[base[group]])>.45]]=False
    reps = reps[compatible[group]]
    vert = v[reps]
    _,base,group = np.unique(p[vert],axis=0,return_index=True,return_inverse=True)
    group = group.reshape(-1)
    lookup = np.full(len(p),-1,'i')
    lookup[vert] = group
    corners = np.flatnonzero(lookup[v]>=0)
    target = lookup[v[corners]]
    # Per-corner angular weights prevent a skinny triangle's split point from
    # overpowering the broader, continuous side of the surface.
    tri = v.reshape(-1,3)[corners//3]
    j = corners%3
    k = np.arange(len(j))
    q = p[tri[k,j]]
    u = unit(p[tri[k,(j+1)%3]]-q)
    w = unit(p[tri[k,(j+2)%3]]-q)
    area = np.arccos(np.einsum('ij,ij->i',u,w).clip(-1.,1.))
    return dict(corners=corners,target=target,weight=area,reps=reps,
                group=group,base=base,p=p[vert]*1000)


def install(ob):
    """Call once after the last armature modifier on a freshly imported body."""
    mesh = ob.data
    if ob.modifiers.get('Continuous skin normals'):
        return
    groups = split_groups(mesh)
    if not len(groups['corners']):
        return
    indices = groups['corners']
    identifiers = np.zeros(len(mesh.loops),'i')
    identifiers[indices] = 1 + groups['target']
    angular_weights = np.zeros(len(mesh.loops),'f')
    angular_weights[indices] = groups['weight']
    for name,kind,values in (('color_fan_id','INT',identifiers),('color_fan_angle','FLOAT',angular_weights)):
        assert name not in mesh.attributes
        attr = mesh.attributes.new(name=name,type=kind,domain='CORNER')
        attr.data.foreach_set('value',values)
    tree = bpy.data.node_groups.new('Continuous skin normals','GeometryNodeTree')
    tree.interface.new_socket(name='Geometry',in_out='INPUT',socket_type='NodeSocketGeometry')
    tree.interface.new_socket(name='Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry')

    def node(kind,x,y,**options):
        n = tree.nodes.new(kind)
        n.location = (x,y)
        for key,value in options.items():
            setattr(n,key,value)
        return n

    link = tree.links.new
    root = node('NodeGroupInput',-141,390)
    output = node('NodeGroupOutput',364,355)
    n = node('GeometryNodeInputNormal',-1100,35)
    support = node('GeometryNodeInputNamedAttribute',-1110,-155,data_type='FLOAT')
    support.inputs['Name'].default_value = 'color_fan_angle'
    ids = node('GeometryNodeInputNamedAttribute',-894,-302,data_type='INT')
    ids.inputs['Name'].default_value = 'color_fan_id'
    scale = node('ShaderNodeVectorMath',-859,32,operation='SCALE')
    link(n.outputs['Normal'],scale.inputs[0])
    link(support.outputs['Attribute'],scale.inputs['Scale'])
    accum = node('GeometryNodeAccumulateField',-613,50,data_type='FLOAT_VECTOR',domain='CORNER')
    link(scale.outputs[0],accum.inputs['Value'])
    link(ids.outputs['Attribute'],accum.inputs['Group ID'])
    common = node('ShaderNodeVectorMath',-391,19,operation='NORMALIZE')
    link(accum.outputs['Total'],common.inputs[0])
    select = node('GeometryNodeSwitch',-162,65,input_type='VECTOR')
    link(ids.outputs['Attribute'],select.inputs['Switch'])
    link(n.outputs['Normal'],select.inputs['False'])
    link(common.outputs[0],select.inputs['True'])
    smooth = node('GeometryNodeSetMeshNormal',70,354,mode='FREE',domain='CORNER')
    link(root.outputs[0],smooth.inputs['Mesh'])
    link(select.outputs[0],smooth.inputs['Custom Normal'])
    link(smooth.outputs[0],output.inputs[0])
    mod = ob.modifiers.new('Continuous skin normals','NODES')
    mod.node_group = tree
    return mod
