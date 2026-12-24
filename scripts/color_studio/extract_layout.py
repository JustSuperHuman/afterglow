"""Extract lights and color grade from a packed production take."""
import bpy,sys,json,os
from pathlib import Path
who=sys.argv[-1]
base=who.endswith('base')
if base:
    sys.path.insert(0,str(Path(__file__).parent))
    from stage import Stage
    stage=Stage(who[:2].lower()+'-color','exhibit','stage120',1080,54,9/16,False)
s=bpy.context.scene
root=Path(__file__).resolve().parents[2]
out=root/'artifacts/color-refine/review'
def val(v):
    try:
        if isinstance(v,str):return v
        return list(v)
    except:return v
data=dict(objects={},materials={},scene={},world={})
for o in s.objects:
    prop=('location','rotation_euler','scale','hide_render','visible_camera','visible_shadow')
    item={k:val(getattr(o,k)) for k in prop}
    item['type']=o.type
    item['parent']=o.parent.name if o.parent else None
    if o.type=='MESH':
        item.update(vertices=len(o.data.vertices),materials=[m.name for m in o.data.materials if m])
    if o.type=='LIGHT':
        item['light']={k:val(getattr(o.data,k)) for k in ['color','energy','shape','size','size_y','spread','use_shadow'] if hasattr(o.data,k)}
    data['objects'][o.name]=item
for name,ob,fields in [('color',s.view_settings,['exposure','gamma','look','view_transform']),('cycles',s.cycles,['use_animated_seed','max_bounces','diffuse_bounces','use_adaptive_sampling','adaptive_threshold','sample_clamp_indirect','use_denoising'])]:
    data['scene'][name]={f:val(getattr(ob,f)) for f in fields}
def mat(m):
    if not m.node_tree:return {}
    ans={}
    for n in m.node_tree.nodes:
        ans[n.name]={'type':n.type,'inputs':{i.name:val(i.default_value) if not i.is_linked else [':link',i.links[0].from_node.name,i.links[0].from_socket.name] for i in n.inputs if hasattr(i,'default_value')},'range':([n.clamp,n.interpolation_type]+[v.default_value for v in n.inputs[:6]])if n.type=='MAP_RANGE'else None,'props':{k:getattr(n,k) for k in ['subsurface_method','distribution','blend_type','operation'] if hasattr(n,k)}}
    return ans
for m in bpy.data.materials:data['materials'][m.name]=mat(m)
data['world']=mat(s.world)
def values(o):
    return {k:val(getattr(o,k)) for k in o.bl_rna.properties.keys() if isinstance(getattr(o,k),(bool,int,float,str))}
data['extra']={key:values(ob) for key,ob in [('cycles',s.cycles),('render',s.render),('color',s.view_settings),('cam',s.camera.data),('layer',s.view_layers[0].cycles)]}
if not base:
    studio={o for o in s.objects if o.type=='LIGHT' or o.get('cyclorama') or o.name in ('Rubber inlay','Perimeter','Bead')}
    assert len(studio)==11
    for o in studio:
        o.animation_data_clear()
        if o.get('cyclorama'):o.rotation_euler.z=0.
        o.hide_set(False)
    bpy.data.libraries.write(str(out/(who+'-stage.blend')),studio,compress=True)
(out/(who+'-layout.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
print('ok',who,len(data['objects']))
