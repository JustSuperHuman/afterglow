import bpy,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
SOURCE=Path(r'C:\Users\james\Downloads\V3_blender4.4Scene\V3_blender4.4Scene\Debbie_Packed_44.blend')
bpy.ops.wm.open_mainfile(filepath=str(SOURCE),load_ui=False)
report={'objects':[],'actions':[],'images':[]}
for o in bpy.data.objects:
 item={'name':o.name,'type':o.type,'hidden':o.hide_render,'viewportHidden':o.hide_get(),'parent':o.parent.name if o.parent else None,'location':list(o.location),'scale':list(o.scale)}
 if o.type=='ARMATURE':
  item['bones']=[{'name':b.name,'parent':b.parent.name if b.parent else None,'deform':b.use_deform,'head':list(o.matrix_world@b.head_local),'tail':list(o.matrix_world@b.tail_local)} for b in o.data.bones]
 if o.type=='MESH': item.update(vertices=len(o.data.vertices),polygons=len(o.data.polygons),materials=[m.name if m else None for m in o.data.materials],modifiers=[{'type':m.type,'name':m.name,'object':m.object.name if m.type=='ARMATURE' and m.object else None} for m in o.modifiers])
 report['objects'].append(item)
report['actions']=[{'name':a.name,'range':list(a.frame_range)} for a in bpy.data.actions]
report['images']=[{'name':i.name,'size':list(i.size),'packed':bool(i.packed_file),'path':i.filepath} for i in bpy.data.images]
(ROOT/'artifacts/debbie-inspection.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps({**report,'objects':[{k:v for k,v in o.items() if k!='bones'}|({'boneCount':len(o['bones']),'deformBones':[b['name'] for b in o['bones'] if b['deform']]} if 'bones' in o else {}) for o in report['objects']],'images':report['images'][:20]},indent=2),flush=True)
