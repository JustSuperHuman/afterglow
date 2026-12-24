"""Reload the animated scene and compare keyframes, dynamic props, optics, helpers and drivers."""
from pathlib import Path
import sys
import bpy,numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from timeline import takes,view,conv,cinv,W,ignore,N
s=bpy.context.scene
who=s['Performer']
cap=s['Motion_take']
base=W/'perform'/cap/who
body=bpy.data.objects['Body']
rig=next(o for o in s.objects if o.type=='ARMATURE')
cam=s.camera
release=s.frame_end==22*N
clips={slug:dict(np.load(base/(slug+'.npz')))for _,_,_,slug in takes(who,release)}
name=next(iter(clips.values()))['names'].tolist()
bones=[pb for pb in rig.pose.bones if pb.name in name]
idx=[name.index(pb.name)for pb in bones]
bind=np.stack([np.asarray(rig.matrix_world@pb.bone.matrix_local) for pb in bones])
all_props={k for c in clips.values()for k in c['kit'].tolist()}
errors={}
checked=0
assert (len(s.timeline_markers),s.frame_start,s.frame_end,s.render.fps)==((22,1,2640,30) if release else (20,1,2400,30))
assert all(im.packed_file for im in bpy.data.images if im.source=='FILE')
def report(what,v,where):
    if what not in errors or v>errors[what][0]:
        errors[what]=(float(v),str(where))
for frame,move,j,slug in takes(who,release):
    c=clips[slug]
    keys=body.data.shape_keys.key_blocks
    wanted=[(i,str(k))for i,k in enumerate(c['shapes'])if str(k).startswith(('Response','Bend','ArmPose'))and not k.endswith('Hip30')]
    for i in [0,19,44,60,81,105,119]:
        s.frame_set(frame+i)
        bpy.context.view_layer.update()
        target=np.asarray(conv)@c['mat'][i,idx]@np.asarray(cinv)@bind
        actual=np.stack([np.asarray(rig.matrix_world@pb.matrix)for pb in bones])
        v=np.linalg.norm(target[:,:3,3]-actual[:,:3,3],axis=1)*1.e3
        # Compare the orientation of actual Blender bases, including their
        # armature scale. Matrix difference is robust at small angles.
        R=target[:,:3,:3];u=actual[:,:3,:3]
        R=R/np.linalg.norm(R,axis=1,keepdims=True);u=u/np.linalg.norm(u,axis=1,keepdims=True)
        ang=np.degrees(2*np.arcsin(np.clip(np.linalg.norm(R-u,axis=(1,2))*np.sqrt(.125),0,1)))
        report('bone mm',v.max(),(frame+i,bones[v.argmax()].name))
        report('orientation degrees',ang.max(),(frame+i,bones[ang.argmax()].name))
        for k,t in wanted:report('driver',abs(keys[t].value-c['w'][i,k]),(frame+i,t))
        for k in all_props:
            prop=bpy.data.objects[k]
            shown=k in c['kit']
            assert (not prop.hide_render)==shown,(frame+i,k,shown)
            assert (not prop.hide_viewport)==shown,(frame+i,k,shown)
            if shown:
                expected=np.asarray(conv)@c['gear'][i,c['kit'].tolist().index(k)]@np.asarray(cinv)
                report('gear',np.max(np.abs(expected-np.asarray(prop.matrix_world))),(frame+i,k))
        center,az,el,h,lens=view(who,move,j,i/(N-1),slug)
        forward=np.array(center)-np.asarray(cam.matrix_world)[:3,3]
        report('framing mm',abs(np.linalg.norm(forward)-h*lens/36)*1000,frame+i)
        report('view axis',np.linalg.norm(forward/np.linalg.norm(forward)+np.asarray(cam.matrix_world)[:3,2]),frame+i)
        checked+=1
for obj in [rig,body.data.shape_keys,*s.objects]:
    if obj.animation_data:
        for curve in obj.animation_data.drivers:assert curve.driver.is_valid and curve.driver.is_simple_expression
for key in errors:print(key,errors[key])
for k,limit in {'bone mm':.12,'orientation degrees':.28,'driver':.003,'gear':.00015,'framing mm':.05,'view axis':.00002}.items():
    assert errors[k][0]<limit,(k,errors[k])
print('PASS',who,checked,'pose checks',len(bones),'bones',len(all_props),'props',len(s.timeline_markers),'takes',flush=True)
