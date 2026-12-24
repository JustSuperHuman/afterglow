"""Pack every unique workout take into an editable Blender timeline.

Start with <actor>.blend, which already contains the driver-based rig. This
script keys only the main controls and props. Twist, share bones and
correctives are still evaluated live, just as in the plain editable file.
"""
from pathlib import Path
import sys,time
import bpy,numpy as np
from mathutils import Matrix,Quaternion,Vector
sys.path.insert(0,str(Path(__file__).parent))
from stage import Stage,conv,cinv,W,ROOT
from lighting import studio,angle
from shoot import express,arena,skin_tissue
from setlist import track,slug_for,programs,label_for
DEST=ROOT/'assets/characters/exports/Color studio'
FPS=30
N=120

def takes(who,release=False):
    for section in (0,1):
        for item,move in enumerate(programs[who]):
            for v in range(2):
                j=2*section+v
                frame=1+N*(10*section+item*2+v)
                yield frame,move,j,slug_for(move,j)
    if release:
        for j in range(2):
            yield 1+N*(20+j),programs[who][0],j,'release'

def view(who,move,j,t,slug):
    if slug!='release':return track(who,move,j,t)
    # Portrait cameras. Give the full wingspan room to enter and leave
    # the frame. The rear camera travels across the shoulder blades.
    from math import pi,cos
    q=.5-.5*cos(pi*t)
    spread=.5-.5*cos(2.*pi*t)
    start,end=[(12.,-15.),(143.,184.)][j]
    span=(2.65 if not j else 2.57)+.54*spread
    return ((0.,-.045,.935),start+(end-start)*q,5.5,span,87.)

def ignore(key):
    return ('ShareBone' in key or ('Twist0' in key and any(k in key for k in ('Upperarm','Forearm','Thigh','Calf'))))

def prepare(tag,who,cap):
    rig=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
    stage=Stage.__new__(Stage)
    stage.f=who=='ms-color';stage.who=who;stage.tag=tag
    stage.folder=W/'perform'/cap/who
    stage.rig=rig
    stage.bo=bpy.data.objects['Body']
    stage.keys=stage.bo.data.shape_keys.key_blocks
    stage.faces=[]
    for o in bpy.context.scene.objects:
        if o.type=='MESH' and o.data.shape_keys and 'BlinkLeft' in o.data.shape_keys.key_blocks:
            stage.faces.append(o.data.shape_keys.key_blocks)
    stage.work=None;stage.cache={};stage.props={};stage.bounds={}
    stage.s,stage.cam=studio(1080,80,False,9/16,exposure=-1.634 if stage.f else -1.715)
    stage.s.render.image_settings.color_depth='8'
    stage.s.cycles.use_animated_seed=False
    for ob in bpy.context.scene.objects:
        if ob.get('cyclorama'):ob.location.z=.006
    arena(stage,'slate' if stage.f else 'amber')
    skin_tissue(stage)
    stage.release=(stage.folder/'release.npz').exists()
    for _,_,_,slug in takes(who,stage.release):stage.load(slug)
    return stage

def keybag(o,title):
    ad=o.animation_data_create()
    action=bpy.data.actions.new(title)
    slot=action.slots.new(o.id_type,o.name)
    strip=action.layers.new('Performance').strips.new(type='KEYFRAME')
    ad.action=action
    ad.action_slot=slot
    return strip.channelbag(slot,ensure=True)

def write(bag,path,data,folder=None,boolean=False,scalar=False):
    data=np.asarray(data,'f')
    if data.ndim==1:data=data[:,None]
    keys=np.arange(1,len(data)+1,dtype='f')
    for axis,col in enumerate(data.T):
        if not np.isfinite(col).all():raise ArithmeticError(path)
        if boolean:
            sel=np.r_[0,np.flatnonzero(np.diff(col)!=0)+1]
        else:
            # Ignore numerical noise on unanimated channels.
            sel=np.arange(len(keys)) if np.ptp(col)>1.e-6 else np.array([0])
        co=np.column_stack((keys[sel],col[sel])).astype('f').reshape(-1)
        curve=bag.fcurves.new(path,index=0 if scalar else axis)
        pts=curve.keyframe_points;pts.add(len(sel));pts.foreach_set('co',co)
        kind=pts[0].bl_rna.properties['interpolation'].enum_items['CONSTANT' if boolean else 'LINEAR'].value
        pts.foreach_set('interpolation',np.full(len(sel),kind,dtype=np.int32))
        if folder:
            group=bag.groups.get(folder) or bag.groups.new(folder)
            curve.group=group
        curve.update()

def quaternion(R):
    # Matrix to quaternion by largest diagonal element, no singularity at
    # a half-turn. Unwrap adjacent keys to avoid long-way interpolation.
    R=R[:,:3,:3]
    m=len(R)
    T=np.transpose(R,(0,2,1))
    a,b,c=R[:,0,0],R[:,1,1],R[:,2,2]
    f=np.column_stack([1+a+b+c,1+a-b-c,1-a+b-c,1-a-b+c])
    v=np.tile(np.eye(4),(m,1,1))
    v[:,1:,1:]=R+T
    v[:,1:,0]=v[:,0,1:]=(R-T)[:,[2,0,1],[1,2,0]]
    v[:,np.arange(4),np.arange(4)]=f
    q=v[np.arange(m),f.argmax(1)]
    q/=np.linalg.norm(q,axis=1)[:,None].clip(1.e-7)
    signs=np.where((q[:-1]*q[1:]).sum(1)<0,-1.,1.)
    q[1:]*=np.cumprod(signs)[:,None]
    return q

def bodies(stage,m):
    t=time.monotonic()
    rig=stage.rig
    bag=keybag(rig,label_for(stage.who)+' • Studio takes')
    inv=m.copy()
    inv[:,:,:3,:3]=m[:,:,:3,:3].transpose(0,1,3,2)
    inv[:,:,:3,3]=(-inv[:,:,:3,:3]@m[:,:,:3,3:4])[...,0]
    for pb,j,parent,B,Bi in stage.work:
        if ignore(pb.name):continue
        x=m[:,j] if parent is None else inv[:,parent]@m[:,j]
        x=np.asarray(Bi)@x@np.asarray(B)
        r=quaternion(x)
        off=x[:,:3,3]
        pb.rotation_mode='QUATERNION'
        key=pb.path_from_id()
        # Preserve the authored rotations, including gripping fingers.
        if np.max(np.abs(r[:,1:]))>1.e-6:
            write(bag,key+'.rotation_quaternion',r,pb.name)
        if np.max(np.abs(off))>1.e-5:
            write(bag,key+'.location',off,pb.name)
    print('motion channels',len(bag.fcurves),'time',time.monotonic()-t,flush=True)

def props(stage,keys,equip):
    for name,o in stage.props.items():
        o.rotation_mode='QUATERNION'
        show=np.array([name in row for row in keys])
        if not show.any():continue
        idx=[row.index(name) if name in row else 0 for row in keys]
        mats=np.stack([p[j] if len(p) else np.eye(4) for p,j in zip(equip,idx)])
        m=np.asarray(conv)@mats@np.asarray(cinv)
        m[~show]=m[show][0]
        bag=keybag(o,name+' • Tracking')
        write(bag,'rotation_quaternion',quaternion(m),'Handle')
        write(bag,'location',m[:,:3,3],'Handle')
        for prop in ['hide_render','hide_viewport']:
            write(bag,prop,~show,'Visibility',True,True)

def camera(stage,settings):
    camera=stage.cam
    camdata=camera.data
    camera.rotation_mode='QUATERNION'
    target=np.array([row[0] for row in settings],float)
    az,el,frame,lens=np.array([row[1:]for row in settings],float).T
    a=np.deg2rad(az);b=np.deg2rad(el)
    dist=frame*lens/36
    direction=np.c_[np.sin(a)*np.cos(b),-np.cos(a)*np.cos(b),np.sin(b)]
    points=target+direction*dist[:,None]
    rot=np.stack([np.asarray(Vector(x).to_track_quat('Z','Y').to_matrix())for x in direction])
    bag=keybag(camera,'Studio • Camera blocking')
    write(bag,'location',points,'Travel')
    write(bag,'rotation_quaternion',quaternion(rot),'Travel')
    camdata.lens=float(lens[0])
    write(keybag(camdata,'Studio • Focal plane'),'dof.focus_distance',dist,scalar=True)
    for o in stage.s.objects:
        if o.get('cyclorama'):
            bag=keybag(o,'Studio • Background')
            write(bag,'rotation_euler',np.column_stack([a*0,a*0,a]),'Pan')
def pack(tag,who,cap,variant):
    stage=prepare(tag,who,cap)
    s=stage.s
    s.render.fps=30
    s.render.fps_base=1
    s.frame_start=1;s.frame_end=(22 if stage.release else 20)*N;s.frame_step=1
    s.name=label_for(who)+' • Camera takes'
    settings=[];face=[];mats=[];props_in=[];equip=[]
    labels=[]
    for frame,move,j,slug in takes(who,stage.release):
        clip=stage.load(slug)
        assert len(clip['mat'])==N
        lead='  R' if slug=='lunge' else '  L' if slug=='switch' else ''
        marker=('Relaxed return  /  '+['Front','Back'][j]) if slug=='release' else f'{move.title}{lead}  /  {j+1}'
        labels.append(f'{frame:04d}–{frame+N-1:04d}   {marker}')
        s.timeline_markers.new(marker,frame=frame)
        mats.append(clip['mat'])
        props_in.extend([clip['kit'].tolist()]*N)
        equip.extend(list(clip['gear']))
        stage.expression=lambda *args:face.append(args)
        for i in range(N):
            express(stage,move,j,i,N)
            settings.append(view(who,move,j,i/(N-1),slug))
    m=np.asarray(conv)@np.concatenate(mats)@np.asarray(cinv)
    bodies(stage,m)
    props(stage,props_in,equip)
    camera(stage,settings)
    face=np.asarray(face)
    for n,keys in enumerate(stage.faces):
        bag=keybag(keys['BlinkLeft'].id_data,'Expression • '+str(n+1))
        for name,c in [('BlinkLeft',0),('BlinkRight',0),('Smile',1),('CheekRaise',2),('BrowRelax',3)]:
            if name in keys:write(bag,keys[name].path_from_id('value'),face[:,c],'Expression',scalar=True)
    story=bpy.data.texts.new('Read me  •  Studio')
    story.write(label_for(who)+'     /     JUST GAINS\n\n'
        'Camera takes   ·   30 fps   ·   1080 × 1920\n'
        'Frames 1–1200 follow the movement preview. The alternate shots start at frame 1201.\n'
        'Each range is a complete four-second repetition. Use the markers to jump between takes.\n'
        'R and L mark the forward leg. Use the source files for music and the finished edit.\n\n'
        'Select the armature and enter Pose Mode to adjust the main controls.\n'
        'The helper bones and corrective keys follow the animated pose. No scripts need to run.\n\n'
        +('Frames 2401–2640 show the arms returning to rest from the front and back.\n\n' if stage.release else '')
        +'\n'.join(labels)+'\n')
    # Keep the viewport uncluttered. Lights, softboxes and rig still render.
    for o in s.objects:
        if o.type in ('LIGHT','EMPTY') or o.get('cyclorama'):o.hide_set(True)
    bpy.ops.object.select_all(action='DESELECT')
    stage.rig.select_set(True);bpy.context.view_layer.objects.active=stage.rig
    s.camera=stage.cam;s.frame_set(1)
    s.sync_mode='FRAME_DROP'
    s.render.filepath='//Frames/'+who+'-'
    s.render.use_motion_blur=False
    s.cycles.device='GPU'
    for area in bpy.context.screen.areas:
        if area.type=='VIEW_3D':
            space=area.spaces.active
            space.region_3d.view_perspective='CAMERA'
            space.region_3d.view_camera_zoom=12
            space.overlay.show_overlays=False
            space.shading.color_type='TEXTURE'
            space.shading.light='STUDIO'
            space.shading.show_cavity=True
            space.shading.cavity_type='WORLD'
            space.shading.curvature_ridge_factor=.6
    s['Color_model']=tag;s['Motion_take']=cap;s['Performer']=who
    target=DEST/(label_for(who)+' - '+variant+'.blend')
    assert all(im.packed_file for im in bpy.data.images if im.source=='FILE')
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(target),compress=True)
    print('Saved',target,len(s.timeline_markers),len(bpy.data.actions),flush=True)

if __name__=='__main__':pack(*sys.argv[sys.argv.index('--')+1:])
