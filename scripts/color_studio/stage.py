"""Headless Cycles stage. The animation uses the exact evaluated matrices and corrective keys."""
from pathlib import Path
import sys,math,time
import numpy as np
import bpy
from mathutils import Matrix,Vector
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lighting import studio,angle,aim
from math import radians, sin, cos, pi

ROOT=Path(__file__).resolve().parents[2]
W=ROOT/'artifacts/color-refine'
conv=Matrix(((1,0,0,0),(0,0,-1,0),(0,1,0,0),(0,0,0,1)))
cinv=conv.inverted()

def dqs(body,rig):
    mask=body.vertex_groups.new(name="Volume preservation")
    values=np.empty(len(body.data.vertices),"f")
    body.data.attributes["_DQS"].data.foreach_get("value",values)
    quant=np.rint(values*4096).astype(int)
    order=np.argsort(quant)
    for k,j,count in zip(*np.unique(quant[order],return_index=True,return_counts=True)):
        if k:mask.add(order[j:j+count].tolist(),float(k)/4096,"REPLACE")
    mod=body.modifiers.new("Blended dual quaternion skin","ARMATURE")
    mod.object=rig
    mod.use_deform_preserve_volume=True
    mod.use_multi_modifier=True
    mod.vertex_group=mask.name

def convert(raw):
    return conv@Matrix(raw.tolist())@cinv

class Stage:
    def __init__(self,who,tag,capture,size=960,samples=12,aspect=1.,gpu=True,*,join_seams=False):
        self.f=who=='ms-color'
        self.who=who
        self.tag=tag
        self.folder=W/'perform'/capture/who
        bpy.ops.wm.read_factory_settings(use_empty=True)
        # Identical GLB points split for UVs must share a Deform modifier
        # neighbourhood in the studio. Keep source indexing for audits.
        bpy.ops.import_scene.gltf(filepath=str(W/tag/(who+'.glb')),merge_vertices=join_seams)
        self.bo=bpy.data.objects['Body']
        self.rig=next(o for o in bpy.context.scene.objects if o.type=='ARMATURE')
        self.faces=[]
        for o in bpy.context.scene.objects:
            if o.type!='MESH' or not o.data.shape_keys:continue
            keys=o.data.shape_keys.key_blocks
            for k in keys:
                k.slider_min=-1.
                k.slider_max=1.5
            if 'BlinkLeft' in keys:self.faces.append(keys)
        self.keys=self.bo.data.shape_keys.key_blocks
        dqs(self.bo,self.rig)
        self.s,self.cam=studio(size,samples,gpu,aspect,exposure=-1.634 if self.f else -1.715)
        self.cache={};self.props={}
        self.work=None
        self.bounds={}
        for o in bpy.context.scene.objects:
            if o.get('cyclorama'):o.location.z=.006
        self.s.render.image_settings.color_depth='8'
        self.s.cycles.use_animated_seed=False
        print('stage',who,tag,len(self.keys),'morphs',len(self.faces),'faces',flush=True)

    def load(self,name):
        if name in self.cache:return self.cache[name]
        clip=dict(np.load(self.folder/(name+'.npz'),allow_pickle=False))
        names=clip['names'].tolist()
        if not self.work:
            self.work=[]
            self.names=names
            self.bind={}
            for pb in self.rig.pose.bones:
                if pb.name not in names:continue
                B=self.rig.matrix_world@pb.bone.matrix_local
                b=names.index(pb.name)
                par=pb.parent
                while par and par.name not in names:par=par.parent
                self.work.append((pb,b,names.index(par.name) if par else None,B.copy(),B.inverted()))
                self.bind[pb.name]=np.array((cinv@B).translation)
        assert self.names==names
        if 'shapes' in clip:
            clip['blocks']=[self.keys.get(k) for k in clip['shapes']]
            bad=[str(k) for k,r,j in zip(clip['shapes'],clip['blocks'],clip['w'].T) if r is None and np.abs(j).max()>.00001]
            assert not bad,bad
        for key in clip['kit'].tolist():
            if key in self.props:continue
            old=set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=str(self.folder/(key+'.glb')))
            gear,=[v for v in bpy.data.objects if v not in old and v.type=='MESH']
            gear.name=key
            self.props[key]=gear
            gear.hide_render=True
        self.cache[name]=clip
        return clip

    def expression(self,blink=.048,smile=.052,cheek=.116,brow=.1):
        for keys in self.faces:
            for k,v in [('BlinkLeft',blink),('BlinkRight',blink),('Smile',smile),('CheekRaise',cheek),('BrowRelax',brow)]:
                if k in keys:keys[k].value=v

    def pose(self,name,i):
        clip=self.load(name)
        raw=clip['mat'][i]
        bones=[convert(m) for m in raw]
        inv=[b.inverted_safe() for b in bones]
        for pb,b,p,B,Bi in self.work:
            pb.matrix_basis=Bi@(bones[b] if p is None else inv[p]@bones[b])@B
        for key,v in zip(clip['blocks'],clip['w'][i]):
            if key:key.value=float(v)
        for prop in self.props.values():prop.hide_render=True
        for j,key in enumerate(clip['kit'].tolist()):
            gear=self.props[key]
            gear.matrix_world=convert(clip['gear'][i,j])
            gear.hide_render=False
        bpy.context.view_layer.update()
        self.pose_m=raw
        return self

    def point(self,bone):
        m=self.pose_m[self.names.index(bone)]
        b=m[:3,:3]@self.bind[bone]+m[:3,3]
        return np.array([b[0],-b[2],b[1]])

    def take(self,path,settings=None):
        if settings is not None:angle(self.cam,*settings)
        start=time.monotonic()
        path.parent.mkdir(exist_ok=True,parents=True)
        self.s.render.filepath=str(path)
        bpy.ops.render.render(write_still=True)
        print(path.name,round(time.monotonic()-start,3),flush=True)

def preview(stage,name,out):
    f=stage.f
    if name in ('blink','open','mid','emotion'):
        stage.expression(*{'open':(.085,.071,.09,.091),'blink':(1.,.055,.13,.13),
          'mid':(.61,.083,.16,.18),'emotion':(.148,.38,.39,.25)}[name])
        setting=((0,-.098,1.671 if f else 1.68),16,1,.228 if name!='emotion' else .389,119)
    else:
        slug,j,which=name.split('.')
        i=int(j)
        stage.pose(slug,i)
        stage.expression(.069,.038,.12,.062)
        if which=='full':setting=((0,-.05,.95),32,4,2.31,86)
        elif which=='side':setting=((0,-.03,.93),75,6,2.26,88)
        elif which=='hand':setting=(stage.point('LeftHandMiddle1'),54,16,.342,105)
        elif which=='lower':setting=(stage.point('LeftLeg')+[0,.101,-.017],83,6,.683,113)
        elif which=='arm':setting=(stage.point('LeftForeArm')+[0,-.035,.12],54,4,.547,104)
        elif which=='head':setting=(stage.point('Head')+[0,-.039,.061],15,0,.502,115)
        else:raise KeyError(which)
    stage.take(out/f'{stage.who}-{name}.png',setting)

if __name__=='__main__':
    tag,who,capture,label,device,px,samples,*names=sys.argv[sys.argv.index('--')+1:]
    s=Stage(who,tag,capture,int(px),int(samples),1.,device=='gpu')
    for n in names:preview(s,n,W/'look'/label)

