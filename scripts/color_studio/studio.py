"""Shared motion, skeleton and GPU skin utilities for the second Color rig pass."""
import json,os
DEFAULT_DEVICE=os.environ.get('COLOR_DEVICE','cuda')
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from color_finish import Actor, norm, skin, step  # noqa: E402

W=ROOT/'artifacts/color-refine'
PAIR=('mr-color','ms-color')
SIDES=('Left','Right')
np.set_printoptions(precision=5,suppress=True)

def quat(R):
    s=R.shape[:-2]
    return Rotation.from_matrix(R.reshape(-1,3,3)).as_quat(canonical=True,scalar_first=True).reshape(*s,4)


def split_twist(rot,axis):
    # Signed radians. axis in the segment's neutral frame.
    q=quat(rot)
    return 2*np.arctan2(q[...,1:]@axis,q[...,0])


def rotvec(v):
    return Rotation.from_rotvec(v.reshape(-1,3)).as_matrix().reshape(*v.shape,3)


def orient(axis,theta):
    return rotvec(np.asarray(theta)[...,None]*axis)


def relative(m,b,a):
    return m[...,a,:3,:3].swapaxes(-1,-2)@m[...,b,:3,:3]


def position(m,p):
    return (m[...,:3,:3]@p[...,None])[...,0]+m[...,:3,3]


def knee_pressure(a,m,joint,mode='kneePressure'):
    """Calf and posterior thigh cushioning at the end of a folded hinge."""
    side='Left' if joint=='LeftUpLeg' else 'Right'
    def point(name):
        j=a.idx[name]
        return position(m[...,j,:,:],a.jp[j])
    def pulse(u):
        t=np.clip(u,0.,1.)
        return t*t*(3.-2.*t)
    knee=point(side+'Leg')
    thigh=norm(knee-point(joint))
    shin=norm(point(side+'Foot')-knee)
    up=norm(m[...,a.idx['Hips'],:3,1])
    fold=-(thigh*shin).sum(-1)
    down=-(thigh*up).sum(-1)
    if mode=='kneePressure':
        return pulse((fold-.903)/.035)*pulse((down-.11)/.79)
    if mode not in ('kneeMedial','kneeLateral'):raise ValueError(mode)
    # Under a very deep fold, use the flexion plane to distinguish a calf
    # rolling to the inside of the thigh from one rolling to the outside.
    gain=pulse((fold-.884)/.043)*pulse((down-.41)/.54)
    if not np.any(gain):return gain
    def anatomical_x(name):
        return norm(m[...,a.idx[name],:3,0])
    x=anatomical_x('Hips')+.26*anatomical_x(joint)-.13*anatomical_x(side+'Leg')
    bend=norm(-thigh-shin)
    sign=1. if (side=='Left')==(mode=='kneeMedial') else -1.
    return gain*pulse(sign*(bend*x).sum(-1)/.42)


def hip_air(a,m,joint):
    """Flank relief on a sharply folded leg that is well above its partner.
    The root's bind-up axis is stable under rigid changes of evaluation frame.
    The same response runs on a single pose and on a stack of motion samples.
    """
    sign=1. if joint=='LeftUpLeg' else -1.
    side,other=('Left','Right') if sign>0 else ('Right','Left')
    def point(name):
        j=a.idx[name]
        return position(m[...,j,:,:],a.jp[j])
    def dot(x,y):return (x*y).sum(-1)
    def pulse(x):
        v=np.clip(x,0.,1.)
        return v*v*(3.-2.*v)
    up=norm(point('Spine2')-point('Hips'))
    hip=m[...,a.idx['Hips'],:3,:3]
    knee=point(side+'Leg')
    ankle=point(side+'Foot')
    thigh=norm(knee-point(joint))
    shin=norm(ankle-knee)
    root=m[...,a.idx['CC_Base_BoneRoot'],:3,1]
    height=dot(ankle-point(other+'Foot'),root)
    tuck=.36+dot(thigh,up)+sign*.4*dot(up,hip[...,0])-dot(up,hip[...,1])
    return pulse((height-.285)/.185)*pulse((.18-dot(thigh,shin))/.51)*pulse(tuck/.21)


class Model(Actor):
    def __init__(self,who,tag='baseline',*,weld=True):
        super().__init__(W/tag/(who+'.glb'))
        self.tag=tag
        self.idx={k:i for i,k in enumerate(self.joints)}
        self.hh=self.head('LeftArm')[1]
        self.hy=self.head('LeftUpLeg')[1]
        self.knee=self.head('LeftLeg')[1]
        self.elbow=self.head('LeftForeArm')[0]
        self.hand=self.head('LeftHand')[0]
        if weld:
            self.weld()
        self.features=json.loads(self.extras.get('afterglow_pose_response','[]'))
        self.settings=next(n['extras'] for n in self.g.gltf['nodes'] if n.get('extras',{}).get('afterglow_anatomy'))
        self.profile=json.loads(self.settings.get('afterglow_segment_roll','null'))
        self.deltas={}
    
    def head(self,name):return self.jp[self.idx[name]]
    def axis(self,first,second):return norm(self.head(second)-self.head(first))

    def load_capture(self,validation=False,tag='baseline'):
        base=W/tag/(self.who+('-holdout' if validation else '-samples'))
        meta=json.loads(base.with_suffix('.json').read_text())
        assert self.joints==meta['joints']
        n=len(self.joints)*16
        raw=np.fromfile(base.with_suffix('.bin'),'<f4').reshape(-1,n+len(meta['shapes']))
        self.captured=raw[:,n:].astype(float)
        self.capture_keys=meta['shapes']
        labels=[f'{name}@{i}' for name in json.loads((W/'sources/clips.json').read_text()) for i in range(meta['frames'])]
        self.n_dance=len(raw)
        return raw[:,:n].reshape(-1,len(self.joints),4,4).transpose(0,1,3,2).astype(float),labels

    def exercise_clips(self):
        clips={}
        for f in sorted((ROOT/'.cache/mocap/audit').glob(self.who+'-*.json')):
            clip=f.stem[len(self.who)+1:]
            mats=np.stack([[np.reshape(row['joints'][j],(4,4)).T for j in self.joints] for row in json.loads(f.read_text())])
            mats[:,:,:3] /= np.cbrt(np.abs(np.linalg.det(mats[:,0,:3,:3])))[:,None,None,None]
            clips[clip]=mats
        return clips

    def load(self,validation=False,*,source='baseline',extras=True):
        mats,labels=self.load_capture(validation,source)
        self.clips={}
        if extras and not validation:
            self.clips=self.exercise_clips()
            for clip,poses in self.clips.items():
                labels.extend(f'{clip}@{i}' for i in range(len(poses)))
            mats=np.concatenate([mats,*self.clips.values()])
        self.labels=labels
        self.m=mats
        if self.profile is not None and source!=self.tag:
            def field(name):
                mean,limit,quiet,release=self.profile[name+'Shape']
                state=dict(mean=mean,limit=limit,quiet=quiet[0],release=release,
                    layers=[self.profile[name+k] for k in ('In','Hidden','Out')])
                if name=='ArmPath' and self.profile.get('ArmPlane'):
                    metric,header,*rows=self.profile['ArmPlane']
                    assert len(rows)==header[0]
                    state['plane']=dict(metric=metric,cap=header[1],map=rows)
                local=self.profile.get(name+'Local')
                if local:
                    k=1;state['settle']=[]
                    while k<len(local):
                        count,cap=local[k];k+=1
                        end=k+int(count)
                        state['settle'].append(dict(metric=local[0],cap=cap,map=local[k:end]))
                        k=end
                    assert k==len(local)
                return state
            if 'MotionFit' in self.profile:
                from swivel import swivel
                settings,_,center=self.profile['MotionFit']
                self.m=swivel(self,self.m,dict(bound=settings[0],offset=center,
                    layers=[self.profile[n]for n in ('SwivelIn','SwivelHidden','SwivelOut')]))
            if 'FootingShape' in self.profile:
                from stride_space import fit
                self.m=fit(self,self.m,field('Footing'))
            if 'PostureShape' in self.profile:
                from posture import chain
                self.m=chain(self,self.m,dict(field=field('Posture')))
            if 'StepCrossing' in self.profile:
                from step_arc import cross
                metric,limit,*table=self.profile['StepCrossing']
                self.m=cross(self,self.m,dict(metric=metric,limit=limit,table=table))
            if 'LegSwing' in self.profile:
                from step_reach import apply
                self.m=apply(self,self.m,self.profile['LegSwing'])
            if 'NeckExtension' in self.profile:
                from astraskin_dense_mslimit import apply
                self.m=apply(self,self.m)
            if 'ShoulderField' in self.profile:
                from shoulder_path import conditioned
                self.m=conditioned(self,self.m,self.profile)
            if 'MotionFit' in self.profile:
                from wrist_motion import apply
                self.m=apply(self,self.m,self.profile['MotionFit'][1])
            if 'ArmPathShape' in self.profile:
                from arm_field import contact
                self.m=contact(self,self.m,field('ArmPath'))
            from motion import helper_rotations
            self.m=helper_rotations(self,self.m,self.profile)
        return self
    
    def weights(self,m):
        coeff=super().weights(m)
        for row in self.features:
            if row.get('mode') in ('kneePressure','kneeMedial','kneeLateral'):
                coeff[self.names.index(row['shape'])]=knee_pressure(self,m,row['joint'],row['mode'])
                continue
            if row.get('mode')=='hipAir':
                coeff[self.names.index(row['shape'])]=hip_air(self,m,row['joint'])
                continue
            j=self.idx[row['joint']]
            v=relative(m,j,self.parents[j])[row['to'],row['axis']]
            if row['axis']==row['to']: v=.5*(1.-v)
            if 'gate' in row:
                k=self.idx[row['gate']]
                c=row['along']
                v*=(.5*(1.-relative(m,k,self.parents[k])[c,c]))**2
            coeff[self.names.index(row['shape'])]=np.clip(v,-1,1)
        return coeff

    def set_weights(self):
        self.coefs=np.stack([self.weights(m) for m in self.m])
        return self

    def morphs(self,kind='POSITION'):
        if kind not in self.deltas:
            data=np.empty((len(self.names),len(self.p),3),np.float32)
            for i,name in enumerate(self.names):data[i]=self.morph(name,kind)[self.first]
            self.deltas[kind]=data
        return self.deltas[kind]

    def canonical(self,m,name='Hips'):
        return np.linalg.inv(m[...,self.idx[name],:,:])[...,None,:,:]@m
    
    def analyze(self,m,side):
        idx=self.idx
        result={}
        for key,first,second,parent in [('upper','Arm','ForeArm','Shoulder'),('fore','ForeArm','Hand','Arm'),
                            ('thigh','UpLeg','Leg','Hips'),('calf','Leg','Foot','UpLeg'),
                            ('foot','Foot','ToeBase','Leg'),('hand','Hand','HandMiddle1','ForeArm')]:
            axis=self.axis(side+first,side+second)
            rot=relative(m,idx[side+first],idx[side+parent if parent!='Hips' else 'Hips'])
            ax=rot@axis
            result[key+'-swing']=np.degrees(np.arccos(np.clip(ax@axis,-1,1)))
            result[key+'-twist']=np.degrees(split_twist(rot,axis))
        p=position(m,self.jp)
        for label,names in [('elbow',['Arm','ForeArm','Hand']),('knee',['UpLeg','Leg','Foot'])]:
            x,y,z=[p[...,idx[side+t],:] for t in names]
            result[label]=np.degrees(np.arccos(np.clip((norm(y-x)*norm(z-y)).sum(-1),-1,1)))
        return result

    def bind(self,poses=1):
        return np.broadcast_to(np.eye(4),(poses,len(self.jp),4,4)).copy()


def to_np(t):
    return t.detach().cpu().numpy()


def tensor(x,device=DEFAULT_DEVICE):
    import torch
    return torch.as_tensor(np.ascontiguousarray(x),device=device,dtype=torch.float32)


def unit(v):
    return v/v.norm(dim=-1,keepdim=True).clamp_min(1.e-9)


def mul3(rot,v):
    return (rot@v[...,None])[...,0]


def tqmul(a,b):
    import torch
    return torch.cat([a[...,:1]*b[...,:1]-(a[...,1:]*b[...,1:]).sum(-1,keepdim=True),
              a[...,:1]*b[...,1:]+b[...,:1]*a[...,1:]+torch.linalg.cross(a[...,1:],b[...,1:])],-1)


def tqrot(q):
    import torch
    w,x,y,z=q.unbind(-1)
    return torch.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                    2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                    2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],-1).reshape(*w.shape,3,3)


def dual_skin(m,q,j,w,d):
    """Exact linear/DQ affine skin maps including sign selection against first influence."""
    import torch
    # m: pose, joint, 3,4; j: vertex,influence. Reduce one influence at a time.
    out=m[:,j[:,0]]*w[None,:,0,None,None]
    for i in range(1,4):
        out.addcmul_(m[:,j[:,i]],w[None,:,i,None,None])
    if d is None: return out
    tv=torch.cat((torch.zeros_like(q[...,:1]),m[...,3]),-1)
    dual=tqmul(tv,q)*.5
    ref=q[:,j[:,0]]
    real=ref*w[None,:,0,None]
    paired=dual[:,j[:,0]]*w[None,:,0,None]
    for i in range(1,4):
        qi=q[:,j[:,i]]
        c=torch.where((ref*qi).sum(-1,keepdim=True)<0,-w[None,:,i,None],w[None,:,i,None])
        real.addcmul_(qi,c)
        paired.addcmul_(dual[:,j[:,i]],c)
    scale=real.norm(dim=-1,keepdim=True).clamp_min(1.e-9)
    real=real/scale
    move=2*tqmul(paired/scale,torch.cat((real[...,:1],-real[...,1:]),-1))[...,1:]
    dq=torch.cat([tqrot(real),move[...,None]],-1)
    return torch.lerp(out,dq,d[None,:,None,None])


def complete_weights(a,m,w,keys=None):
    """Read an earlier motion take without baking a new version of its rig.
    Only append dynamic directional controls declared in the model itself.
    """
    n=w.shape[-1]
    if keys is not None:
        assert a.names[:n]==list(keys)
    if n==len(a.names):return w
    assert n<len(a.names)
    rows={r['shape']:r for r in a.features}
    add=[]
    cache={}
    for key in a.names[n:]:
        r=rows[key]
        if r.get('mode') in ('kneePressure','kneeMedial','kneeLateral'):
            add.append(knee_pressure(a,m,r['joint'],r['mode']))
            continue
        if r.get('mode')=='hipAir':
            add.append(hip_air(a,m,r['joint']))
            continue
        j=a.idx[r['joint']]
        if j not in cache:cache[j]=relative(m,j,a.parents[j])
        u,v=r['axis'],r['to']
        val=cache[j][:,v,u]
        if u==v:val=.5*(1.-val)
        if 'gate' in r:
            k=a.idx[r['gate']];t=r['along']
            if k not in cache:cache[k]=relative(m,k,a.parents[k])
            val=val*(.5*(1.-cache[k][:,t,t]))**2
        add.append(val.clip(-1.,1.))
    return np.column_stack([w,*add]).astype(w.dtype)

class Skin:
    def __init__(self,a,ids=None,device=DEFAULT_DEVICE,normals=True):
        import torch
        self.device=device
        self.model=a
        self.ids=ids=ids if ids is not None else np.arange(len(a.p))
        ix=a.first[ids]
        self.j=torch.as_tensor(a.J[ix].astype(np.int64),device=device)
        self.w=tensor(a.W[ix],device)
        self.d=tensor(a.D[ix],device)
        self.p=tensor(a.p[ids],device)
        self.n=tensor(a.N[ix],device)
        self.fields=[]
        for kind in (['POSITION','NORMAL'] if normals else ['POSITION']):
            field=tensor(a.morphs(kind)[:,ids].copy(),device)
            self.fields.append(field.view(len(field),-1))
    
    def evaluate(self,m,weights,use_normals=True):
        if weights.shape[-1]!=self.fields[0].shape[0]:weights=complete_weights(self.model,m,weights)
        c=tensor(weights,self.device)
        q=tensor(quat(m[:,:,:3,:3]),self.device)
        mats=dual_skin(tensor(m[:,:,:3,:],self.device),q,self.j,self.w,self.d)
        rot=mats[...,:3]
        v=self.p+(c@self.fields[0]).view(-1,len(self.p),3)
        posed=mul3(rot,v)+mats[...,3]
        if not use_normals:return posed,None
        n=self.n+(c@self.fields[1]).view(-1,len(self.p),3)
        return posed,unit(mul3(rot,n))


if __name__=='__main__':
    for who in PAIR:
        a=Model(who).load().set_weights()
        print(who,'captured',len(a.m),'weight delta',np.max(np.abs(a.coefs[:a.n_dance]-a.captured)))
        for side in SIDES:
            for k,value in a.analyze(a.m,side).items():
                print(side,k,*np.round(np.percentile(value,[0,5,50,95,100]),1))
        ids=np.arange(0,len(a.p),10)
        test=Skin(a,ids)
        sel=np.arange(0,len(a.m),54)
        v,n=test.evaluate(a.m[sel],a.coefs[sel])
        errors=[]
        for k,i in enumerate(sel):
            idx=a.first[ids]
            A,b=skin.skin_maps(a.J[idx],a.W[idx],a.m[i],a.D[idx])
            p=a.P[idx]+np.einsum('i,inj->nj',a.coefs[i],a.morphs()[:,ids])
            errors.append(np.max(abs(np.einsum('nij,nj->ni',A,p)+b-to_np(v[k]))))
        print('GPU/CPU error in mm',np.max(errors)*1e3,flush=True)
