"""Lock a consistent patch of the forefoot to the floor in split stance.
A second support under the heel stabilizes the loaded squat. Fit actual
posed sole vertices, then update the leg chain and regenerate helpers.
"""
from cycle import *
from studio import orient, relative, skin, quat
import json,time
from scipy.ndimage import gaussian_filter1d

class Feet:
    def __init__(self,a):
        self.a=a
        keep=(a.p[:,1]<.052)&(a.first<a.offsets[4])
        ix=np.flatnonzero(keep)
        self.body=Skin(a,ix,normals=False,device='cpu')
        self.sides={}
        for side,sign in zip(SIDES,[1.,-1.]):
            z0=a.head(side+'Foot')[2]
            z1=a.head(side+'ToeBase')[2]
            x,y,z=a.p[ix].T
            self.sides[side]=((sign*x>0)&(z<z0+.022),(sign*x>0)&(z>z1-.036)&(z<z1+.026),(sign*x>0)&(z>=z1+.026))
    def cloud(self,data):
        m=data['mat'];w=data['w']
        return np.concatenate([to_np(self.body.evaluate(m[i:i+23],w[i:i+23],False)[0])for i in range(0,len(m),23)]).astype(float)

def support(x):
    gap=x[:,:,1]
    # Weight the area that stays loaded throughout the entire repetition.
    base=gap.max(0)-gap.max(0).min()
    avg=gap.mean(0)-gap.mean(0).min()
    wt=np.exp(-(base+.53*avg)/.00119)
    wt/=wt.sum()
    p=np.einsum('ijk,j->ik',x,wt)
    p[:,1]=gap.min(1)
    return p

def smooth(x):
    out=gaussian_filter1d(x[:-1],1.3,mode='wrap',axis=0)
    return np.concatenate([out,out[:1]])

def transfer_toes(a,m):
    """Transfer exactly half of the toe curl to the sibling under the ankle.
    Match the Blender, web and native rig, including the bind-space pivot.
    """
    for side in SIDES:
        i=a.idx[side+'Foot']
        j=a.idx[side+'ToeBase']
        b=a.idx[f'CC_Base_{side[0]}_ToeBaseShareBone']
        q=norm(quat(relative(m,j,i))+np.array([1.,0.,0.,0.]))
        r=m[:,i,:3,:3]@skin.quat_mat(q)
        m[:,b,:3,:3]=r
        m[:,b,:3,3]=position(m[:,i],a.jp[b])-r@a.jp[b]

def rep(a,feet,slug,clip):
    src=clip['mat']
    m=src.astype(float)
    data={**clip,'mat':m}
    q=feet.cloud(data)
    for it in range(3):
        for s in SIDES:
            heel,fore,tips=feet.sides[s]
            trailing=(slug=='lunge' and s=='Left') or (slug=='switch' and s=='Right')
            if not trailing and slug!='squat':continue
            hip=segment(a,m,s+'UpLeg');c=segment(a,m,s+'Foot')
            foot=segment(a,m,s+'ToeBase')
            h=support(q[:,heel]);ball=support(q[:,fore]);toe=support(q[:,tips])
            contact=np.minimum(ball[:,1],toe[:,1])
            if trailing:
                center=ball*.65+toe*.35
                correction=np.mean(center,0)-center
                correction[:,1]=-.00039-contact
                goal=c+smooth(correction)
                error=reset(a,m,s,goal)
            else:
                # Transfer pitch to the heel, leaving the toe phalanges
                # nearly parallel to the ground. Keep the ankle and shin
                # attached, even when the stance is close to full extension.
                target=np.clip(h[0,1],-.00027,.00041)
                drift=target-h[:,1]+contact+.00045
                direction=ball-h;direction[:,1]=0.
                axis=norm(np.cross(np.array([0.,1.,0.]),norm(direction)))
                R=orient(axis,smooth(drift/np.linalg.norm(direction,axis=1)))
                roll=ball.copy()
                correction=ball.mean(0)-ball
                correction[:,1]=-.00045-contact
                goal=roll+np.einsum('nij,nj->ni',R,c-roll)+smooth(correction)
                error=reset(a,m,s,goal)
                pivot=segment(a,m,s+'Foot')
                rotate_at(m,subtree(a,s+'Foot'),R,pivot)
                point=segment(a,m,s+'ToeBase')
                rotate_at(m,subtree(a,s+'ToeBase'),R.transpose(0,2,1),point)
            if error.max()>.0005:print('reach error',slug,s,error.max(),flush=True)
        if slug=='squat':transfer_toes(a,m)
        m=helper_rotations(a,m,{k:v for k,v in a.profile.items() if k!='Thumb'},copy=False)
        data['mat']=m
        data['w']=np.stack([a.weights(t)for t in m]).astype(clip['w'].dtype)
        q=feet.cloud(data)
    data['mat']=m.astype(src.dtype)
    current=position(m,a.jp)
    after=current-position(src,a.jp)
    drift=np.max(np.linalg.norm(after,axis=-1),0)
    bone=a.joints[int(drift.argmax())]
    # The two upper chains and all props stay exactly as captured.
    upper=np.array([a.idx[k]for k in ['LeftArm','RightHand','Head','Neck','Hips']])
    assert np.abs(after[:,upper]).max()<1.e-6
    print(a.who,slug,'motion mm',bone,round(float(drift.max())*1000.,3),flush=True)
    return data

def build(tag,cap,out):
    assert cap!=out
    for who in PAIR:
        a=ready(who,tag)
        feet=Feet(a)
        src=W/'perform'/cap/who
        dst=W/'perform'/out/who
        dst.mkdir(exist_ok=True,parents=True)
        for f in src.glob('*'):
            if f.stem not in ('squat','lunge','switch') or f.suffix!='.npz':
                shutil.copyfile(f,dst/f.name);continue
            clip=rep(a,feet,f.stem,dict(np.load(f)))
            np.savez(dst/f.name,**clip)
        del a,feet

if __name__=='__main__':
    torch.set_num_threads(3)
    build(*sys.argv[1:])
