"""Build complete exercises on the final FK rig with planted feet and independent hand targets."""
from grasp import *
from handle_fit import path
from kit import dumbbell,barbell
from studio import *
from scipy.spatial.transform import Rotation
import torch

def subtree(a,root):
    names={a.idx[root]}
    for _ in range(len(a.jp)):
        n=len(names)
        names.update(i for i,k in enumerate(a.parents) if k in names)
        if n==len(names):break
    return sorted(names)

def arc(a,b):
    v=np.cross(a,b)
    t=np.arctan2(np.linalg.norm(v,axis=1),np.einsum('ij,ij->i',a,b))
    return rotvec(norm(v)*t[:,None])

def rotate_at(m,ix,R,c):
    t=m[:,:,:3,3][:,ix]-c[:,None]
    m[:,:,:3,3][:,ix]=t@R.swapaxes(1,2)+c[:,None]
    m[:,ix,:3,:3]=R[:,None]@m[:,ix,:3,:3]

def reach(a,m,side,delta,arm=True):
    names=[side+q for q in (['Arm','ForeArm','Hand']if arm else['UpLeg','Leg','Foot'])]
    i,j,k=[a.idx[n] for n in names]
    x,y,z=[position(m[:,l],a.jp[l]) for l in [i,j,k]]
    l1=np.linalg.norm(y-x,axis=1);l2=np.linalg.norm(z-y,axis=1)
    length=np.minimum(np.linalg.norm(z+delta-x,axis=1),l1+l2-.000001)
    fwd=norm(z+delta-x)
    along=(length**2+l1**2-l2**2)/(2.*length)
    bias=(y-x)-fwd*((y-x)*fwd).sum(-1,keepdims=True)
    mid=x+along[:,None]*fwd+np.sqrt(np.maximum(0.,l1*l1-along*along))[:,None]*norm(bias)
    end=x+fwd*length[:,None]
    for name,cur,nxt,root in [(names[0],y-x,mid-x,x),(names[1],z-y,end-mid,y)]:
        rot=arc(norm(cur),norm(nxt))
        rotate_at(m,[a.idx[name]],rot,root)
        if name==names[1]:m[:,j,:3,3]+=mid-y
    m[:,:,:3,3][:,subtree(a,names[2])]+=(end-z)[:,None]
    return end-z-delta

def shift(m,p,x):
    m[:,:,:3,3]+=x[:,None]
    p[:,:,:3,3]+=x[:,None]

def fitted(a,slug,count,dest,debug=False):
    m,p,meta=course(a,'lunge' if slug=='switch' else slug,count)
    if slug=='switch':
        from load_path import mirror_controls
        m=mirror_controls(a,m)
    from load_path import space,width,bar_path
    m,p=space(a,slug,m,p)
    gear=meta['prop']
    poses=None
    if gear:
        config=np.load(path(a))
        bar=gear=='barbell'
        key=2 if bar else 0
        palm=[(m[:,a.idx[s+'Hand'],:3,:3]@config['shift'][key+j])for j,s in enumerate(SIDES)]
        if bar:
            mean=.5*(palm[0]+palm[1])+bar_path(a,m,p,slug)
            p[:,0,:3,3]+=mean
            for i,s in enumerate(SIDES):
                miss=reach(a,m,s,mean-palm[i])
                if debug:print('bar IK',s,round(1000*np.linalg.norm(miss,axis=1).max(),3),'mm')
            parts=meta['hardware'][0]
            barbell(dest/(slug+'.glb'),config['radius'][2]*1000,parts[1][0]*1000)
        else:
            for i,s in enumerate(SIDES):
                p[:,i,:3,3]+=palm[i]
                dumbbell(dest/f'dumbbell{i}.glb',config['radius'][i]*1000,width(a,meta['hardware'][i][2][2]-.0275)*1000)
        poses=config['values'][key:key+2]
    def apply(raw):
        solved=helper_rotations(a,raw,a.profile) if a.profile else raw.copy()
        if poses is not None:
            for i,s in enumerate(SIDES):
                articulate(a,solved,s,np.broadcast_to(poses[i],(count,5,3,3)))
        return solved,np.array([a.weights(f)for f in solved])
    if not hasattr(a,'_sole'):
        use=(a.p[:,1]<.085)&(a.first<a.offsets[4])
        a._sole=Skin(a,np.flatnonzero(use),normals=False,device='cpu')
        a._left=a.p[use,0]>0
    def floor(s,w):
        v=np.concatenate([to_np(a._sole.evaluate(s[j:j+24],w[j:j+24],False)[0]) for j in range(0,len(s),24)])
        return np.stack([v[:,mask,1].min(1)for mask in (a._left,~a._left)],1)
    s,w=apply(m)
    low=floor(s,w)
    # Compensate at the hips first. Foot-specific residuals use a two-link IK
    # step and preserve ankle turn-out and the planted toe's contact angle.
    lift=-low.mean(1)-.00045
    shift(m,p,lift[:,None]*[0,1,0])
    if slug=='deadlift':
        # The radius of the plates is independent of toe-to-ground correction.
        # Put the low rim at the floor at each end of the loaded trajectory.
        radius=meta['hardware'][0][1][0]
        y=p[:,0,1,1]
        desired=.619*abs(y)+radius*np.sqrt(1-y*y)-.00038
        clearance=p[:,0,1,3]-desired
        phase=np.linspace(0.,1.,len(m))
        offset=(clearance[0]*(1.-phase)+clearance[-1]*phase)*np.cos(np.pi*phase)**4
        offset+=np.minimum(0,clearance-offset)
        alt=-offset[:,None]*np.array([0.,1.,0.])
        for s in SIDES:reach(a,m,s,alt)
        p[:,0,:3,3]+=alt
    for i,side in enumerate(SIDES):
        adj=-.00045-low[:,i]-lift
        reach(a,m,side,adj[:,None]*[0,1,0],arm=False)
    s,w=apply(m)
    if debug:
        soles=floor(s,w)
        print(slug,'soles mm low/high', np.round(1000*np.array([soles.min(0),soles.max(0)]),2).flatten())
        if gear:
            for i,side in enumerate(SIDES):
                rows=np.unique(np.linspace(0,count-1,min(count,28)).astype(int))
                vtx,cat=sets(a,side)
                body=Skin(a,vtx,device='cpu',normals=False)
                q=to_np(body.evaluate(s[rows],w[rows],False)[0])
                prop=p[rows,0 if bar else i]
                d,h=distance(a,q,prop[:,:3,3],prop[:,:3,1])
                gap=(d-config['radius'][key+i])*1000
                print('  grip',side,'worst depth',round(-gap.min(),2),'largest fingertip gap',round(max(gap[:,cat==j].min(1).max()for j in range(5)),2))
    return s,w,p,meta

def write_exercises(tag,who,label,count,slugs):
    target=W/'perform'/label/who
    target.mkdir(exist_ok=True,parents=True)
    a=Model(who,tag)
    for slug in slugs:
        m,w,p,meta=fitted(a,slug,count,target,True)
        gear=meta['prop']
        kit=[] if not gear else [slug] if gear=='barbell' else ['dumbbell0','dumbbell1']
        np.savez(target/(slug+'.npz'),mat=m,names=a.joints,gear=p,kit=np.array(kit,dtype='U'),shapes=a.names,w=w)
        print('pose cache',who,slug,len(m),flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    name,tag,label,count,*slugs=sys.argv[1:]
    for who in PAIR if name=='pair' else (name,):
        write_exercises(tag,who,label,int(count),slugs or ['curl','press','squat','lunge','row','deadlift','wide','arnold','twist','raise'])
