"""Fit the articulated gold chain and pendant to the moving skin.
Angles and positions are baked into the existing bones in a new motion take.
No mesh vertices or cloth simulations are needed at playback.
"""
from studio import *
from closest import set_num_threads,Surface,evaluate
from bend_view import ready
from setlist import programs
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
import argparse,time,shutil,torch

def get_links(a):
    ids=np.array([a.idx['Chain_%02d'%k] for k in range(42)]+[a.idx['Chain_Pendant']])
    assert len(set(a.parents[i] for i in ids))==1
    points=[None]*len(ids)
    g=a.g
    for mesh in g.gltf['meshes']:
        for pr in mesh['primitives']:
            if pr['material']not in [6,14]:continue
            v,j,w=[g.accessor(pr['attributes'][k])for k in ['POSITION','JOINTS_0','WEIGHTS_0']]
            assert np.all(w[:,0]>.999)
            for i,k in enumerate(ids):
                if np.any(j[:,0]==k):points[i]=np.unique(v[j[:,0]==k].astype(float),axis=0)*1.e3
    return ids,points

def coordinates(a):
    b=(a.first<a.offsets[4])&(a.p[:,1]>1.163)&(a.p[:,1]<1.666)&(np.abs(a.p[:,0])<.249)
    ix=np.flatnonzero(b)
    lut=np.full(len(b),-1);lut[ix]=np.arange(len(ix))
    f=lut[a.f[b[a.f].all(1)]]
    return ix,Surface(a.p[ix],f)

def local(a,v,raw,w):
    frame=a.canonical(raw,'Spine2').astype('f')
    q=np.concatenate([to_np(v.evaluate(frame[i:i+22],w[i:i+22],False)[0])for i in range(0,len(raw),22)])
    return np.ascontiguousarray(q.astype(float)*1.e3)

def summarize(n,q,surf,pts):
    vals=[]
    for i in range(0,len(q),8):
        c=evaluate(q[i:i+8],surf.f,surf.nodes,np.ascontiguousarray(pts[i:i+8]))
        vals.append(np.minimum.reduceat(c[:,:,0],n,axis=1))
    return np.vstack(vals)

def review(a,v,surf,ids,points,clip,stride):
    raw=clip['mat'][::stride];w=clip['w'][::stride]
    q=local(a,v,raw,w)
    m=a.canonical(raw,'Spine2')[:,ids]
    n=np.cumsum([0]+[len(p)for p in points])[:-1]
    v=np.concatenate([p@t[:,:3,:3].swapaxes(-1,-2)+t[:,None,:3,3]*1000. for p,t in zip(points,m.transpose(1,0,2,3))],1)
    return summarize(n,q,surf,v)

def resolve(a,v,surf,ids,points,clip,opt):
    from drape import sample_bank,contact,rotations,measure,spatial,shortest,sw
    raw=clip['mat'].copy()
    torso=raw[:,a.idx['Spine2']].astype(float)
    q=local(a,v,raw,clip['w'])
    bind=a.jp[ids]*1000.
    orig=sample_bank(bind,points)
    # Smooth inertial field at the shoulders plus gravity, expressed in the
    # local frame. Use cyclic derivatives so repeated reps join seamlessly.
    loc=position(torso,np.array([0.,1.538,-.012]))
    def smooth(x,r):return gaussian_filter1d(x,r,axis=0,mode='wrap')
    def lag(x,t):
        # Fractional delay for the heavier charm.
        f=int(t)
        return (1.-t+f)*np.roll(x,f,0)+(t-f)*np.roll(x,f+1,0)
    acc=gaussian_filter1d(loc,3.62,axis=0,order=2,mode='wrap')*900.
    force=norm(np.array([0.,-9.81,0.])-acc*.73)
    down=norm(np.einsum('tji,tj->ti',torso[:,:3,:3],lag(force,2.89)))
    down=norm(smooth(down,1.83))
    free=np.minimum(np.arange(42),np.arange(41,-1,-1))
    free=np.r_[sw(1.-free/14.),1.]
    w=1.32+.39*(1.-free)+6.7*(free==0.)
    w[-1]=2.89
    drift=down-np.array([0.,-1.,0.])
    drift[:,2]=np.maximum(drift[:,2],-.011)
    drift[:,1]*=.72
    amp=np.array([93.,64.,76.])*opt.motion
    target=bind+drift[:,None]*amp*free[None,:,None]
    # Inertia in the moving chest's plane. A strictly downward swing
    # would send the pendant inside a raised sternum during an incline.
    gravity=norm(lag(down,1.03))
    gravity[:,2]=np.maximum(gravity[:,2],.003)
    gravity=norm(gravity)
    pt=np.broadcast_to(np.array([0.,-1.,0.]),gravity.shape)
    swing=Rotation.from_matrix(shortest(pt,gravity)).as_rotvec()
    charm=rotvec(swing*np.array([.82,.55,.71]))
    p=np.broadcast_to(bind,target.shape).copy()
    slack=np.full((len(p),43),.73)
    slack[:,-1]=1.12
    for it in range(opt.iters):
        R=rotations(bind,p,charm)
        cm=contact(q,surf,orig,p,R)
        if it>=5:
            slack+=.34*sw((.45-cm[:,:,0])/.529)
            slack=smooth(np.minimum(slack,3.2),1.96)
        result=spatial(bind,p,target,w,cm,slack,True,765.)
        rate=.65 if it<6 else .34
        p+=rate*(result-p)
        p=smooth(p,.81)
        if it%4==0:
            print('chain',it,'peak offset',round(np.linalg.norm(p-bind,axis=2).max(),2),'min',round(cm[:,:,0].min(),3),'extension',round(np.abs(measure(p)-measure(bind)).max(),3),flush=True)
    p=smooth(p,.88)
    # Contact projection using the full rings. The coarser angular support
    # overestimates the clearance at sharp turns around the collarbone.
    full=[x-y for x,y in zip(points,bind)]
    for j in range(4):
        R=rotations(bind,p,charm)
        cm=contact(q,surf,full,p,R)
        print('full check',j,round(cm[:,:,0].min(),4),flush=True)
        if cm[:,:,0].min()>.038:break
        limits=np.maximum(0.,.29-cm[:,:,0])
        # One-sided normal corrections. Keep neighbours joined and feather
        # both in space and in time before the second surface evaluation.
        dx=limits[...,None]*cm[:,:,1:]
        dx[:,1:41]+=.19*(dx[:,:40]+dx[:,2:42])
        dx[:,42]+=.45*(dx[:,0]+dx[:,41])
        p+=smooth(dx,1.3)*.94
    R=rotations(bind,p,charm)
    x=np.tile(np.eye(4),(len(p),43,1,1))
    x[:,:,:3,:3]=R
    x[:,:,:3,3]=(p-(R@bind[None,:,:,None])[...,0])/1.e3
    raw[:,ids]=torso[:,None]@x
    print('final local mm range',np.ptp(p[:,-1],axis=0).round(2),'max extension',np.abs(measure(p)-measure(bind)).max().round(2),'peak offset',np.linalg.norm(p-bind,axis=2).max().round(2),'max step',np.linalg.norm(np.roll(p,1,0)-p,axis=-1).max().round(2),flush=True)
    clip['mat']=raw
    return clip

def run(opt):
    set_num_threads(10);torch.set_num_threads(4)
    who=PAIR[0]
    a=ready(who,opt.tag)
    ids,points=get_links(a)
    ix,surf=coordinates(a)
    v=Skin(a,ix,normals=False,device='cpu')
    print('sizes',len(ix),len(points[0]),len(points[-1]),flush=True)
    src=W/'perform'/opt.cap/who
    start=time.monotonic()
    data={}
    for slug in opt.only or [t.slug for t in programs[who]]+['switch']:
        clip=dict(np.load(src/(slug+'.npz')))
        if opt.dest:
            clip=resolve(a,v,surf,ids,points,clip,opt)
            base=W/'perform'/opt.dest/who
            base.mkdir(parents=True,exist_ok=True)
            np.savez(base/(slug+'.npz'),**clip)
        dist=review(a,v,surf,ids,points,clip,opt.stride)
        data[slug]=dist
        print(slug,'link minima',dist.min(0).round(1),'peak per link',round(float(dist.min()),3),'charm',np.percentile(dist[:,-1],[0,50,100]).round(2),'elapsed',round(time.monotonic()-start,2),flush=True)
    np.savez(W/'metrics'/f'{who}-{opt.tag}-{opt.dest or opt.cap}-chain-{opt.stride}.npz',**data)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('cap')
    p.add_argument('--dest')
    p.add_argument('--iters',type=int,default=16)
    p.add_argument('--motion',type=float,default=1.)
    p.add_argument('--only',nargs='+')
    p.add_argument('--stride',type=int,default=12)
    run(p.parse_args())
