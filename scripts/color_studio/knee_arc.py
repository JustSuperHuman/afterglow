"""Capture calibrated knee-pole trajectories. Keep the planted ankle fixed.
The runtime curve reads only 39 mirrored kinematic descriptors and a compact
Wendland interpolation. No training sequence identity enters the rig.
"""
from femur_lab import *
from arm_local import matrix
from scipy.spatial.distance import cdist

def stimuli(a,o,foot):
    name=W/'work'/'knee_arc'
    name.mkdir(parents=True,exist_ok=True)
    path=name/f'{a.who}-{o.trunk}-{o.foot}.npz'
    if path.exists():return dict(np.load(path))
    src=Reader(a,'dense0')
    blocks=[]
    for i in range(0,len(src.store),760):
        m=prepare(a,src.matrices(slice(i,i+760)),foot,o.trunk)
        B=m[:,a.idx['Hips'],:3,:3]
        H=np.stack([step_arc.joints(a,m,s)[0].transpose(1,0,2)for s in SIDES],1)
        X=step_arc.factors(a,m)*foot['cross']['metric']
        z=step_arc.out(a,m,foot['cross'])
        blocks.append((X,z,H,B))
        if i%15200==0:print(a.who,'acquired',i,flush=True)
    X,z,H,B=map(np.concatenate,zip(*blocks))
    d=dict(X=X,z=z,H=H,B=B,prev=src.adjacent())
    np.savez(path,**d)
    return d

def solve(a,o,d,foot):
    z=np.array(json.loads((W/'test'/(o.recipe+'.json')).read_text())[a.who])
    X=d['X'];base=d['z']
    row=z[:,0].astype(int);side=z[:,1].astype(int);width=z[:,2]
    target=np.deg2rad(z[:,3])
    Z=X[row,side]
    K=matrix(X.reshape(-1,X.shape[-1]),Z,width).toarray().reshape(len(X),2,-1)
    ids=np.flatnonzero(K.max((1,2))>2.e-7)
    prev=d['prev'];nxt=np.argsort(prev)
    back=K[prev]-K;forward=K[nxt]-K
    # Penalise velocity and acceleration as well as distortion of the paths
    # on the rest of the training tracks. Bound poles in angle space.
    limit=foot['cross']['limit'][3]
    y0=base[:,:,3]
    f0=np.arctanh((y0/limit).clip(-.999999999,.999999999))
    col=K[row,side]
    m=len(z)
    size=len(X)*2
    s=K.reshape(size,m)
    def gram(x):
        v=x.reshape(size,m)
        return v.T@v
    slope=np.maximum(1.-(y0/limit)**2,.16)[...,None]
    w=np.arange(len(X))
    Q=gram(K*slope)*.035+gram(back*slope)*o.speed**2+gram((back+forward)*slope)*o.acc**2
    Q+=np.eye(m)*o.ridge
    # Gauss-Newton projection onto requested pole angles. Bias each side by
    # its distance to the dynamic turn cap on that training pose.
    f=f0[row,side]
    u=np.zeros(m)
    for _ in range(8):
        v=np.tanh(f+col@u)
        J=col*(1.-v*v)[:,None]
        g=target/limit-v+np.tanh(f)+J@u
        u=np.linalg.solve(J.T@J*32.**2+Q,J.T@g*32.**2)
    assert np.max(abs(u))<3.9,u
    rows=np.zeros((m,45))
    rows[:,3]=u;rows[:,5]=width;rows[:,6:]=Z
    foot['cross']['table']+=rows.tolist()
    delta=limit*(np.tanh(f0+K@u)-np.tanh(f0))
    print('count',len(ids),'max weight',np.max(abs(u)).round(3),'deg, speed, acc',
        np.degrees([abs(delta).max(),abs(delta-delta[prev]).max(),abs(delta[nxt]+delta[prev]-2*delta).max()]).round(2),flush=True)
    print('landmarks',np.c_[row,np.degrees(delta[row,side]).round(2)].tolist(),flush=True)
    deltaMM=np.zeros((len(X),2,3))
    for j in range(2):
        P=d['H'][ids,j].transpose(1,0,2)
        B=d['B'][ids]
        q=base[ids,j].copy()
        b0,p0,*_=step_arc.lift(P,B,j,q)
        q[:,3]+=delta[ids,j]
        b,p,*_=step_arc.lift(P,B,j,q)
        assert abs(b-b0).max()<1.e-6
        deltaMM[ids,j]=p-p0
    mag=lambda m:np.linalg.norm(m,axis=-1)
    user=mag(deltaMM).max(1)
    print('knee mm',user.max().round(2),'speed',mag(deltaMM-deltaMM[prev]).max().round(2),'accel',mag(deltaMM[prev]+deltaMM[nxt]-2.*deltaMM).max().round(2),flush=True)
    root=W/'work'/o.dest;root.mkdir(exist_ok=True,parents=True)
    path=root/(a.who+'-footing.json')
    assert not path.exists(),path
    path.write_text(json.dumps(foot,allow_nan=False,separators=(',',':')))
    ids=np.flatnonzero(user>o.check)
    if not len(ids):return
    print('checking',len(ids),'intervals',[(int(t[0]),int(t[-1]),round(float(user[t].max()),2))for t in np.split(ids,np.flatnonzero(np.diff(ids)>1)+1)if user[t].max()>2.8][:18],flush=True)
    surf=Folds(a)
    src=Reader(a,'dense0')
    stats=[]
    mark=time.monotonic()
    orig=stride_space.read(a,o.foot)
    for i in range(0,len(ids),64):
        r=ids[i:i+64]
        x=prepare(a,src.matrices(r),orig,o.trunk)
        actual=step_arc.out(a,x,foot['cross'])
        assert abs(actual[...,3]-base[r,:,3]-delta[r]).max()<1.e-5
        y=apply(a,x,foot,actual)
        b=apply(a,x,orig,base[r])
        k=surf.count(y,48.)
        ix=[a.idx[s+t]for s in SIDES for t in ['Foot','ToeBase']]
        e=mag(position(y[:,ix],a.jp[ix])-position(b[:,ix],a.jp[ix]))*1000.
        stats.append((e,k))
    e,k=map(np.concatenate,zip(*stats))
    np.savez(root/(a.who+'-arc.npz'),ids=ids,delta=delta,dK=deltaMM,stats=k,feet=e)
    print('sec',round(time.monotonic()-mark,1),'foot changes (mm)',e.max(0).round(2),'peak when supporting',e[d['H'][ids,:,-1,1].repeat(2,axis=1)<160].max(initial=0.).round(3),flush=True)
    hit=k[:,0]>0
    print('remaining',int(hit.sum()),k[hit,:2].sum(0),'rows',np.c_[ids,k[:,[0,1,3]]][hit].tolist()[:60],flush=True)

def main(o):
    for who in o.who:
        a=Model(who,o.tag)
        foot=stride_space.read(a,o.foot)
        data=stimuli(a,o,foot)
        if o.makeonly:continue
        solve(a,o,data,foot)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--who',choices=PAIR,nargs='+',default=PAIR)
    p.add_argument('--trunk',default='arc162');p.add_argument('--foot',default='line160')
    p.add_argument('--tag',default='pilotRig169')
    p.add_argument('--makeonly',action='store_true')
    p.add_argument('--recipe');p.add_argument('--dest')
    p.add_argument('--speed',default=3.,type=float)
    p.add_argument('--acc',default=12.,type=float)
    p.add_argument('--ridge',default=.15,type=float)
    p.add_argument('--check',default=.08,type=float)
    set_num_threads(4);torch.set_num_threads(3)
    with threadpool_limits(1,user_api='blas'):main(p.parse_args())
