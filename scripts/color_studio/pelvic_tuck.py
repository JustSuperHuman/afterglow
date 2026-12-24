"""Smooth, mirrored corrective rotations for the most compressed hip and
spine combinations. Keep the palm trajectory close by sharing the motion
among pelvis, lumbar, thoracic and cervical controls.
"""
from fold_lab import *
from arm_local import matrix
from scipy.spatial.distance import cdist
from scipy.optimize import least_squares

def cache(a,o):
    path=W/'work'/'pelvis157'
    path.mkdir(exist_ok=True,parents=True)
    f=path/f'{a.who}-{o.source}-{o.foot}.npz'
    if f.exists():return dict(np.load(f))
    reader=Reader(a,o.source)
    foot=stride_space.read(a,o.foot)
    blocks=[]
    for i in range(0,len(reader.store),1250):
        m=aligned(a,reader.matrices(slice(i,i+1250)),foot)
        x,g=trunk_field.inputs(a,m)
        blocks.append((x.astype('f'),g.astype('f')))
    x,g=map(np.concatenate,zip(*blocks))
    data=dict(X=x,gate=g,prev=reader.adjacent())
    np.savez(f,**data)
    return data
def centers(who):
    data={
        'mr-color':[
          (2850,.93,4.6,8.,7.6,5.8),
          (2913,.93,4.,6.,6.,5.),
          (18900,.88,2.,6.2,6.5,5.8),
          (18905,.88,1.8,5.3,5.5,5.),
          (24884,1.05,17.8,7.5,3.9,1.6),
          (24892,1.05,24.4,9.8,5.3,1.9),
          (24896,1.05,22.3,8.9,4.5,1.7),
          (24900,1.05,15.2,6.8,3.5,1.5),
          (65476,.85,1.6,2.7,2.7,2.2)],
        'ms-color':[
          (2850,1.03,11.,12.7,11.9,8.7),
          (2913,1.03,9.,10.8,10.,8.2),
          (18900,.90,2.,6.6,6.8,6.1),
          (18905,.90,1.8,5.6,5.8,5.1),
          (24823,.92,6.,2.5,1.8,.9),
          (24884,1.06,10.4,5.,2.6,1.),
          (24892,1.06,15.8,6.8,3.2,1.7),
          (24898,1.06,15.3,6.5,3.2,1.5),
          (24905,1.06,9.6,4.5,2.7,1.4),
          (25416,.65,1.25,2.4,2.4,1.7),
          (62113,.75,1.2,1.6,1.6,1.4)]}
    return np.asarray(data[who])
def fit(a,o,data,z):
    cap=o.cap
    X=data['X'];g=data['gate'];prev=data['prev'];nxt=np.argsort(prev)
    metric=np.repeat([.55,.49,.55,.43,.69,.38,.38,.64,.38,.38],3)
    feat=X*metric
    r=z[:,0].astype(int);width=z[:,1]*o.radius
    A=feat[r,0]
    K=matrix(feat.reshape(-1,feat.shape[-1]),A,width)
    Z=K.toarray().reshape(len(X),2,len(A))
    target=-np.deg2rad(z[:,2:])
    # Radial fields are bounded in angular space before the two mirrored
    # evaluations are averaged. No single support can lift a hip arbitrarily.
    def profile(k):
        return cap*np.tanh(k/cap)
    V=np.flatnonzero(np.max(Z,axis=(1,2))>1e-6)
    R=np.unique(np.r_[V,prev[V],nxt[V]])
    proj=lambda B:profile(Z[R]@B).mean(1)*g[R,None]
    h=np.zeros((len(g),4));idx=np.searchsorted(R,r)
    def residual(v):
        B=v.reshape(len(A),-1)
        part=proj(B)
        h[R]=part
        s=h[prev[R]]-part
        acc=s+h[nxt[R]]-part
        return np.concatenate([ (part[idx]-target).ravel()*21.,v*o.ridge,
                      s.ravel()*o.speed,acc.ravel()*o.acc,part.ravel()*.08])
    initial=np.linalg.lstsq(Z[r].mean(1)*g[r,None],target,rcond=.001)[0]
    u=least_squares(residual,np.clip(initial.ravel(),-2.95,2.95),bounds=(-3.2,3.2),max_nfev=34,ftol=2.e-7).x.reshape(len(A),4)
    h[R]=proj(u)
    print('centers',len(A),'peak',abs(u).max(),'changed',len(V),'extent',np.rad2deg(abs(h).max(0)).round(2),'speed',np.rad2deg(abs(h-h[prev]).max(0)).round(2),'acc',np.rad2deg(abs(h[prev]+h[nxt]-2*h).max(0)).round(2),flush=True)
    print('fit at landmarks',np.c_[r,np.rad2deg(h[r]).round(2)].tolist(),flush=True)
    rule=dict(metric=metric.tolist(),cap=cap,map=np.c_[u,width,A].tolist())
    return rule,h
def test(a,o,data,rule,h):
    net=trunk_field.read(a,o.trunk)
    net.setdefault('settle',[]).append(rule)
    where=W/'work'/o.dest;where.mkdir(exist_ok=True,parents=True)
    fitname=where/(a.who+'-trunk.json')
    assert not fitname.exists()
    fitname.write_text(json.dumps(net,allow_nan=False,separators=(',',':')))
    reader=Reader(a,o.source)
    ft=stride_space.read(a,o.foot)
    F=Folds(a)
    dilate=np.flatnonzero(abs(h).max(1)>1.e-6)
    if o.focus:
        windows=np.array([[2795,2970],[17865,17992],[18850,18962],[24765,24980],[25315,25452],[62106,62124],[65467,65495]])
        test=np.zeros(len(h),bool)
        for lo,hi in windows:test[lo:hi+1]=True
        dilate=dilate[test[dilate]]
    groups=np.split(dilate,1+np.flatnonzero(np.diff(dilate)>1))
    print('action',[(int(r.min()),int(r.max()),round(float(np.rad2deg(abs(h[r]).max())),2))for r in groups if abs(h[r]).max()>.001],flush=True)
    stats=[]
    y0=Reader(a,'set150')
    runs=[]
    for i in range(0,len(dilate),96):
        rows=dilate[i:i+96]
        src=aligned(a,reader.matrices(rows),ft)
        q=targets(a,src,net)
        y=orientate(a,src,q,net,ft)
        k=F.count(y)
        if i%960==0:print(i,'/',len(dilate),'active',flush=True)
        stats.append(k)
        orig=orientate(a,src,targets(a,src,trunk_field.read(a,o.trunk)),net,ft)
        p=position(y,a.jp);b=position(orig,a.jp)
        ids=[a.idx[j] for j in ['Head','Spine2','LeftHand','RightHand','LeftLeg','RightLeg','LeftFoot','RightFoot']]
        runs.append((p-b)[:,ids]*1.e3)
    stats=np.concatenate(stats)
    runs=np.concatenate(runs)
    print('max motion head, back, hand, leg, foot',np.linalg.norm(runs,axis=-1).max(0).round(2),flush=True)
    np.savez( where/(a.who+'-sweep.npz'),rows=dilate,motion=runs,stats=stats,h=h)
    print('all contacts',int(np.sum(stats[:,0]>0)),int(stats[:,0].sum()),'>75mm',int(np.sum(stats[:,1]>0)),int(stats[:,1].sum()),flush=True)
    print('rows',np.c_[dilate,stats[:,:4]][stats[:,0]>0].tolist(),flush=True)

def solve(o):
    a=ready(o.who,o.tag)
    d=cache(a,o)
    z=centers(a.who)if not o.recipe else np.array(json.loads((W/'test'/(o.recipe+'.json')).read_text())[a.who])
    rule,h=fit(a,o,d,z)
    test(a,o,d,rule,h)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who',choices=PAIR);p.add_argument('dest')
    p.add_argument('--recipe');p.add_argument('--focus',action='store_true')
    p.add_argument('--source',default='dense0');p.add_argument('--tag',default='raised152')
    p.add_argument('--foot',default='line144');p.add_argument('--trunk',default='field57')
    for key,v in dict(ridge=.147,speed=2.,acc=6.42,cap=.993,radius=1.).items():p.add_argument('--'+key,type=float,default=v)
    set_num_threads(3);torch.set_num_threads(3)
    solve(p.parse_args())
