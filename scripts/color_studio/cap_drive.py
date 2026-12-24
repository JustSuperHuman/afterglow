"""Fit a conservative scapular and arm adjustment to the measured sleeve.
The desired rotations are offline landmarks. Two continuous functions of
the already available mirrored coordinates are sufficient for arbitrary
playback order. No extra key shapes and no rotation of the hand about a
misaligned elbow axis.
"""
from arm_local import *
from threadpoolctl import threadpool_limits

def goals(X,rows,at):
    target=np.zeros((*X.shape[:2],6))
    conf=np.zeros(X.shape[:2])
    basis=[]
    for s,i,j,f,vec in rows:
        u=np.arange(i-f,j+f+1,dtype=int)
        t=step(np.clip((u-i+f)/f,0.,1.))*step(np.clip((j+f-u)/f,0.,1.))
        l='LR'.index(s)
        target[u,l]+=np.deg2rad(vec)*t[:,None]
        conf[u,l]=np.maximum(conf[u,l],1.+at*t*t)
        basis.append(u*2+l)
    return target,conf,np.unique(np.concatenate(basis))

def solve(x,width,centers,target,conf,prev,o):
    K=matrix(x,x[centers],width,1.e-5).tocsr()
    r=np.unique(K.nonzero()[0]//2)
    w=conf.ravel()
    ix=2*prev[:,None]+np.arange(2)
    nxt=np.argsort(prev)
    past=K[ix.ravel()]
    vel=K-past
    acc=past+K[(2*nxt[:,None]+np.arange(2)).ravel()]-2*K
    b=K.T@(w[:,None]*target.reshape(-1,4))
    A=K.T@sp.diags(w+o.quiet)@K+o.speed*(vel.T@vel)+o.acc*(acc.T@acc)
    A=A.toarray()
    A[np.diag_indices_from(A)]+=o.ridge
    v=np.linalg.solve(A,b)
    D=(K@v).reshape(target.shape)
    E=D+D[prev[prev]]-2*D[prev]
    error=(D-target)[conf>o.weight*.7]
    print('support',len(r),'kernels',len(centers),'peak coef',round(float(abs(v).max()),4),'peak error',np.rad2deg(abs(error).max(0)).round(2),
        'turn',np.rad2deg(abs(D).max((0,1))).round(2),'acc',np.rad2deg(abs(E).max((0,1))).round(2),flush=True)
    assert abs(v).max()<=4.
    return np.c_[v,width,x[centers]].tolist(),D

def fit(a,o):
    p=read(a,o.field)
    bank=Reader(a,o.bank)
    X=np.load(W/'test'/o.bank/(a.who+'-x.npy')).astype(float)
    Y=np.load(W/'test'/o.bank/(a.who+'-y.npy')).astype(float)
    if o.bank!=o.reference:
        prev=np.load(W/'test'/o.reference/(a.who+'-y.npy')).astype(float)
    else:prev=Y
    config=json.loads((W/'work'/(o.plan+'.json')).read_text())[a.who]
    goal,conf,idx=goals(X,config,o.weight)
    adj=bank.adjacent()
    # Arm parameters are expressed as the exponential of the sum of the
    # unclamped response and smooth support layers. Compose first.
    Q=np.zeros((*goal.shape[:2],4))
    rot=rotvec(goal[:,:,2:5])@rotvec(prev[:,:,:3])
    Q[:,:,:3]=Rotation.from_matrix(rot.reshape(-1,3,3)).as_rotvec().reshape(*X.shape[:2],3)-prev[:,:,:3]
    plane=np.zeros_like(Q)
    plane[:,:,0]=goal[:,:,5]
    plane[:,:,2:]=goal[:,:,:2]
    layer=p['plane']
    controls=[]
    for mode,wanted,metric,cap in [('move',Q,p['settle'][0]['metric'],.94),('frame',plane,layer['metric'],layer['cap'])]:
        X0=X*np.array(metric)
        speed=np.linalg.norm(X0[np.argsort(adj)]-X0[adj],axis=2).ravel()[idx]*.5
        width=np.clip(o.base+o.range*speed,o.base,o.radius)
        ratio=np.clip(wanted/cap,-.94,.94)
        table,D=solve(X0.reshape(-1,51),width,idx,cap*np.arctanh(ratio),conf,adj,o)
        if mode=='move':p['settle'].append(dict(metric=metric,cap=cap,map=table))
        else:layer['map'].extend(table)
        controls.append(cap*np.tanh(D/cap))
    V=np.concatenate(controls,axis=-1)
    effect=abs(V).max((1,2))
    print('active rows',[(m,int((effect>m).sum()))for m in [1.e-6,.00015,.001,.01,.05]],flush=True)
    for side,i,j,f,v in config:
        ix=(i+j)//2;d=V[ix,'LR'.index(side)]
        print(side,i,j,'actual',np.rad2deg(d[[6,7,0,1,2,4]]).round(2),'goal',v,flush=True)
    path=W/'work'/o.dest;path.mkdir(exist_ok=True,parents=True)
    file=path/(a.who+'-arms.json')
    assert not file.exists()
    file.write_text(json.dumps(p,separators=(',',':'),allow_nan=False))
    np.savez(path/(a.who+'-fit.npz'),centers=idx,shift=V.astype('f'))
    d=np.load(W/'metrics'/(a.who+'-'+o.risk+'.npz'))
    r=np.union1d(np.r_[d['rows'],idx//2],np.flatnonzero(effect>o.threshold))
    np.savez(W/'metrics'/(a.who+'-'+o.dest+'-cap.npz'),rows=r)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest');p.add_argument('--field',default='reach181')
    p.add_argument('--bank',default='set181');p.add_argument('--reference',default='set181')
    p.add_argument('--risk',default='figure177-set181-mini181')
    p.add_argument('--plan',required=True)
    p.add_argument('--who',choices=PAIR,nargs='+',default=['ms-color'])
    for k,v in dict(weight=65.,quiet=.29,acc=43.,speed=2.75,ridge=.085,base=.41,radius=.887,range=2.42,threshold=.00015).items():
        p.add_argument('--'+k,type=float,default=v)
    o=p.parse_args()
    with threadpool_limits(1,user_api='blas'):
        for w in o.who:fit(Model(w,'trial52',weld=False),o)

