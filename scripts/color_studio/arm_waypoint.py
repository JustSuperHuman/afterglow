"""Guide the arms around an obstruction before fitting the contact shell.
Waypoints are only used during calibration. The exported controls are
compact functions of signed, mirrored bone geometry at the current pose.
"""
from arm_local import *
import arm_guard,arm_flow
from arm_peak import normguard
from threadpoolctl import threadpool_limits

def layout(a):
    # Minimum motions of wrist, elbow, palm in a thoracic coordinate system.
    # Units are mm. Each event gives the passage around one obstacle, not
    # timing information for the player. Solutions are verified on both sides.
    if a.who=='mr-color':return [
        (47046.7,2.15,{'LH':(81,-6,-12),'LP':(110,-10,-18),'RE':(-55,1,24),'RH':(-11,-4,30)}),
        (52108.7,2.62,{'RH':(22,12,-138),'RP':(46,25,-175),'RE':(-17,1,-45)}),
        (52112.8,1.95,{'RH':(-52,3,-26),'RP':(-52,0,-26),'RE':(-39,3,-12)}),
        (60882.9,2.6,{'LH':(76,1,0),'LP':(82,1,0),'RH':(-74,1,0),'RP':(-81,1,0)}),
        (60990.2,2.6,{'LH':(38,1,0),'RH':(-38,1,0)})]
    return [
        (54503.4,2.78,{'LH':(91,0,4),'LP':(114,0,6),'RH':(-94,0,-4),'RP':(-118,0,-6)}),
        (54517.5,2.83,{'LH':(68,6,21),'LP':(87,5,27),'RH':(-66,-6,-21),'RP':(-86,-5,-27)}),
        (54576.,4.1,{'LH':(5,-25,-68),'LP':(16,-31,-82),'RH':(-3,16,61),'RP':(-7,17,63),'RE':(-12,16,27)}),
        (60881.9,2.63,{'LH':(66,1,0),'LP':(87,1,0),'RH':(-66,1,0),'RP':(-87,1,0)}),
        (47047.8,2.25,{'LH':(55,-2,-10),'LP':(68,-3,-19),'RE':(-26,2,18),'RH':(-6,-5,25)})]

def guide(a,o):
    if o.layout:
        return json.loads((W/'work'/(o.layout+'.json')).read_text())[a.who]
    return layout(a)

def prompts(a,o):
    g={}
    for at,width,shifts in guide(a,o):
        for row in range(int(at-width*2.46),int(at+width*2.46)+1):
            h=np.exp(-.5*((row-at)/width)**2)
            for code,change in shifts.items():
                y=g.setdefault((row,'LR'.index(code[0]),'EHP'.index(code[1])),np.zeros(3))
                y+=h*np.asarray(change)
    return g

def aim(table,active,basis,K):
    if not table:return sp.csr_matrix((0,K.shape[1]*4)),np.zeros(0)
    row,side,pt=np.array(list(table)).T
    i=np.searchsorted(active,row)
    assert np.array_equal(active[i],row)
    b=basis[i,side,:9].reshape(-1,3,3,4)[np.arange(len(i)),pt]
    goal=np.array(list(table.values()))*np.array([.85,.66,.62])[pt,None]
    goal[side==1,0]*=-1.
    K=K[row*2+side]
    ii=np.repeat(np.arange(len(row)),np.diff(K.indptr))
    T=sp.bsr_matrix((K.data[:,None,None]*b[ii],K.indices,K.indptr),
        shape=(3*len(row),K.shape[1]*4)).tocsr()
    return T,goal.ravel()

def basis_set(a,o,bank,prev,wall,table,X,Y,delta):
    m=weights()
    if o.tuned:
        m[:6]*=1.21;m[6:15]*=.88;m[30:]*=1.12
    x=X.reshape(-1,len(m))*m
    ids=set(2*r+j for r,j,p in table)
    nxt=np.argsort(prev)
    impact=np.zeros(Y.shape[:2],bool)
    np.logical_or.at(impact,wall['rows'],np.linalg.norm(wall['J'],axis=-1)>12.)
    if o.peaks>0:impact|=arm_flow.priorities(delta,prev,o)>.001
    if o.focus:
        q=np.arange(len(X))
        near=np.min(abs(q[:,None]-np.array(o.focus)[None,:]),axis=1)<=o.window
        impact&=near[:,None]
    impact.ravel()[list(ids)]=True
    for i in range(o.trail):impact=impact|impact[prev]|impact[nxt]
    idx=np.flatnonzero(impact.ravel())
    if o.skip:
        idx=idx[~np.isin(idx//2,np.array(o.skip))]
    # Denser kernels in fast movement, tighter support in crowded regions.
    V=x.reshape(X.shape)
    s=np.linalg.norm(V[nxt]-V[prev],axis=-1)*.5
    width=np.clip(s.ravel()[idx]*o.range+o.base,o.base,o.radius)
    K=matrix(x,x[idx],width,keep=1.e-5)
    active=np.unique(K.nonzero()[0]//2)
    print('centers',len(idx),'support',len(active),'entries',K.nnz,'widths',np.percentile(width,[5,50,95]),flush=True)
    return K,m,idx,x[idx],width,active

def run(a,o):
    tic=time.monotonic()
    src=Reader(a,o.source)
    bank,X,Y=load_cache(a,o)
    params=read(a,o.field)
    w=history(a,o.envelope)
    table=prompts(a,o)
    prev=src.adjacent()
    delta=arm_flow.target(a,bank,o)
    K,metric,idx,centers,width,r=basis_set(a,o,bank,prev,w,table,X,Y,delta)
    B=observations(a,src,bank,Y,X,r,o)
    Q,P=compact(K,B,r,prev,o)
    h=arm_flow.gradient(K,B,r,delta,prev,o)
    T,t=aim(table,r,B,K)
    Q=Q+(T.T@T)*o.aim
    h=h-(T.T@t)*o.aim
    rows=w['rows'];J=w['J']
    gap=w['depth']+o.edge-np.sum(J*(Y[rows]-w['guide']),axis=(1,2))
    C=design(K,J,rows)
    strength=np.linalg.norm(J,axis=(1,2))
    factor=w['wt']*o.memory**w['order']*np.minimum(1.,(strength/o.floor)**2)
    factor*=o.press/np.sqrt(np.maximum(1.,np.bincount(rows)[rows]*.42))
    if table:
        planned=np.unique([k[0] for k in table])
        # Do not push a hand along two opposing normals while guiding it
        # through a large, already interlocked contact.
        pair=np.array([('hand' in role or 'forearm' in role)for role in w['role']])
        mask=np.isin(rows,planned)&pair&(w['order']>=o.dampen)
        factor[mask]*=o.away
    if o.guard:
        g,j,d=arm_guard.axilla(a,bank,r,Y,o)
        C=sp.vstack([C,design(K,j,g)],format='csr')
        gap=np.r_[gap,d]
        factor=np.r_[factor,np.full(len(d),o.guard)]
    u=solve(Q,C,gap,factor,o,h)
    if o.peak_weight:
        for _ in range(o.rounds):
            peak=normguard(K,B,r,delta,prev,u,o.peak_mm,o.peak_weight,o.peak_count)
            if peak is not None:u=solve(Q,C,gap,factor,o,h,peak,u)
    val=u.reshape(-1,4)
    moment=(P@u).reshape(len(r),2,-1)
    total=np.zeros((*Y.shape[:2],B.shape[2]))
    total[r]=moment
    arm_flow.report(delta,total,prev)
    for at,size,changes in guide(a,o):
        vec=total[round(at),:,:9].reshape(2,3,3)/np.array([.85,.66,.62])[None,:,None]
        vec[1,:,0]*=-1.
        print('landmarks',at,[(key,vec['LR'.index(key[0]),'EHP'.index(key[1])].round(1).tolist())for key in changes],flush=True)
    # Adjacent basis values are positively correlated. Penalizing the raw
    # amplitudes keeps unrelated poses in the tails of the support stable.
    assert abs(val).max()<5. and np.isfinite(val).all()
    shift=(K@val).reshape(Y.shape)
    change=np.abs(shift).max((1,2))
    print('peak amplitude radians',abs(val).max(),'turn',abs(shift).max(),'points',[(t,int((change>t).sum()))for t in [1e-6,.0001,.002,.01,.1]],flush=True)
    data=np.c_[val,width,centers]
    layer=dict(metric=metric.tolist(),cap=o.cap,map=data.tolist())
    params.setdefault('settle',[]).append(layer)
    path=W/'work'/o.dest
    path.mkdir(exist_ok=True,parents=True)
    file=path/(a.who+'-arms.json')
    assert not file.exists()
    file.write_text(json.dumps(params,separators=(',',':'),allow_nan=False))
    np.savez(path/(a.who+'-fit.npz'),centers=idx,value=val,shift=shift.astype('f'))
    where=np.unique(np.r_[np.flatnonzero(change>o.risk),rows,np.array(list(table),int).reshape(-1,3)[:,0]])
    np.savez(W/'metrics'/(a.who+'-'+o.dest+'-rows.npz'),rows=where)
    print('verify',len(where),'elapsed',round(time.monotonic()-tic,1),flush=True)

def options(args=None):
    p=argparse.ArgumentParser()
    p.add_argument('dest');p.add_argument('--who',choices=PAIR,required=True)
    p.add_argument('--bank',default='set181');p.add_argument('--source',default='march177')
    p.add_argument('--field',default='reach181')
    p.add_argument('--envelope',nargs='+',default=['mini181Edge'])
    p.add_argument('--focus',type=int,nargs='+');p.add_argument('--skip',type=int,nargs='+')
    p.add_argument('--layout')
    p.add_argument('--tuned',action='store_true')
    for k,v in dict(radius=.654,base=.297,range=1.35,trail=5,window=15,aim=2.63,press=55.,edge=4.27,away=.024,
                    dampen=0,memory=.51,floor=68.,lever=120.,shift=.0058,speed=.246,acc=1.63,ridge=74.,
                    peak_mm=13.6,peak_weight=9.,peak_count=1440,rounds=1,
                    steps=3,iters=533,cap=.86,risk=.00014).items():
        p.add_argument('--'+k.replace('_','-'),type=type(v),default=v)
    arm_guard.add(p);arm_flow.arguments(p)
    p.set_defaults(guard=1.67,flow=.79,rate=.092,offset=.16,peaks=0.,threshold=22.,give=.27)
    return p.parse_args(args)

if __name__=='__main__':
    o=options()
    with threadpool_limits(1,user_api='blas'):run(Model(o.who,'trial52',weld=False),o)
