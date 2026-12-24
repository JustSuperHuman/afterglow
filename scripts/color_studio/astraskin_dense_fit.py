"""An additive response of the existing soft-tissue keys. No motion or bind edits."""
from astraskin_dense_clear import *
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

def fit_gate(d,p,weight=60.,ridge=.00032):
    # Minimize general motion, strongly penalize spill into studio exercises.
    # The projection is evaluated over every dense pose. No playback logic.
    anchor=15601 if p.kind=='nape' else 57118
    F=d.bank
    U=d.staged
    center=F[anchor]
    n=len(F)
    A=F.T@F/n+weight*U.T@U/len(U)+np.eye(F.shape[1])*ridge
    x=np.linalg.solve(A,center)
    x/=center@x
    idx=np.argsort(abs(F@x))[-28:]
    for i in range(4):
        y=F@x
        overload=np.maximum(np.abs(y)-.35,0.)
        # Keep both signs bounded where motion is unrelated to the contact.
        flip=np.maximum(-.20-y,0.)
        P=overload*12.+flip*42.
        P[abs(np.arange(n)-anchor)<20]=0.
        alt=np.linalg.solve(A+(F.T*P)@F/n,center)
        x=.67*alt/(center@alt)+.33*x
    y=F@x
    r=np.r_[0,5,50,95,99,99.9,100]
    print(p.kind,'gate bank',np.percentile(y,r).round(4),'target',y[p.rows].round(3),
          'workout',np.percentile(U@x,[0,50,100]).round(4),'key range',np.array([x.min(),x.max()]).round(3),flush=True)
    return x

def gaussian(q,c,r):
    u=length((q-np.asarray(c))/np.asarray(r))
    return np.exp(-.5*u*u)*step((3.45-u)/1.26)
def offsets(p,opt):
    b=p.b
    x,y,z=b.T
    if p.kind=='chest':
        amount=gaussian(b,[-79.,1462.3,106.],[22,16,17])
        blend=step((x+125.)/17.)*step((-x-31.)/20.)*step((1512.-y)/21.)*step((y-1418.)/20.)
        direction=norm(np.array([.036,-.94,-.37]))
        return (opt.chest*blend*amount)[:,None]*direction
    nape=(gaussian(b,[-38.,1543.,-48.],[37.,26.,34.])+
          .712*gaussian(b,[36.,1547.,-45.],[31.,26.,31.]))
    nape*=step((99.-abs(x))/32.)*step((y-1471.)/29.)*step((1613.-y)/37.)*step((-z-1.)/28.)
    occ=(gaussian(b,[-35.,1637.,-43.],[38.,24.,37.])+
         .72*gaussian(b,[35.,1638.,-38.],[32.,23.,34.]))
    occ*=step((82.-abs(x))/27.)*step((y-1587.)/29.)*step((1682.-y)/28.)*step((-z-0.)/24.)
    lower=norm(np.array([-.035,-opt.pitch,1.]))
    upper=norm(np.array([.027,.89,.65]))
    return (opt.nape*nape)[:,None]*lower+(opt.occ*occ)[:,None]*upper

def shifted(q,R,gate,d):
    return q+gate[:,None,None]*np.einsum('bvij,vj->bvi',R,d)
def cross_details(p,q,surf):
    out=[]
    for j,v in enumerate(q):
        e,f=surf.pairs(v)
        if len(e):
            dist=length(p.b[e].mean(1)-p.b[f].mean(1))
            idx=np.argmax(dist)
            out.append((j,len(e),round(float(dist[idx]),1),
                        np.rint(p.b[e[idx]].mean(0)).astype(int).tolist(),
                        np.rint(p.b[f[idx]].mean(0)).astype(int).tolist()))
    return out
def strains(p,q,n,change):
    f=p.faces
    mask=(length(change[f])>.002).any(1)
    f=f[mask]
    i,j,k=f.T
    cr=lambda q:np.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
    bind=cr(p.b[None])
    t=cr(q)
    signed=(t*norm(n[:,i]+n[:,j]+n[:,k])).sum(2)/np.maximum(length(bind),1.e-8)
    used=length(bind[0])>.15
    x=signed[:,used]
    idx=np.unravel_index(np.argmin(x),x.shape)
    b=p.b[f[used][idx[1]]].mean(0)
    print('signed area',np.percentile(x,[0,.5,99.5,100]).round(3),'flips',np.count_nonzero(x<0.),
          'peak',idx[0],b.round().astype(int).tolist(),flush=True)
def stage_test(a,p,d,opt):
    q,n,R=current(a,p,d)
    gate=fit_gate(d,p,opt.keep,opt.ridge)
    strength=d.w[:,p.cols]@gate
    field=offsets(p,opt)
    surf=Surface(p.b,p.faces)
    print('field',np.count_nonzero(length(field)>.0001),'active, peak',round(float(length(field).max()),3),flush=True)
    variants=[(0.,0.),(1.,1.)]
    if p.kind=='nape' and opt.range:variants.extend([(1.10,0.),(.98,1.32),(.82,1.83),(.96,.58)])
    if p.kind=='chest' and opt.range:variants.extend([(.87,0.),(.96,0.),(1.16,0.)])
    for u,v in variants:
        t=field*np.where((p.b[:,1]>1595.)[:,None],v,u)
        alt=shifted(q,R,strength,t)
        crossing=cross_details(p,alt,surf)
        gap=nearest(p,alt)[2].min(1)
        print('trial',u,v,'gap',gap.round(2),'hits',[(int(d.rows[r]),c,m)for r,c,m,x,y in crossing],flush=True)
        if crossing:print('worst',max(crossing,key=lambda t:t[1]))
        strains(p,alt,n,field)
    return field,gate

def run():
    u=argparse.ArgumentParser()
    u.add_argument('tag')
    u.add_argument('kinds',nargs='+',choices=['nape','chest'])
    u.add_argument('--range',action='store_true')
    for key,value in [('nape',7.8),('chest',2.03),('occ',1.58),('pitch',.599),('keep',60.),('ridge',.00032)]:
        u.add_argument('--'+key,type=float,default=value)
    o=u.parse_args()
    a=ready('mr-color',o.tag)
    for kind in o.kinds:
        p=region(a,kind)
        d=dense(a,p)
        field,gate=stage_test(a,p,d,o)
if __name__=='__main__':run()
