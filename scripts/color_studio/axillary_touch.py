"""Continuity across the lower pectoral border, anterior axillary wall and deltoid."""
from thorax_fit import *
from types import SimpleNamespace
from scipy.ndimage import gaussian_filter1d

class Field:
    def __init__(self,a,opt):
        self.a=a;self.o=opt
        self.names=sum([control_names(a,'Shoulder',s) for s in SIDES],[])
        self.cols=[a.names.index(k) for k in self.names]
        t=1000.*(a.hh-a.p[:,1])
        u=np.abs(a.p[:,0]*1000+3.8)
        z=a.p[:,2]*1000.
        live=(a.first<a.offsets[4])&(u<372.)&(u>54.)&(t<345.)&(t>-102.)&(z>-106.)
        ids=self.ix=np.flatnonzero(live)
        t,u,z=t[live],u[live],z[live]
        self.p=a.p[ids]*1000.
        self.sgn=np.sign(self.p[:,0])
        self.t=t;self.u=u;self.z=z
        lut=np.full(len(live),-1)
        lut[ids]=np.arange(len(ids))
        self.f=lut[a.f[live[a.f].all(1)]]
        self.op=Membrane(self.p,self.f)
        # Narrow ripples along the lower pectoral attachment and the
        # anterior fold. Operate continuously across both UV materials.
        ridge=band(t,52.,89.,152.,200.)*band(u,117.,169.,235.,279.)*band(z,-20.,38.,116.,158.)
        front=band(t,57.,128.,186.,236.)*band(u,81.,135.,176.,224.)*band(z,12.,48.,136.,166.)
        blade=band(t,114.,163.,222.,291.)*band(u,123.,148.,206.,242.)*band(z,-56.,-14.,65.,103.)
        delt=band(t,-46.,-4.,106.,159.)*band(u,144.,194.,258.,310.)*band(z,-95.,-51.,89.,128.)
        nape=band(t,-76.,-41.,3.,43.)*band(u,74.,95.,151.,198.)*band(z,-78.,-37.,46.,71.)
        self.fold=ridge
        self.front=front
        self.cap=delt
        self.nape=nape
        self.weight=np.maximum.reduce([ridge*opt.fold,front*opt.front,blade*opt.blade,delt*opt.cap,nape*opt.nape])
        self.contact=np.maximum.reduce([ridge,front*.48,delt*.79])
        line=t-145.+.44*(u-152.)
        self.ribbon=band(u,95.,141.,212.,273.)*band(t,44.,82.,181.,223.)*step((z-21.)/61.)
        self.cove=self.ribbon*bell(line,0.,30.)*bell(u,169.,43.)
        self.skin=Skin(a,ids)
    def smooth(self,q):
        o=self.o
        # Two spatial scales split broad muscular form from the highest
        # curvature residual. The filter stays on the connected surface.
        v=self.op.smooth(q,o.fine)
        wide=self.op.smooth(q,o.size)
        gain=self.weight[:,None]
        dx=(v-q)*gain*.93+(wide-v)*gain*o.broad
        if o.cove:
            # A shallow convex insertion on the front of the ribs.
            # Roll gently toward the axillary rim and taper before the arm.
            v=self.cove*o.cove
            dx+=np.column_stack([v*self.sgn*.48,v*.083,v*.98])
        if o.ribbon:
            sec=self.op.smooth(q+dx,12.)
            dx+=(sec-q-dx)*(self.ribbon*o.ribbon)[:,None]
        return dx
    def zone(self,M):
        x=self.sgn
        safe=np.ones((len(M),len(x)))
        for side,ss in zip(SIDES,(1.,-1.)):
            arm,selfarm=self.a.idx[side+'Arm'],self.a.idx[side+'ForeArm']
            v=norm(position(M[:,selfarm],self.a.jp[selfarm])-position(M[:,arm],self.a.jp[arm]))
            low=step((-v[:,1]-.39)/.51)
            front=step((v[:,2]-.32)/.63)
            inward=step((.38-v[:,0]*ss)/.54)
            risk=low*.43+(.71*front+.53)*inward
            region=(x*ss>0)*np.maximum(self.contact,step(self.weight/.55)*.675)
            safe-=self.o.preserve*risk.clip(0,1)[:,None]*region
        return safe
    def apply(self,M,q,ref):
        shift=self.smooth(q)
        # Moderate the normal change on moving regions. Filtering follows
        # the current pose and never crosses between separate skin points.
        scale=self.zone(M)
        delta=shift*scale[...,None]
        length=np.linalg.norm(delta,axis=-1,keepdims=True)
        delta*=np.minimum(1.,self.o.limit/np.maximum(length,.001))
        return delta
def run(o,field=Field,choose_poses=choose):
    torch.set_num_threads(4);set_num_threads(6)
    a,folder=start(getattr(o,'who',PAIR[0]),o.src,o.dest)
    p=field(a,o)
    M,w,strength=choose_poses(a,p,o)
    project(o,a,p,folder,M,w,strength)

def project(o,a,p,folder,M,w,strength):
    F=w[:,p.cols].astype('d')
    Fw=F.T*strength
    ridge=np.eye(len(Fw))*o.ridge*len(F)
    H=np.linalg.solve(Fw@F+ridge,Fw)
    base=p.smooth(p.p)
    cap=np.linalg.norm(base,axis=1)
    base*=np.minimum(1.,o.limit/cap.clip(.001))[:,None]
    print('neutral',len(base),len(M),np.round(np.percentile(cap,[50,90,98,100]),4),flush=True)
    U=np.zeros((len(Fw),len(base)*3),'d')
    highest=0.
    for i in range(0,len(M),12):
        sl=slice(i,i+12)
        q=to_np(p.skin.evaluate(M[sl],w[sl],False)[0])*1000.
        R=to_np(maps(a,M[sl],p.ix)).astype('d')
        target=p.apply(M[sl],q,base)
        delta=(inverse(R)@target[...,None])[...,0]-base
        U+=H[:,sl]@delta.reshape(len(q),-1)
        highest=max(highest,np.linalg.norm(target,axis=-1).max())
    change=U.reshape(len(U),-1,3)
    print('max positional change',round(highest,3),'peak key',round(np.abs(change).max(),3),flush=True)
    support=np.clip(p.weight*2.7,0.,1.)
    v0=vertex_normals(p.p,p.f)
    v1=vertex_normals(p.p+base,p.f)
    old=a.N[a.first[p.ix]]
    baseN=norm(old+(v1-v0)+.29*support[:,None]*(v0-old))-old
    new=np.zeros_like(U)
    for i in range(0,len(M),18):
        sl=slice(i,i+18)
        q,N=p.skin.evaluate(M[sl],w[sl])
        q=1000.*to_np(q)
        R=to_np(maps(a,M[sl],p.ix)).astype('d')
        r=inverse(R)
        alt=q+(R@((F[sl]@U).reshape(len(q),-1,3)+base)[...,None])[...,0]
        n0=rings(q,p.f)
        n1=rings(alt,p.f)
        dn=n1-n0+getattr(o,'geometry',.51)*support[:,None]*(n0-to_np(N))
        out=norm((r@(to_np(N)+dn)[...,None])[...,0])
        previous=old+(w[sl]@to_np(p.skin.fields[1])).reshape(len(q),-1,3)
        target=(out-norm(previous))*np.linalg.norm(previous,axis=2,keepdims=True)-baseN
        new+=H[:,sl]@target.reshape(len(q),-1)
    dn=new.reshape(change.shape)
    used=np.unique(p.f[(p.weight[p.f]>.0002).any(1)])
    ids=p.ix[used]
    np.savez(folder/(o.dest+'-'+getattr(p,'part','Axillary')+'.npz'),ix=ids,rawIndex=a.first[ids],names=p.names,
        baseP=(base[used]*.001).astype('f'),baseN=baseN[used].astype('f'),
        p=(change[:,used]*.001).astype('f'),n=dn[:,used].astype('f'))
    print('patch',len(used),'normal top',np.amax(np.abs(dn)),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src');p.add_argument('dest')
    p.add_argument('--samples',type=int,default=86)
    p.add_argument('--bank',default='pathTrialJ')
    for k,v in [('film',3.4),('ridge',.0014),('fine',6.9),('size',15.),('broad',.74),('limit',4.9),('fold',1.08),('front',.79),('blade',.65),('cap',.33),('nape',.46),('preserve',.86),('cove',0.),('ribbon',0.)]:
        p.add_argument('--'+k,type=float,default=v)
    with threadpool_limits(limits=1,user_api='blas'):run(p.parse_args())
