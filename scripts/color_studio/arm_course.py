"""Find continuous arm corridors for dense, fast retargeted motion.

Coarse solid volumes give an unambiguous side to go around when two layers of
skin have already passed through each other. Refine against the actual posed
skin later. This is an offline reference, never an animation override.
"""
from arm_costs import *
from body_proxies import reach,stationary
from numba import njit,prange,set_num_threads
import torch

@njit(inline='always')
def gap_to(p,x,r,n,a,b,radius,limit):
    near=limit
    k=-1
    dx=p[0];dy=p[1];dz=p[2]
    for j in range(a,b):
        border=near+radius+r[j]
        u=dx-x[n,j,0]
        if u>border or u< -border:continue
        v=dy-x[n,j,1]
        if v>border or v< -border:continue
        w=dz-x[n,j,2]
        d2=u*u+v*v+w*w
        if d2<border*border:
            value=np.sqrt(d2+1.e-5)-radius-r[j]
            if value<near:
                near=value
                k=j
    return near,k

@njit(cache=True,parallel=True)
def penalty(X,R,fixed,r0,prox,fore,shank,leg,goal,hand,lower,reduce):
    """Per-probe minimum. Fourth-order mean gives the deepest contact priority."""
    n=len(X)
    grads=np.zeros_like(X)
    values=np.zeros((n,2,5),np.float32)
    index=np.empty((n,2,X.shape[2],4),np.int32)
    sep=np.empty((n,2,X.shape[2],4),np.float32)
    for i in prange(n):
        for j in range(2):
            for a in range(prox,len(R)):
                y=X[i,j,a]
                for kind in range(4):
                    if kind==0:g,k=gap_to(y,fixed,r0,i,0,leg,R[a],goal)
                    elif kind==1:g,k=gap_to(y,fixed,r0,i,leg,len(r0),R[a],lower)
                    elif kind==2:g,k=gap_to(y,X[:,1-j],R,i,0,len(R),R[a],hand)
                    elif a>=fore:g,k=gap_to(y,X[:,j],R,i,0,prox,R[a],hand)
                    else:g,k=hand,-1
                    index[i,j,a,kind]=k
                    x=goal if kind==0 else (lower if kind==1 else hand)
                    diff=max(0.,x-g)
                    sep[i,j,a,kind]=diff
                    weight=1. if a<shank else .58
                    values[i,j,kind]+=weight*diff**4
                    values[i,j,4]=max(values[i,j,4],diff)
            for k in range(4):
                values[i,j,k]=np.sqrt(values[i,j,k]+.001)*reduce[k]
            for a in range(prox,len(R)):
                y=X[i,j,a]
                for kind in range(4):
                    k=index[i,j,a,kind]
                    if k<0:continue
                    diff=sep[i,j,a,kind]
                    weight=1. if a<shank else .58
                    grad=2.*diff**3*weight*reduce[kind]**2/values[i,j,kind]
                    if kind<=1:
                        u=y[0]-fixed[i,k,0]
                        v=y[1]-fixed[i,k,1]
                        w=y[2]-fixed[i,k,2]
                    else:
                        side=1-j if kind==2 else j
                        u=y[0]-X[i,side,k,0]
                        v=y[1]-X[i,side,k,1]
                        w=y[2]-X[i,side,k,2]
                    scale=grad/np.sqrt(u*u+v*v+w*w+1.e-5)
                    for d in range(3):
                        m=scale*(u if d==0 else v if d==1 else w)
                        grads[i,j,a,d]-=m
                        if kind>=2:
                            side=1-j if kind==2 else j
                            grads[i,side,k,d]+=m
    return values,grads
def t(x):
    return torch.as_tensor(np.ascontiguousarray(x),dtype=torch.float32)
def rot(x):
    r,c,f=x.unbind(-1);z=torch.zeros_like(f)
    W=torch.stack([z,-f,c,f,z,-r,-c,r,z],dim=-1).reshape(*x.shape[:-1],3,3)
    a=torch.sqrt(x.square().sum(-1)+1.e-8)[...,None,None]
    return torch.eye(3)+W*torch.sinc(a/np.pi)+(W@W)*(.5*torch.sinc(.5*a/np.pi).square())

class Envelope:
    def __init__(self,a,m,o):
        self.ctrl=controls(a,m)
        x,g,A,E,H,P,axis,B=self.ctrl
        near=proximal(a,m)
        self.unit=t(B*np.array([1.,-1.])[None,:,None,None])
        self.axis=t(axis)
        self.a=t(A)
        self.e=t(E)
        self.h=t(H)
        self.p=t(P)
        self.EL=t(E-A)
        self.anchors=t(np.stack([E,H,P],2))
        self.near=t(near)
        self.g=t(g)
        self.opt=o
        upper=[reach(a,s)for s in SIDES]
        V=upper[0];u=V.names
        self.prox=np.flatnonzero(u=='fore')[0]
        self.fore=np.flatnonzero(u=='palm')[0]
        self.shank=np.flatnonzero(u=='digit')[0]
        self.r=V.r.astype(np.float32)
        W=stationary(a)
        self.leg=np.flatnonzero(W.names=='Lthigh')[0]
        self.r0=W.r.astype(np.float32)
        self.fixed=W.xyz(m).astype(np.float32)
        pts=np.stack([v.xyz(m)for v in upper],1)
        self.upper=t(pts[:,:,:self.prox]-A[:,:,None])
        self.hand=t(pts[:,:,self.prox:]-E[:,:,None])
        self.mix=np.array([o.body,o.leg,o.cross,o.high],np.float32)
        self.limits=t([o.upper]*3+[o.hinge])
        self.start=t(response(x,g,read(a,o.warm))) if o.warm else torch.zeros((len(m),2,4))
    def adjust(self,y):
        # Right arm basis is mirrored, so use a sign-corrected axial vector.
        U=rot((self.unit@y[:,:,:3,None])[...,0])
        V=U@rot(self.axis*y[:,:,3:])
        Ut=U.transpose(-1,-2)
        Vt=V.transpose(-1,-2)
        ea=self.EL[:,:,None,:]@Ut
        offset=self.a[:,:,None]+ea
        xyz=torch.cat((self.upper@Ut+self.a[:,:,None],self.hand@Vt+offset),dim=2)
        move=(self.anchors-self.e[:,:,None])@Vt+offset-self.anchors
        return xyz.contiguous(),move
    def compute(self,y,show=False):
        o=self.opt
        xyz,move=self.adjust(y)
        values,D=penalty(xyz.detach().numpy(),self.r,self.fixed,self.r0,self.prox,self.fore,self.shank,
              self.leg,o.goal,o.other,o.lower,self.mix)
        contact=(t(values[:,:,:4]).sum(2)+(t(D)*(xyz-xyz.detach())).sum((2,3)))
        chest=self.near[:,:,0]+(self.near[:,:,1:]*y[:,:,:3]).sum(2)
        contact=contact+o.chest*chest.neg().relu().square()
        delta=(y.abs()-self.limits).relu()
        strain=((y*t([o.angle,o.angle,o.angle,o.bend])).square()+delta.square()*o.cap).sum(-1)
        state=torch.cat([(move*t([.71,.66,.66])[None,None,:,None]).flatten(2),y*o.lever],2)
        padded=torch.cat((state,torch.zeros_like(state[:1])),0)
        back=state-padded[self.prev];fwd=padded[self.nxt]-state
        speed=(back.square()+fwd.square()).sum(2)*.5
        acc=(fwd-back).square().sum(2)
        shock=(speed/466.).square()+(acc/60.).square()
        value=contact*o.penalty+strain+state.square().sum(2)*o.path+speed*o.speed+acc*o.acc+o.shock*shock
        if show:
            def pct(z):return np.percentile(z.detach().numpy(),[95.,99.9,100]).round(2).tolist()
            print('loss',round(float(value.mean()),2),'bad',[(values[:,:,4]>r).sum().item() for r in (6,15,30)],
                  'angle',pct(y.abs()*57.296),'path',pct(move.norm(dim=-1)),
                  'step',pct(speed.sqrt()),'acc',pct(acc.sqrt()),flush=True)
        self.gaps=values
        return value
    def links(self,raw,rows):
        lut=np.full(len(raw),len(rows),int);lut[rows]=np.arange(len(rows))
        self.prev=torch.as_tensor(lut[raw[rows]])
        self.nxt=torch.as_tensor(lut[np.argsort(raw)[rows]])
def solve(a,o):
    source=Reader(a,o.source)
    prev=source.adjacent()
    rows=source.selection(o.clips) if o.clips else np.arange(len(prev))
    signal=np.load(W/'work'/'planes60'/(a.who+'-gap.npy'),mmap_mode='r').min((1,2))
    active=signal<o.near
    for _ in range(o.pad):active=active|active[prev]|active[np.argsort(prev)]
    rows=rows[active[rows]]
    print(a.who,len(rows),'targets',flush=True)
    target=W/'work'/o.dest;target.mkdir(exist_ok=True,parents=True)
    blocks=[]
    for j in range(0,len(rows),o.batch):
        # Keep a complete phrase together across slices where practical.
        r=rows[j:j+o.batch]
        m=source.matrices(r)
        guide=Envelope(a,m,o)
        guide.links(prev,r)
        start=time.monotonic()
        with torch.no_grad():guide.compute(guide.start,True)
        params=torch.nn.Parameter((guide.start/guide.g[:,:,None].clamp(min=.02)).clone())
        opt=torch.optim.LBFGS([params],lr=.8,max_iter=o.iters,line_search_fn='strong_wolfe',
                              tolerance_change=1.e-7,tolerance_grad=1.e-7,history_size=24)
        def action():
            return params*guide.g[:,:,None].clamp(min=.02)
        def closure():
            opt.zero_grad(set_to_none=True)
            loss=guide.compute(action()).mean()
            loss.backward()
            return loss
        for k in range(o.steps):
            opt.step(closure)
            print(k,round(time.monotonic()-start,2),end=' ',flush=True)
            with torch.no_grad():guide.compute(action(),True)
        blocks.append((r,action().detach().numpy(),guide.gaps))
    rows,y,gaps=map(np.concatenate,zip(*blocks))
    assert np.isfinite(y).all()
    print('peak',[(source.name(rows[i]),round(float(gaps[i,:,4].max()),1)) for i in np.argsort(-gaps[:,:,4].max(1))[:5]],flush=True)
    np.savez(target/(a.who+'-course.npz'),rows=rows,y=y,gaps=gaps)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dest')
    p.add_argument('--who',nargs='+',choices=PAIR,default=PAIR)
    p.add_argument('--clips',type=int,nargs='+')
    p.add_argument('--source',default='motion59')
    p.add_argument('--warm',default='soft62')
    for k,v in dict(steps=5,iters=47,upper=.42,hinge=.42,cap=120000.,pad=7,near=11.,batch=16384,
            body=.47,leg=.55,cross=.56,high=.73,goal=3.,lower=4.,other=4.,penalty=1.,
            chest=3.,angle=16.,bend=13.,lever=106.,path=.0007,speed=.28,acc=1.9,shock=2.).items():
        p.add_argument('--'+k,type=type(v),default=v)
    o=p.parse_args()
    set_num_threads(4);torch.set_num_threads(3)
    for who in o.who:solve(Model(who,'trial52',weld=False),o)
