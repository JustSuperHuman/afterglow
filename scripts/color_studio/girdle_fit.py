"""Fit active elbow travel to measured body clearance.

This is offline IK. Controls are bone rotations and the moving assembly of
each dumbbell and hand. A smooth periodic curve is fitted to the surface
clearance envelope, so submillimetric scan noise cannot jerk the elbow.
"""
from curl_path import *
from collision import Surface
from load_path import width
from contact_check import tube
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize,LinearConstraint
from scipy.linalg import circulant
from scipy.ndimage import gaussian_filter1d
import gc

class Gap:
    def __init__(self,a,s,step=1):
        d=1. if s=='Left' else -1.
        u=d*a.p[:,0]
        y=a.p[:,1]
        start=a.head(s+'Arm')[0]*d
        end=a.head(s+'ForeArm')[0]*d
        live=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(u>-.002)&(y>a.hy-.27)
        wall=live&((u<start-.004)|(y<a.hh-.128))
        base=live&(u>start+.040)&(u<end+.068)&(y>a.hh-.124)
        arm=np.where(base)[0][::step]
        trunk=np.where(wall)[0]
        ids=self.ids=np.r_[trunk,arm]
        self.sel=np.arange(len(trunk),len(ids))
        self.skin=Skin(a,ids,normals=False)
        lut=np.full(len(u),-1)
        lut[trunk]=np.arange(len(trunk))
        f=lut[a.f[wall[a.f].all(1)]]
        self.wall=Surface(a.p[ids],f)
        self.arm=a.p[arm]*1000.
        self.level=(u[arm]-start)/(end-start)
        self.back=a.p[trunk]
        self.border=(u[trunk]>start-.018)&(y[trunk]>a.hh-.143)
        self.s=s
        print('wall',s,len(trunk),'probe',len(arm),flush=True)
    def read(self,m,w,skip=1):
        from scipy.spatial import cKDTree
        parts=[]
        for i in range(0,len(m),24):
            sl=slice(i,i+24)
            q=1000.*to_np(self.skin.evaluate(m[sl],w[sl],False)[0])
            near=evaluate(q,self.wall.f,self.wall.nodes,q[:,self.sel[::skip]])
            v=near[...,0].copy()
            for j in np.flatnonzero((v<0.).any(1)):
                b=np.flatnonzero(v[j]<0.)
                Q=q[j,self.sel[::skip][b]]-near[j,b,:1]*near[j,b,1:]
                k=cKDTree(q[j,:len(self.back)]).query(Q)[1]
                bad=b[self.border[k]]
                v[j,bad]=np.abs(v[j,bad])
            parts.append(v)
        return np.concatenate(parts)

def solve_smooth(x,lower,grain=15,damp=3.,relax=.0):
    # Periodic, C2, lower bounded spline on normalized cycle length. Fit n-1
    # because the last sample repeats the first at the wrap seam.
    n=x.shape[-1]-1
    xfirst=np.array(x[:-1]);xfirst[0]=(x[0]+x[-1])*.5
    b=np.array(lower[:-1])-relax
    b[0]=max(b[0],lower[-1]-relax)
    K=np.eye(grain)
    A=CubicSpline(np.linspace(0.,n,grain+1),np.r_[K,K[:1]],bc_type='periodic')(np.arange(n))
    D=K-np.roll(K,1,axis=1)
    DD=D@D
    H=A.T@A+damp*(DD.T@DD)+.55*D.T@D
    g=A.T@xfirst
    c=np.linalg.solve(H,g)
    result=minimize(lambda y:(.5*y@H@y-g@y,H@y-g),c,jac=True,method='SLSQP',
        constraints=[LinearConstraint(A,lb=b)],options=dict(maxiter=95,ftol=2.e-9))
    if not result.success:print('curve',result.message)
    t=A@result.x
    return np.r_[t,t[0]]

def equipment(a,slug,m,w,gear,space=5):
    # Narrow-phase distances to rounded plate rims, independently per arm.
    use=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(a.p[:,1]>a.hy-.47)
    use&=abs(a.p[:,0])<a.hand-.016
    ids=np.flatnonzero(use)[::space]
    reader=Skin(a,ids,normals=False)
    media=json.loads((W/'sources'/a.who/(slug+'.json')).read_text())['hardware']
    result=[]
    for i in range(0,len(m),10):
        sel=slice(i,i+10)
        q=to_np(reader.evaluate(m[sel],w[sel],False)[0])
        gaps=[]
        for j in (0,1):
            g=gear[sel,j]
            p=q-g[:,None,:3,3]
            h=np.einsum('nij,nj->ni',p,g[:,:3,1])
            r=np.sqrt(np.maximum(0.,np.einsum('nij,nij->ni',p,p)-h*h))
            t=tube(r,np.abs(h)-width(a,media[j][2][2]),.066,.0215)-.006
            gaps.append(1000.*t.min(1))
        result.append(np.stack(gaps))
    return np.hstack(result)

def describe(v):
    return np.round(np.percentile(v,[0,15,50,85,100]),2)

def fit(a,src,opt,base,slug):
    n=len(src['mat'])
    fem=a.who==PAIR[1]
    init=opt.start if opt.start is not None else (3.6 if fem else 10.75)
    t=np.full((2,n),init)
    queries=[Gap(a,s)for s in SIDES]
    def measure(deg,skip=2):
        trial=direct(a,src,deg,opt)
        return np.stack([k.read(trial['mat'],trial['w'],skip).min(1)for k in queries]),trial
    rate=np.full((2,n),2.5)
    width=opt.width
    err,d=measure(t)
    near,nxt=measure(t-.78)
    rate=np.clip((err-near)/.78,.68,6.5)
    for k in range(opt.rounds):
        gap=opt.gap+opt.pressure*(1.-np.cos(np.linspace(0.,2*np.pi,n)))*.5
        new=t+np.clip((gap-err)/rate,-2.55,2.2)
        proposed=np.stack([solve_smooth(row,row-.075,width,opt.damp)for row in new])
        if max(abs(proposed-t).flat)<.009:break
        after,d=measure(proposed,1 if k>=opt.rounds-2 else 2)
        apply=abs(proposed-t)>.01
        rr=(after-err)[apply]/(proposed-t)[apply]
        rate[apply]=np.clip(rr,.8,6.)
        print('step',k,*[describe(row)for row in after],flush=True)
        t,err=proposed,after
    x=equipment(a,slug,d['mat'],d['w'],d['gear'],opt.density)
    for j,s in enumerate(SIDES):
        U=queries[j]
        v=U.read(d['mat'],d['w'])
        dmin=v.min(1)
        print(s,'spread',describe(t[j]),'D1/D2',np.max(abs(np.diff(t[j]))).round(4),np.max(abs(np.diff(t[j],2))).round(5),
            'gap',describe(dmin),'near 4mm points',describe(np.sum(v<4.0,1)),'plate',describe(x[j]),int(x[j].argmin()),flush=True)
        for i in (0,10,20,30,39,48,60,89):
            sel=[v[i,(U.level>lo)&(U.level<=hi)].min() for lo,hi in [(0,.26),(.26,.42),(.42,.62),(.62,.83),(.83,1.4)]]
            print(i,round(t[j,i],2),np.round(sel,1),'arm xyz',np.round(U.arm[v[i].argmin()]).astype(int),'gear',round(x[j,i],2))
        if opt.hits:
            r=identify(a,'Shoulder',s,d['mat'],d['w'],np.arange(n),depth=False)
            print(s,'hits',len(r),list(r.items())[:3],flush=True)
    folder=W/'perform'/opt.dest/a.who
    folder.mkdir(exist_ok=True,parents=True)
    for path in base.glob('*.glb'):
        if not (folder/path.name).exists():shutil.copy2(path,folder/path.name)
    np.savez(folder/(slug+'.npz'),**d)
    np.savez(W/'metrics'/f'{a.who}-{opt.dest}-pressure.npz',degree=t,plates=x,gaps=err)
def run(o):
    torch.set_num_threads(4);set_num_threads(7)
    o.align=True
    a=ready(o.who,o.tag)
    cap=o.source or ('formMr7' if o.who==PAIR[0] else 'stage120')
    slug='curl' if o.who==PAIR[0] else 'wide'
    base=W/'perform'/cap/o.who
    data=dict(np.load(base/(slug+'.npz')))
    fit(a,data,o,base,slug)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('who',choices=PAIR);p.add_argument('dest')
    p.add_argument('--source');p.add_argument('--start',type=float)
    p.add_argument('--hits',action='store_true')
    p.add_argument('--rounds',type=int,default=4)
    p.add_argument('--gap',type=float,default=.89);p.add_argument('--pressure',type=float,default=.11)
    p.add_argument('--damp',type=float,default=2.2);p.add_argument('--width',type=int,default=17)
    p.add_argument('--density',type=int,default=5)
    for key in ('rest','top','travel','back','swing','wide','height','rear','elbowplane','lead','roll','turn','balance','wrap','offset'):
        p.add_argument('--'+key,type=float,default=argparse.SUPPRESS)
    run(p.parse_args())
