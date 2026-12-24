"""Resolve skin compression on moving armholes, respecting the new silhouette.

Optimize both principal stretches of the surface deformation gradient in a
rest tangent frame. Compare the signed area against a smooth normal field.
All fitted corrections are linear combinations of the existing controls.
"""
from strain import *
from film_check import motions
from fit import soft
from pressure import identify
import json,gc

class Slide(Stretch):
    def __init__(self,a,p,sel,opt,labels,count):
        super().__init__(a,p,sel,opt,labels)
        i,j,k=self.i,self.j,self.h
        # Inverse of rest triangle coordinates in an orthonormal chart.
        u=self.p[j]-self.p[i]
        v=self.p[k]-self.p[i]
        l=u.norm(dim=-1).clamp_min(.18)
        r=dot(u,v)/l
        h=(self.face_area/l).clamp_min(.18)
        self.ux=l.reciprocal()[None,:,None]
        self.vx=(r/h)[None,:,None]
        self.vy=h.reciprocal()[None,:,None]
        self.live=((self.act[i]+self.act[j]+self.act[k])>.002).float()
        self.frac=soft((self.face_area-.28)/1.75)*soft((h-.19)/.81)
        self.facewt=self.live*self.frac
        self.chord=((self.act[self.l]+self.act[self.r])>.002).float()*soft((self.rest-.29)/1.07)
        nr=unit(mul3(self.rot,self.bind_normal+self.combined('NORMAL')))
        self.guide=unit(nr[:,i]+nr[:,j]+nr[:,k])
        self.axis=unit(.32*self.axis+.68*nr)
        self.axis0=self.axis
        self.wt=tensor(np.where(sel<count,1.,opt.ambient))[:,None]
        self.stiff=tensor(np.where(sel<count,1.,opt.hold))[:,None]
        self.met=opt.scale
        self.Nt=self.wt*self.stiff

    def energy(self,q,d):
        i,j,k=self.i,self.j,self.h
        a=q[:,i]
        r=(q[:,j]-a)*self.ux
        t=(q[:,k]-a)*self.vy-r*self.vx
        x=dot(r,r);y=dot(t,t);z=dot(r,t)
        dist=torch.sqrt((x-y).square()+4.*z.square()+1.e-8)
        # Compute the small singular value from the area to avoid loss
        # of precision where the skin is almost completely folded.
        hi=torch.sqrt(.5*(x+y+dist)+1.e-8)
        N=torch.linalg.cross(r,t)
        det=N.norm(dim=-1).clamp_min(.00002)
        lo=det/hi.clamp_min(.002)
        sign=dot(N,self.guide)
        cos=sign/det
        e=self.opt.extent*(.47*(hi-self.opt.high).relu().square()+3.6*(hi-1.93).relu().square())
        e+=1.29*(.43-lo).relu().square()+3.86*(.295-lo).relu().square()
        e+=2.84*(.205-sign).relu().square()+.12*(det-2.17).relu().square()
        e+=.47*(.79-cos).relu().square()+.012*(1.-cos)
        ratio=(q[:,self.l]-q[:,self.r]).norm(dim=-1)*self.recip
        l=1.17*(ratio-1.65).relu().square()+1.15*(.453-ratio).relu().square()
        l+=3.27*(ratio-1.895).relu().square()+1.93*(.31-ratio).relu().square()
        l+=.013*(ratio-self.local).square()
        terms={'metric':(e*(self.wt*self.facewt)).sum(),'edge':(l*(self.chord*self.wt)).sum()}
        dx=q-self.q0
        delta=dx.square().sum(-1)
        along=dot(dx,self.axis)
        local=self.laplacian(dx)
        keep=.00059*delta+.0078*along.square()+.074*(along.abs()-1.39).relu().square()
        keep+=self.opt.travel*(delta-self.opt.range**2).relu()+.0029*(delta-28.).relu()+.022*local.square().sum(-1)
        slope=(dx[:,self.l]-dx[:,self.r]).square().sum(-1)*self.recip
        terms['body']=self.met*((self.Nt*keep).sum()+.0017*(self.Nt*slope).sum())
        terms['basis']=.0017*d.square().sum()+.035*(d.flatten(1)*(self.C@d.flatten(1))).sum()
        return terms
def choose(a,p,markers,opt,cut):
    rows=np.arange(cut)
    X=a.coefs[:,p.cols]
    wide=rows[diverse(X[rows],opt.film)]
    upper=np.arange(cut,len(X))
    extra=upper[diverse(X[upper],opt.free)]
    chosen=np.array([k for k,v in markers.items() if v['span']<183.],int)+cut
    if len(chosen)>opt.contact:
        chosen=chosen[diverse(X[chosen],opt.contact)]
    return np.unique(np.r_[wide,extra,chosen])

def execute(opt):
    torch.set_num_threads(4);set_num_threads(8)
    a,folder=start(opt.who,opt.src,opt.dest)
    m,w,lib=bank(a,opt.cap)
    labels,film,coeff=motions(a,[opt.motion])
    cut=len(film)
    a.m=np.concatenate([film,m]);a.coefs=np.concatenate([coeff,w])
    labels+=list(lib)
    t=time.monotonic()
    for side in opt.sides:
        p=Patch(a,opt.group,side)
        source=opt.contacts or opt.src
        path=W/'metrics'/f'{opt.who}-{source}-{opt.cap}-{p.id}-depth1.json'
        markers={int(i):v for i,v in json.loads(path.read_text()).items()} if path.is_file()else {}
        sel=choose(a,p,markers,opt,cut)
        if not trim(a,p,sel,opt.radius):continue
        s=Slide(a,p,sel,opt,labels,cut)
        d=s.fit()
        del s
        torch.cuda.empty_cache()
        sel=np.unique(np.r_[sel,diverse(a.coefs[:,p.cols],127)])
        dn=normal(a,p.ix,p.faces,a.m[sel],a.coefs[sel],a.coefs[sel][:,p.cols],d,weights=np.where(sel<cut,3.,1.))
        file=folder/(opt.dest+'-'+p.id+'.npz')
        np.savez(file,ix=p.ix,rawIndex=a.first[p.ix],names=p.names,p=d*.001,n=dn)
        apply_patch(a,file)
        torch.cuda.empty_cache()
        print('elapsed',round(time.monotonic()-t,3),flush=True)
        if markers:
            recent=identify(a,opt.group,side,m,w,np.array(list(markers)),depth=False)
            print('previous contacts',len(markers),'remaining',len(recent),sum(x['span']<108. for x in recent.values()),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src');p.add_argument('dest')
    p.add_argument('--who',choices=PAIR,default='mr-color')
    p.add_argument('--cap',default='pathTrialJ')
    p.add_argument('--motion',default='stage120')
    p.add_argument('--movie',default='stage120')
    p.add_argument('--contacts')
    p.add_argument('--sides',nargs='+',default=SIDES)
    p.add_argument('--group',default='Shoulder')
    for key,v in [('travel',0.),('range',3.5),('extent',1.),('radius',.79),('high',1.52),('scale',1.16),('ambient',.63),('hold',.69)]:
        p.add_argument('--'+key,type=float,default=v)
    for key,v in [('film',22),('free',49),('contact',31),('iters',129)]:
        p.add_argument('--'+key,type=int,default=v)
    execute(p.parse_args())
