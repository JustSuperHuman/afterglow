"""Guard individual surface samples against extreme UV distortion and normal flips.
Fit one small patch at a time, with stricter support in the tangent plane than normal
direction. Targets apply to actual animation and to surrounding diagnostic motion.
"""
from strain import *
from film_check import motions
from quality import classify
from smooth_light import face_normal

def sites(a,p,rows):
    skin=Skin(a,p.ix)
    i,j,k=indices(p.faces.T)
    l,r=indices(p.edges.T)
    v=tensor(p.p)
    area=torch.linalg.cross(v[j]-v[i],v[k]-v[i]).norm(dim=-1).clamp_min(.001)
    length=tensor(p.rest).clamp_min(.001)
    S=[]
    hot=[]
    for j0 in range(0,len(rows),52):
        pick=rows[j0:j0+52]
        q,n=skin.evaluate(a.m[pick],a.coefs[pick])
        q=q*1000.
        size=(q[:,l]-q[:,r]).norm(dim=-1)/length
        cr=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
        base=unit(n[:,i]+n[:,j]+n[:,k])
        A=cr.norm(dim=-1)
        proj=dot(cr,base)
        edges=((size>1.95)|(size<.24))&(length>=1.45)
        tri=((A<.134*area)|(proj<.24*A))&(area>2.35)
        bad=edges.any(1)|tri.any(1)
        if not bad.any():continue
        hot.extend(pick[to_np(bad)])
        S+=[p.edges[to_np(edges.any(0))].reshape(-1),p.faces[to_np(tri.any(0))].reshape(-1)]
    if not S:return False,[]
    core=np.unique(np.concatenate(S))
    core=core[p.mask[core]>.26]
    if not len(core):return False,[]
    m=np.zeros(p.n,'f')
    m[core]=1.
    for t in [.98,.84,.61,.32,.1]:
        x=np.unique(p.edges[(m[p.edges]>0).any(1)])
        m[x]=np.maximum(m[x],t)
    p.mask*=m
    reduce_patch(p,p.mask>0.)
    print(a.who,p.id,'sites',len(core),'total',p.n,'frames',len(hot),flush=True)
    return True,np.asarray(hot)

class Trim(Stretch):
    def __init__(self,a,p,sel,opt,labels,fc):
        super().__init__(a,p,sel,opt,labels)
        self.wt=tensor(np.where(sel<fc,1.,.115))[:,None]
        v=unit(mul3(self.rot,self.bind_normal+self.combined('NORMAL')))
        i,j,k=self.i,self.j,self.h
        self.ori=unit(v[:,i]+v[:,j]+v[:,k])
        self.cert=(self.lenwt>.01).float()*torch.clamp((self.rest-.92)/.49,0,1)
        self.trust=torch.clamp((self.face_area-1.42)/.91,0,1)
        self.met=1. if p.group!='Digits' else 1.9
        # Do not incentivize moving vertices that do not participate in strain.
        self.chord=((self.act[self.l]+self.act[self.r])>0).float()
        self.volume=((self.act[i]+self.act[j]+self.act[k])>0).float()
    def energy(self,q,d):
        i,j,k=self.i,self.j,self.h
        tri=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
        ar=tri.norm(dim=-1).clamp_min(.0001)
        length=(q[:,self.l]-q[:,self.r]).norm(dim=-1)*self.recip
        cs=dot(tri,self.base)/ar
        cos=dot(tri,self.ori)/ar
        orient=dot(tri,self.ori)/self.face_area
        l=6.*(length-1.922).relu().square()+2.4*(.278-length).relu().square()
        l+=.058*((length-1.74).relu().square()+(.401-length).relu().square())
        l+=.008*(length-self.local).square()
        te=3.98*(.184-orient).relu().square()+.19*(.53-cos).relu().square()
        te+=.077*(.77-cos).relu().square()+1.87*(.149-ar/self.face_area).relu().square()
        te+=.019*(1.-cs)+.93*(.814-cs).relu().square()
        terms={'edge':(self.wt*l*(self.cert*self.chord)).sum(),
               'area':(self.wt*te*(self.trust*self.volume)).sum()}
        dx=q-self.q0
        lap=self.laplacian(dx)
        delta2=dx.square().sum(-1)
        normal=dot(dx,self.axis)
        cost=.0038*delta2+.022*normal.square()+.079*lap.square().sum(-1)
        cost+=.11*(normal.abs()-.236).relu().square()+.012*(delta2-1.6).relu()
        terms['shape']=self.met*(self.wt*cost).sum()
        terms['basis']=.021*d.square().sum()+.06*(d.flatten(1)*(self.C@d.flatten(1))).sum()
        return terms

def execute(opt):
    torch.set_num_threads(4);set_num_threads(8)
    for who in ([opt.who] if opt.who else PAIR):
        a,folder=start(who,opt.src,opt.dest)
        labels,v,c=motions(a,[opt.movie])
        fc=len(v)
        m,w,other=bank(a,opt.movie)
        a.m=np.concatenate((v,m));a.coefs=np.concatenate((c,w));labels+=other
        t=time.monotonic()
        for group in opt.groups:
            for side in ([''] if group=='Pelvis'else opt.sides):
                p=Patch(a,group,side)
                ok,hot=sites(a,p,np.arange(0,fc,opt.stride))
                if not ok:continue
                if group=='Digits':
                    hand=Patch(a,'Wrist',side)
                    p.names+=hand.names;p.cols+=hand.cols
                F=a.coefs[:,p.cols].astype(float)
                sel=np.unique(np.r_[hot[::2],np.arange(0,fc,12),diverse(F,opt.extra)])
                solver=Trim(a,p,sel,opt,labels,fc)
                d=solver.fit()
                del solver
                check=sel
                dn=normal(a,p.ix,p.faces,a.m[check],a.coefs[check],F[check],d)
                used=(np.abs(d).max((0,2))>.00013)|(np.abs(dn).max((0,2))>.000105)
                if not used.any():continue
                file=folder/(opt.dest+'-'+p.id+'.npz')
                np.savez(file,ix=p.ix[used],rawIndex=a.first[p.ix[used]],names=p.names,p=d[:,used]*.001,n=dn[:,used])
                apply_patch(a,file)
                torch.cuda.empty_cache()
                print('elapsed',round(time.monotonic()-t,3),flush=True)
        del a

if __name__=='__main__':
    ag=argparse.ArgumentParser()
    ag.add_argument('src')
    ag.add_argument('dest')
    ag.add_argument('--groups',nargs='+',default=['Elbow','Knee','Shoulder','Pelvis','Digits'])
    ag.add_argument('--movie',default='palm2')
    ag.add_argument('--sides',nargs='+',default=SIDES)
    ag.add_argument('--who',choices=PAIR)
    ag.add_argument('--stride',type=int,default=2)
    ag.add_argument('--extra',type=int,default=44)
    ag.add_argument('--scale',type=float,default=1.)
    ag.add_argument('--ambient',type=float,default=.20)
    ag.add_argument('--iters',type=int,default=75)
    execute(ag.parse_args())
