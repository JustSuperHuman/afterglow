"""CPU traversal of blend skin maps, parallel over poses, bounded scratch memory."""
from astraleg_densepack import *
from studio import tqmul
from numba import njit,prange


@njit(parallel=True)
def evaluate(j,b,d,T,Q,X,v):
    one=np.float32(1.)
    two=np.float32(2.)
    zero=np.float32(0.)
    for i in prange(len(T)):
        for k in range(len(j)):
            w=zero
            x=zero
            y=zero
            z=zero
            a=zero
            r=zero
            s=zero
            t=zero
            u0=zero
            u1=zero
            u2=zero
            u3=zero
            v0=zero
            v1=zero
            v2=zero
            v3=zero
            h0=zero
            h1=zero
            h2=zero
            h3=zero
            pivot=j[k,0]
            for n in range(4):
                factor=b[k,n]
                if factor==zero:continue
                l=j[k,n]
                u0+=T[i,l,0,0]*factor
                u1+=T[i,l,0,1]*factor
                u2+=T[i,l,0,2]*factor
                u3+=T[i,l,0,3]*factor
                v0+=T[i,l,1,0]*factor
                v1+=T[i,l,1,1]*factor
                v2+=T[i,l,1,2]*factor
                v3+=T[i,l,1,3]*factor
                h0+=T[i,l,2,0]*factor
                h1+=T[i,l,2,1]*factor
                h2+=T[i,l,2,2]*factor
                h3+=T[i,l,2,3]*factor
                if d[k]==zero:continue
                sign=(Q[i,pivot,0]*Q[i,l,0]+Q[i,pivot,1]*Q[i,l,1]
                      +Q[i,pivot,2]*Q[i,l,2]+Q[i,pivot,3]*Q[i,l,3])
                scale=-factor if sign<zero else factor
                w+=Q[i,l,0]*scale
                x+=Q[i,l,1]*scale
                y+=Q[i,l,2]*scale
                z+=Q[i,l,3]*scale
                a+=Q[i,l,4]*scale
                r+=Q[i,l,5]*scale
                s+=Q[i,l,6]*scale
                t+=Q[i,l,7]*scale
            if d[k]!=zero:
                length=np.sqrt(w*w+x*x+y*y+z*z)
                w=w/length
                x=x/length
                y=y/length
                z=z/length
                a=a/length
                r=r/length
                s=s/length
                t=t/length
                u0+=d[k]*(one-two*(y*y+z*z)-u0)
                u1+=d[k]*(two*(x*y-w*z)-u1)
                u2+=d[k]*(two*(x*z+w*y)-u2)
                u3+=d[k]*(two*(w*r-a*x+t*y-s*z)-u3)
                v0+=d[k]*(two*(x*y+w*z)-v0)
                v1+=d[k]*(one-two*(x*x+z*z)-v1)
                v2+=d[k]*(two*(y*z-w*x)-v2)
                v3+=d[k]*(two*(w*s-a*y+r*z-t*x)-v3)
                h0+=d[k]*(two*(x*z-w*y)-h0)
                h1+=d[k]*(two*(y*z+w*x)-h1)
                h2+=d[k]*(one-two*(x*x+y*y)-h2)
                h3+=d[k]*(two*(w*t-a*z+s*x-r*y)-h3)
            l0=X[i,k,0]
            l1=X[i,k,1]
            l2=X[i,k,2]
            v[i,k,0]=u0*l0+u1*l1+u2*l2+u3
            v[i,k,1]=v0*l0+v1*l1+v2*l2+v3
            v[i,k,2]=h0*l0+h1*l1+h2*l2+h3


class Quick(Live):
    def __init__(self,a,ids):
        super().__init__(a,ids)
        self.j=np.ascontiguousarray(to_np(self.J[self.inv]),dtype=np.int32)
        self.w=np.ascontiguousarray(to_np(self.W[self.inv]))
        self.d=np.ascontiguousarray(to_np(self.D[self.inv]))

    def fast(self,m,w):
        x=m[:,self.joints]
        u=tensor(x[...,:3,:])
        q=tensor(quat(x[...,:3,:3]))
        tv=torch.cat((torch.zeros_like(q[...,:1]),u[...,3]),-1)
        Q=torch.cat((q,tqmul(tv,q)*.5),-1)
        X=self.bind+(tensor(w[:,self.active])@self.fields[0]).view(len(m),len(self.ids),3)
        out=np.empty(tuple(X.shape),'f')
        evaluate(self.j,self.w,self.d,to_np(u),to_np(Q),to_np(X),out)
        return out


def differential(a,ids,f,changed):
    mesh=Surface(a.p[ids],f)
    base=mesh.edges
    moved_edges=changed[base].any(1)
    moved_faces=changed[f].any(1)
    mesh.edges=base[moved_edges]
    mov=Surface(a.p[ids],f[moved_faces],base[~moved_edges])
    return mesh,mov


def benchmark(a,r,t,side,group,tag):
    file=folder(tag,a.who)/f'legAstraDense{side}{group}.npz'
    if not file.exists():return
    d=np.load(file)
    ids,lut,f=area(a,side,group)
    changed=np.isin(ids,d['ix'])
    apply_patch(a,file)
    actor=Quick(a,ids)
    surf,mov=differential(a,ids,f,changed)
    R=np.unique(groups(t,side,group)[0])
    sample=np.unique(np.r_[R,np.linspace(0,len(r.store)-1,146,dtype=int)])
    m,w=motion(a,r,sample)
    q=actor.pose(m[:12],w[:12])
    y=actor.fast(m[:12],w[:12])
    y0=np.max(abs(q-y))*1000.
    surf.count(y[:1])
    beg=time.monotonic()
    y=actor.fast(m,w)
    dt=time.monotonic()-beg
    beg=time.monotonic()
    counts=surf.count(y)
    mid=time.monotonic()
    counts+=mov.count(y)
    end=time.monotonic()
    times=np.array([dt,mid-beg,end-mid])*len(r.store)/len(sample)
    print(a.who,side,group,'changed',changed.sum(),'of',len(ids),'max mm error',round(float(y0),6),
          'hits',int(counts.sum()),'poses',sample[counts>0][:14],
          '66k estimate (fast,me,mf)',times.round(1),'total',round(float(times.sum()),1),flush=True)


if __name__=='__main__':
    p=parse()
    p.add_argument('tag')
    opt=p.parse_args()
    for who in opt.who:
        a,r=asset(who)
        t=table(who)
        for group in opt.group:
            for side in opt.side:benchmark(a,r,t,side,group,opt.tag)
        del a,r,t
        gc.collect()
