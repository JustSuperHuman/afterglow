"""Sparse analytical CPU gradients for the same crease contacts and strain guard."""
from astrawaist_densefit import *
from numba import njit
import math

torch.set_num_threads(2)
set_num_threads(2)


@njit(cache=True,fastmath=True)
def forward(idx,G,X,R,base,limit,prior):
    q=np.empty_like(base)
    penalty=np.empty_like(base)
    val=0.
    for i in range(len(idx)):
        r,v=idx[i]
        x=np.float32(0.);y=np.float32(0.);z=np.float32(0.)
        for j in range(X.shape[2]):
            g=G[r,j]
            x+=X[v,0,j]*g
            y+=X[v,1,j]*g
            z+=X[v,2,j]*g
        for c in range(3):
            q[i,c]=base[i,c]+R[i,c,0]*x+R[i,c,1]*y+R[i,c,2]*z
        length=math.sqrt(x*x+y*y+z*z)
        active=max(0.,length-limit)
        val+=prior*active*active
        slope=(2.*prior*active/max(length,.00001))
        penalty[i,0]=x*slope
        penalty[i,1]=y*slope
        penalty[i,2]=z*slope
    return q,penalty,val


@njit(cache=True,fastmath=True)
def backward(idx,G,R,penalty,dq,dX):
    for i in range(len(idx)):
        r,v=idx[i]
        x=penalty[i,0]+R[i,0,0]*dq[i,0]+R[i,1,0]*dq[i,1]+R[i,2,0]*dq[i,2]
        y=penalty[i,1]+R[i,0,1]*dq[i,0]+R[i,1,1]*dq[i,1]+R[i,2,1]*dq[i,2]
        z=penalty[i,2]+R[i,0,2]*dq[i,0]+R[i,1,2]*dq[i,1]+R[i,2,2]*dq[i,2]
        for j in range(dX.shape[2]):
            g=G[r,j]
            dX[v,0,j]+=x*g
            dX[v,1,j]+=y*g
            dX[v,2,j]+=z*g


@njit(cache=True,fastmath=True)
def strain(q,edge,L,face,A,T,weight):
    d=np.zeros_like(q)
    ecost=0.;tcost=0.
    for i in range(len(edge)):
        u,v=edge[i]
        x=q[u,0]-q[v,0];y=q[u,1]-q[v,1];z=q[u,2]-q[v,2]
        norm=max(math.sqrt(x*x+y*y+z*z),.0000005)
        e=norm/L[i]
        raw=max(0.,e-1.922)+min(0.,e-.40)
        soft=max(0.,e-1.784)+min(0.,e-.509)
        ecost+=3.5*raw*raw+.05*soft*soft
        factor=(7.*raw+.10*soft)*weight/(L[i]*norm)
        d[u,0]+=factor*x;d[u,1]+=factor*y;d[u,2]+=factor*z
        d[v,0]-=factor*x;d[v,1]-=factor*y;d[v,2]-=factor*z
    for i in range(len(face)):
        a,b,c=face[i]
        u=q[b,0]-q[a,0];v=q[b,1]-q[a,1];w=q[b,2]-q[a,2]
        x=q[c,0]-q[a,0];y=q[c,1]-q[a,1];z=q[c,2]-q[a,2]
        cx=v*z-w*y;cy=w*x-u*z;cz=u*y-v*x
        raw=math.sqrt(cx*cx+cy*cy+cz*cz)
        area=max(raw,.00005)
        dot=cx*T[i,0]+cy*T[i,1]+cz*T[i,2]
        B=dot/A[i]
        D=area/A[i]
        C=dot/area
        b0=min(0.,B-.18)
        d0=min(0.,D-.146)
        c0=min(0.,C-.50)
        c1=min(0.,C-.67)
        tcost+=4.5*b0*b0+1.4*d0*d0+.21*c0*c0+.012*c1*c1
        cosine=.42*c0+.024*c1
        factor=(9.*b0/A[i]+cosine/area)*weight
        along=((2.8*d0/A[i]-cosine*C/area)*weight/area) if raw>.00005 else 0.
        gx=cx*along+factor*T[i,0]
        gy=cy*along+factor*T[i,1]
        gz=cz*along+factor*T[i,2]
        bu=y*gz-z*gy;bv=z*gx-x*gz;bw=x*gy-y*gx
        cu=gy*w-gz*v;cv=gz*u-gx*w;cw=gx*v-gy*u
        d[b,0]+=bu;d[b,1]+=bv;d[b,2]+=bw
        d[c,0]+=cu;d[c,1]+=cv;d[c,2]+=cw
        d[a,0]-=bu+cu;d[a,1]-=bv+cv;d[a,2]-=bw+cw
    return d,ecost*weight,tcost*weight


@njit(cache=True,fastmath=True)
def contact(q,pairs,axis,gap,wt,strength,threshold,dq):
    proj=np.empty(5,np.float32)
    dv=np.empty(5,np.float32)
    loss=0.
    for i in range(len(pairs)):
        for j in range(5):
            v=pairs[i,j]
            proj[j]=q[v,0]*axis[i,0]+q[v,1]*axis[i,1]+q[v,2]*axis[i,2]
            dv[j]=0.
        p=0 if proj[0]>proj[1] else 1
        k=2 if proj[2]<proj[3] else 3
        if proj[4]<proj[k]:k=4
        for u in range(2):
            for v in range(2,5):
                amount=max(0.,proj[u]-proj[v]+gap[i])
                coef=(1. if u==p and v==k else .45)*wt[i]*strength
                actual=min(amount,threshold) if threshold>0. else amount
                loss+=coef*actual*(2.*amount-actual)
                value=2.*coef*actual
                dv[u]+=value
                dv[v]-=value
        for j in range(5):
            v=pairs[i,j]
            for k in range(3):dq[v,k]+=dv[j]*axis[i,k]
    return loss


class Objective:
    def __init__(self,p,s,g,o,pressure,film,prior):
        raw=g.idx.numpy()
        self.idx=np.column_stack(np.divmod(raw,p.n)).astype('i')
        self.G=s.G.numpy()
        self.R=g.R.numpy()
        self.base=g.q.numpy()
        self.edge=g.edge.T.contiguous().numpy()
        self.face=g.face.T.contiguous().numpy()
        self.T=g.norm.numpy()
        self.L=g.length.numpy()
        self.A=g.area.numpy()
        self.contact=[x.numpy() for x in (g.contact,g.axis,g.margin,g.weight)]
        self.fair=getattr(g,'fair',None)
        self.pressure=pressure
        self.mask=p.mask.astype('f')[:,None,None]
        # Apply the graph normal matrix in the same control coordinates.
        matrix=p.lap.m
        L=sparse.csr_matrix((matrix.values().numpy(),matrix.col_indices().numpy(),
                              matrix.crow_indices().numpy()),shape=tuple(matrix.shape))
        self.smooth=(L.T@L).tocsr().astype('f')
        self.D=film.astype('f')
        self.baseline=getattr(o,'film_offset',None)
        self.o=o
        self.prior=prior
    def step(self,U):
        X=U*self.mask
        o=self.o
        q,extra,penalty=forward(self.idx,self.G,X,self.R,self.base,o.limit,.037*o.prior)
        dq,ce,ct=strain(q,self.edge,self.L,self.face,self.A,self.T,o.strain)
        cp=contact(q,*self.contact,self.pressure,o.soft,dq)
        value=ce+ct+cp+penalty
        if self.fair is not None:
            ff=self.fair
            residual=ff.A@(q-self.base)+ff.y
            value+=np.sum(residual*residual*ff.weight)
            dq+=ff.At@(2.*residual*ff.weight)
        dx=np.zeros_like(U)
        backward(self.idx,self.G,self.R,extra,dq,dx)
        lap=(self.smooth@X.reshape(len(X),-1)).reshape(X.shape)
        lam=.088*self.prior
        mu=.019*self.prior
        value+=lam*np.sum(X*lap)+mu*np.sum(U*U)
        dx+=np.float32(2.*lam)*lap
        if len(self.D):
            motion=(self.D@X.reshape(-1,len(self.D.T)).T).reshape(len(self.D),-1,3)
            if self.baseline is not None:motion+=self.baseline
            norm=np.sqrt(np.einsum('ijk,ijk->ij',motion,motion))
            hot=np.maximum(norm-o.film_margin,0.)
            value+=o.film_strength*np.sum(hot*hot)
            world=motion*(2.*o.film_strength*hot/np.maximum(norm,1.e-7))[:,:,None]
            dx+=(world.reshape(len(world),-1).T@self.D).reshape(dx.shape)
        return float(value),dx*self.mask+np.float32(2.*mu)*U


def minimize(p,s,g,o,pressure,film,prior,U,objective):
    engine=Objective(p,s,g,o,pressure,film,prior)
    X=torch.nn.Parameter(U.detach().permute(1,2,0).contiguous())
    if not getattr(o,'validated',False):
        # Compare the analytical gradients against the original independent
        # autograd objective once for each fitting job.
        full=objective()
        derivative=torch.autograd.grad(full,U)[0].permute(1,2,0).contiguous().numpy()
        value,slope=engine.step(X.detach().numpy())
        err=abs(float(full.detach())-value)/max(1.e-7,value)
        diff=np.linalg.norm(derivative-slope)/max(1.e-6,np.linalg.norm(derivative))
        print('  analytical check relative value/gradient',np.round([err,diff],6),flush=True)
        assert err<.002 and diff<.055
        o.validated=True
    optimizer=torch.optim.LBFGS([X],lr=.92,max_iter=o.iters,history_size=9,
               line_search_fn='strong_wolfe',tolerance_grad=1.e-7,tolerance_change=1.e-8)
    def closure():
        value,gradient=engine.step(X.detach().numpy())
        X.grad=torch.from_numpy(gradient)
        return torch.tensor(value)
    optimizer.step(closure)
    with torch.no_grad():U.copy_(X.permute(2,0,1))
