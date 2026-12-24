"""Validate additive keys against unusual head angles, on-film and cross-linked poses."""
import os
from astraskin_dense_proof import *
from astraleg_densecpu import evaluate as fast_evaluate
from studio import tensor,tqmul,quat
from numba import njit,prange
import torch

class Active(Live):
    def __init__(self,a,ids):
        super().__init__(a,ids,normals=True)
        self.j=np.ascontiguousarray(to_np(self.J[self.inv]),dtype=np.int32)
        self.w=np.ascontiguousarray(to_np(self.W[self.inv]))
        self.d=np.ascontiguousarray(to_np(self.D[self.inv]))
    def run(self,m,w):
        x=m[:,self.joints]
        u=tensor(x[...,:3,:])
        q=tensor(quat(x[...,:3,:3]))
        tv=torch.cat((torch.zeros_like(q[...,:1]),u[...,3]),-1)
        Q=torch.cat((q,tqmul(tv,q)*.5),-1)
        a=tensor(w[:,self.active])
        out=[]
        for base,field in zip([self.bind,self.normal],self.fields):
            X=base+(a@field).view(len(x),len(self.ids),3)
            v=np.empty(tuple(X.shape),'f')
            fast_evaluate(self.j,self.w,self.d,to_np(u),to_np(Q),to_np(X),v)
            out.append(v)
            u[...,3]=0.
            Q[...,4:]=0.
        return out[0]*1.e3,out[1]

@njit(parallel=True)
def signed(Q,N,F,area):
    result=np.empty((len(Q),6),np.float32)
    for t in prange(len(Q)):
        q,n=Q[t],N[t]
        am=1.e6;cm=1.e6;xm=-1;ym=-1;z=0;small=0
        for r in range(len(F)):
            i,j,k=F[r,0],F[r,1],F[r,2]
            u0=q[j,0]-q[i,0];u1=q[j,1]-q[i,1];u2=q[j,2]-q[i,2]
            v0=q[k,0]-q[i,0];v1=q[k,1]-q[i,1];v2=q[k,2]-q[i,2]
            a=u1*v2-u2*v1;b=u2*v0-u0*v2;c=u0*v1-u1*v0
            x=n[i,0]+n[j,0]+n[k,0]
            y=n[i,1]+n[j,1]+n[k,1]
            h=n[i,2]+n[j,2]+n[k,2]
            prod=(a*x+b*y+c*h)/np.sqrt(max(1.e-12,x*x+y*y+h*h))
            alpha=prod/area[r]
            beta=prod/np.sqrt(max(1.e-12,a*a+b*b+c*c))
            if alpha<am:am=alpha;xm=r
            if beta<cm:cm=beta;ym=r
            if alpha<0:z+=1
            if alpha<.07:small+=1
        result[t,0]=am;result[t,1]=cm;result[t,2]=xm;result[t,3]=ym
        result[t,4]=z;result[t,5]=small
    return result
def dense_rows(p,reader,layer,mode):
    if mode=='all' or mode=='area':return np.arange(len(reader.store))
    F=reader.store[:,reader.num+layer.cols].astype(float)
    if layer.field.ndim==3:
        d=layer.field.reshape(len(layer.cols),-1)
        x=F@np.linalg.eigh(d@d.T)[1][:,-1]
    else:x=F@layer.gate
    rows=np.argsort(x)
    samples=[np.arange(0,len(x),137),rows[:145],rows[-370:]]
    # Extreme head and neck bend, and fast turnouts close to the original contact.
    for i in (5,14):
        k=np.argsort(F[:,i])
        samples.extend([k[:100],k[-100:]])
    samples+=[np.array([53190,47174,18189,10021]),np.arange(p.rows[0]-19,p.rows[-1]+19)]
    return np.unique(np.concatenate(samples))

def stats(a,p,layer,r,mode,block,opt):
    active=np.isin(p.ids,layer.ix)
    assert active.sum()==len(layer.ix)
    inside=p.faces[active[p.faces].any(1)]
    b=p.b[inside]
    base=length(np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0]))
    f=inside[base>.072]
    b=base[base>.072]
    if mode=='film':
        labels,M,X=motions(a,['staged34'])
        rows=np.arange(len(M))
    else:rows=dense_rows(p,r,layer,mode)
    if opt.limit:rows=rows[:opt.limit]
    step=opt.batch
    surfaces=differential(a,p.ids,p.faces,active) if mode!='area' else []
    print(opt.tag,p.kind,mode,'poses',len(rows),'positions',len(p.ids),'tri',len(f),
          'contact edges',[len(k.edges)for k in surfaces],flush=True)
    results=[];counts=[]
    start=time.monotonic()
    last=start
    for lo in range(0,len(rows),step):
        ix=rows[lo:lo+step]
        if mode=='film':m,w=M[ix],X[ix]
        else:
            m=r.matrices(ix)
            w=complete_weights(a,m,r.coefs(ix),r.spec['shapes'])
        m=a.canonical(m,'Spine2')
        Q,N=block.run(m,w)
        N/=np.maximum(length(N)[:,:,None],1.e-7)
        if lo==0:
            # Independent exact skin sample on the same motion and indices.
            ref=Skin(a,p.ids,device='cpu',normals=True)
            q0,n0=map(to_np,ref.evaluate(m[:2],w[:2],True))
            err=float(length(q0*1.e3-Q[:2]).max())
            dev=float(length(n0-N[:2]).max())
            print('checks',round(err,6),'mm, normal chord',round(dev,8),flush=True)
            assert err<.003 and dev<.000025
        result=signed(Q,N,f,base[base>.072].astype('f'))
        results.append(result)
        if len(surfaces):
            cnt=surfaces[0].count(Q)+surfaces[1].count(Q)
            if np.any(cnt): print('hits',ix[cnt>0],cnt[cnt>0],flush=True)
            counts.append(cnt)
        if time.monotonic()-last>35.:
            last=time.monotonic()
            print('progress',mode,p.kind,lo+len(ix),len(rows),round(last-start,1),'sec',flush=True)
    z=np.vstack(results)
    data=dict(poses=len(rows),active=int(active.sum()),triangles=len(f),elapsed=round(time.monotonic()-start,2),
              inverted=int(z[:,4].sum()),thin=int(z[:,5].sum()))
    if counts:
        u=np.concatenate(counts)
        data['contacts']={str(i):int(n) for i,n in zip(rows,u) if n}
    for key,j in [('area',0),('axis',1)]:
        m=np.argmin(z[:,j])
        data[key]=dict(minimum=float(z[m,j]),row=int(rows[m]),p=np.round(p.b[f[int(z[m,j+2])]].mean(0),2).tolist())
    print(p.kind,mode,data,flush=True)
    return data
def run():
    u=argparse.ArgumentParser()
    u.add_argument('tag');u.add_argument('name')
    u.add_argument('modes',nargs='+',choices=['film','area','risk','all'])
    u.add_argument('--kinds',nargs='+',choices=['nape','chest'],default=['nape','chest'])
    u.add_argument('--batch',type=int,default=56)
    u.add_argument('--limit',type=int,default=0)
    opt=u.parse_args()
    a=ready('mr-color',opt.tag)
    r=Reader(a,'set100')
    layers=apply_both(a,opt.name)
    for key in opt.kinds:
        p=region(a,key)
        block=Active(a,p.ids)
        for test in opt.modes:
            out=stats(a,p,layers[key],r,test,block,opt)
            save_summary(f'{opt.name}-{opt.tag}-{key}-{test}{opt.limit}',out)
if __name__=='__main__':run()
