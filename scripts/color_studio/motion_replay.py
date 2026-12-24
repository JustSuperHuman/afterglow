"""Evaluate contact controls, starting at the same instant in the source
clock. The pre-arm cache contains the current clavicle, wrist and hand poses.
"""
from arm_field import *
from cycle_eval import Reader
from arm_assess import restore
from batched_response import coefficients
from stance import live
import argparse,time

def replay(a,m,params):
    c=controls(a,m)
    y,roll,clavicle=response(*c[:2],params,return_frame=True)
    out=restore(a,m,place(a,m,y,c,roll,clavicle),False)
    return out,coefficients(a,out,8),y,c[0]

class Preview:
    """Read poses with the trial field without materializing an entire clock."""
    def __init__(self,who,source,field):
        self.a=Model(who,'trial52',weld=False)
        self.bank=Reader(self.a,source)
        self.store=self.bank.store
        self.name=self.bank.name
        self.spec=dict(self.bank.spec);self.spec['shapes']=self.a.names
        self.fields=read(self.a,field)
        self.key=None
    def evaluate(self,ids):
        k=np.asarray(ids).tobytes()
        if k!=self.key:
            m=self.bank.matrices(ids)
            mat,w,_,_=replay(self.a,m,self.fields)
            self.m=mat.astype('f').astype(float)
            self.w=w.astype('f')
            self.key=k
        return self.m,self.w
    def gather(self,ids):
        # A single fit check can contain many small, discontinuous windows.
        # Replay them in large groups and reuse results across contact tests.
        rows=np.unique(ids)
        batch=[self.evaluate(rows[i:i+928]) for i in range(0,len(rows),928)]
        self.lut=np.full(len(self.store),-1);self.lut[rows]=np.arange(len(rows))
        self.pose=np.concatenate([p for p,_ in batch])
        self.coef=np.concatenate([c for _,c in batch])
    def matrices(self,ids):
        if hasattr(self,'lut') and np.all(self.lut[ids]>=0):return self.pose[self.lut[ids]]
        return self.evaluate(ids)[0]
    def coefs(self,ids):
        if hasattr(self,'lut') and np.all(self.lut[ids]>=0):return self.coef[self.lut[ids]]
        return self.evaluate(ids)[1]

def make(a,o):
    data=Reader(a,o.source)
    fields=read(a,o.field)
    if o.sparse:
        dest=W/'perform'/'battery'/o.dest
        dest.mkdir(parents=True,exist_ok=True)
        origin=(dest.parent/o.source/(a.who+'-long.npz'))
        header=dict(np.load(origin))
        rows=live(o.source,a.who)[2]
        m=header['mat'][rows].astype(float)
        out,w,_,_=replay(a,m,fields)
        header['mat'][rows]=out;header['w'][rows]=w
        target=dest/origin.name
        assert not target.exists()
        np.savez(target,**header)
    p=W/'test'/o.dest
    p.mkdir(parents=True,exist_ok=True)
    f=p/(a.who+'-cycles')
    spec=dict(data.spec);spec['shapes']=a.names
    assert not f.with_suffix('.bin').exists()
    t=time.monotonic();means=[];basis=[]
    with f.with_suffix('.bin').open('wb')as dest:
        for i in range(0,len(data.store),1100):
            count=min(1100,len(data.store)-i)
            m=data.matrices(slice(i,i+count))
            out,w,y,x=replay(a,m,fields)
            means.append(y.astype('f'))
            if o.cache:basis.append(x.astype('f'))
            z=np.c_[out.transpose(0,1,3,2).reshape(len(y),-1),w]
            assert np.isfinite(z).all()
            z.astype('<f4').tofile(dest)
            if i%11000==0:print(a.who,i,round(time.monotonic()-t,2),flush=True)
    f.with_suffix('.json').write_text(json.dumps(spec))
    if o.cache:np.save(p/(a.who+'-x.npy'),np.concatenate(basis))
    np.save(p/(a.who+'-y.npy'),np.concatenate(means))
    print('saved',a.who,len(Reader(a,o.dest).store),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest');p.add_argument('--tag',default='trial52')
    p.add_argument('--source',default='march118');p.add_argument('--field',default='soft108')
    p.add_argument('--cache',action='store_true');p.add_argument('--sparse',action='store_true')
    p.add_argument('--who',nargs='+',default=PAIR)
    o=p.parse_args()
    for who in o.who:make(Model(who,o.tag,weld=False),o)
