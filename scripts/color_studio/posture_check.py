"""Compare exact trunk vs thigh crossings and local folds for imported poses."""
from posture import *
from stance import *
from swivel import swivel,read_net
from cycle_eval import Reader
from motion import helper_rotations
from batched_response import coefficients
from body_check import torch,set_num_threads,Skin,Surface,record,to_np,classify,ready
import argparse,time

def groups(names):
    return np.array([0 if n=='trunk' else 1 if n.endswith('hip') else 2 if n.endswith('thigh')
            else 3 if n.endswith('knee') else 4 if n.endswith(('shoulder','upper')) else 5 for n in names])

class Inspect:
    def __init__(self,a):
        x,y,z=a.p.T
        use=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(y>a.knee-.130)&(abs(x)<.325)
        ids=np.flatnonzero(use)
        self.ids=ids
        lut=np.full(len(a.p),-1);lut[ids]=np.arange(len(ids))
        f=lut[a.f];f=f[(f>=0).all(1)]
        self.surf=Surface(a.p[ids],f)
        self.skin=Skin(a,ids,normals=False)
        names,index=classify(a,ids);self.group=groups(names)[index]
        self.xyz=a.p[ids]*1000.
    def run(self,m,w):
        counts=[]
        surf=self.surf
        for k in range(0,len(m),18):
            q=to_np(self.skin.evaluate(m[k:k+18],w[k:k+18],False)[0])
            nums,H=record(q,surf.edges,surf.f,surf.nodes,9000)
            for n,coll in enumerate(nums):
                if not coll:
                    counts.append(np.zeros(6,int));continue
                if coll>9000:l,r=surf.pairs(q[n])
                else:
                    e,t=H[n,:coll].T
                    l,r=surf.edges[e],surf.f[t]
                g=np.sort(np.column_stack([self.group[l[:,0]],self.group[r[:,0]]]),axis=1)
                z,x=g.T
                same=self.xyz[l[:,0],0]*self.xyz[r[:,0],0]>=0
                thorax=(z==0)&(x>=1)&(x<=3)
                chest=(z>=1)&(z<=3)&(x==4)
                hip=(z>=1)&(z<=2)&(x<=2)&same
                inner=(z>=1)&(x<=3)&~same
                local=(z==0)&(x==0)
                other=~(thorax|chest|hip|inner|local)
                counts.append([grp.sum()for grp in (thorax,chest,hip,inner,local,other)])
        return np.asarray(counts)
def run(o):
    specs=json.loads((W/'test'/(o.test+'.json')).read_text())
    for who in o.who:
        a=ready(who,o.tag)
        m,x,rows=live(o.cap,who)
        if o.swivel:
            m=swivel(a,m,read_net(a,o.swivel))
        inspect=Inspect(a)
        table=[]
        for t in specs:table.append(chain(a,m,t) if t is not None else m)
        ids0=np.flatnonzero(np.any(np.stack([np.max(abs(T-m),axis=(1,2,3))for T in table])>.000001,axis=0))
        D=np.load(W/'metrics'/f'{who}-studio32-pathTrialJ-total32.npz')
        g=groups(D['parts'])[D['pair']]
        sel=(g.min(1)<3)&(g.max(1)<=4)
        rows0=np.flatnonzero(np.isin(rows,D['rows'][sel]))
        ids=np.union1d(ids0,rows0)
        if o.focus:
            ids=np.union1d(rows0,np.flatnonzero(np.any(np.stack([np.max(abs(T-m),axis=(1,2,3))for T in table])>.067,axis=0)))
        print('risk',len(ids),len(rows0),'trunk/shoulder/hip/inner/waist/other',flush=True)
        results=[]
        for k,T in enumerate(table):
            y=helper_rotations(a,T[ids].copy(),{k:v for k,v in a.profile.items()if k!='Thumb'},copy=False)
            W0=coefficients(a,y,10)
            start=time.monotonic()
            hits=inspect.run(y,W0)
            results.append(hits)
            z=hits[:,[0,1,2,4]].sum(1)
            print(who,k,'poses',int((z>0).sum()),'by region',np.sum(hits>0,0),'total',hits.sum(0),'time',round(time.monotonic()-start,1),flush=True)
            show=np.argsort(-z)
            print([(int(rows[ids[i]]),int(z[i]))for i in show[:12]if z[i]>0],flush=True)
            np.savez(W/'metrics'/f'{who}-{o.test}-fold.npz',hits=np.stack(results),rows=rows[ids])
        del a,inspect,table,m
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('test');p.add_argument('--tag',default='studio47');p.add_argument('--cap',default='fingers49');p.add_argument('--swivel',default='swivel50')
    p.add_argument('--focus',action='store_true')
    p.add_argument('--who',choices=PAIR,nargs='+',default=PAIR)
    torch.set_num_threads(4);set_num_threads(6)
    run(p.parse_args())
