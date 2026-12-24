"""Generate plausible contact planes from the skinned surfaces.
Keep the nearest points by region at every sample in looped motion.
"""
from touch_samples import *
from cycle_eval import Reader
from stance import live
import argparse,time
def batches(a,g,o):
    heads=2 if a.who=='mr-color'else 1
    # Never decimate fingertips, opposing fingers and the medial forearm
    # into the same patch. The upper arm has its own proximal controller.
    names=g.names
    tr=np.flatnonzero(np.isin(names,['head','trunk','leg']))
    categories=np.zeros(len(names))
    categories[names=='head']=1
    categories[names=='leg']=2
    ids=lambda ix:torch.as_tensor(ix,device=DEFAULT_DEVICE,dtype=torch.long)
    combos=[]
    for side,other in [('L','R'),('R','L')]:
        dst=np.flatnonzero(np.isin(names,[other+'hand',other+'forearm',other+'upper']))
        upper=g.sections[side+'upper']
        categories[dst]=3.
        # 0 static vs hand/fore. 1 opposite arm. 2 hand vs own upper arm.
        for field,ii in enumerate([g.sections[side+'hand'],g.sections[side+'forearm']]):
            combos.append((field,0,ids(ii),ids(tr),ids([0,2,6,12,21,35,52,79] if not field else [0,3,9,19,36])))
            combos.append((field,1,ids(ii),ids(dst),ids([0,3,8,19,39]if not field else [0,5,16])))
            if not field:combos.append((field,2,ids(ii),ids(upper),ids([0,6,20])))
        if getattr(o,'distal',False):
            # The lower humerus shares the elbow pivot, but receives no
            # forearm swing. Include it against hips and raised knees.
            xyz=a.p[g.ids[upper]]
            elbow=upper[np.abs(xyz[:,0])>a.elbow-.128]
            core=np.flatnonzero(np.isin(names,['leg','head']))
            assert len(elbow)>15
            combos.append((2,0,ids(elbow),ids(core),ids([0,2,6,14])))
    code=tensor(categories)
    HI=ids(np.flatnonzero(np.char.endswith(names,'upper')))
    code[HI]=4.
    def pairs(c,n):
        cells=[]
        rr=torch.arange(len(c),device=DEFAULT_DEVICE)[:,None]
        for field,opp,i,j,k in combos:
            d=torch.cdist(c[:,i],c[:,j],compute_mode='use_mm_for_euclid_dist')
            d-=g.s[j][None,None,:]
            v,which=torch.min(d,dim=2)
            v-=g.s[i][None,:]
            rank=torch.argsort(v,dim=1)[:,k]
            source=i[rank];target=j[which[rr,rank]]
            P=c[rr,source];Q=c[rr,target];N=n[rr,target]
            r=g.s[source]+g.s[target]
            cat=code[target]
            gap=v[rr,rank]
            a=torch.full_like(r,float(field))
            b=torch.full_like(r,float(opp))
            cells.append(torch.cat([P,Q,N,torch.stack([r,a,b,cat,gap],-1)],-1))
        return torch.cat(cells,-2).reshape(len(c),2,-1,14)
    return pairs

def work(a,o):
    g=Samples(a,o.density);pairs=batches(a,g,o)
    data=Reader(a,o.source)
    rows=np.arange(0,data.steps[-1],o.stride)
    folder=W/'work'/o.dest;folder.mkdir(exist_ok=True,parents=True)
    dst=folder/(a.who+'-contacts.npy')
    t=time.monotonic()
    out=None
    for i in range(0,len(rows),o.size):
        r=rows[i:i+o.size]
        m=data.matrices(r);w=data.coefs(r)
        z=to_np(pairs(*g.xyz(m,w,raw=True)))
        if out is None:
            out=np.lib.format.open_memmap(dst,mode='w+',dtype='f',shape=(len(rows),*z.shape[1:]))
        out[i:i+len(r)]=z
        if not (i%(100*o.size)):
            print('samples',i,'seconds',round(time.monotonic()-t,1),flush=True)
    out.flush()
    print(a.who,len(out),'any near',np.sum(out[...,13].min((1,2))<10),'sec',round(time.monotonic()-t,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest');p.add_argument('--who',nargs='+',default=PAIR)
    p.add_argument('--tag',default='trial52');p.add_argument('--source',default='motion59')
    p.add_argument('--density',type=float,default=1.28)
    p.add_argument('--stride',type=int,default=1);p.add_argument('--size',type=int,default=24)
    torch.set_num_threads(3)
    o=p.parse_args()
    for who in o.who:work(Model(who,o.tag),o)
