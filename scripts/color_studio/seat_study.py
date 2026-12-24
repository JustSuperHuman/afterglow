"""Audit flexion, waistband, hem, lateral and medial folds independently."""
from pressure import *
from stance import live
import argparse,torch

def groups(a,iv):
    p=a.p[iv]*1000.
    A=p[:,:2].mean(1);B=p[:,2:].mean(1)
    xyz=(A+B)*.5
    span=np.linalg.norm(A-B,axis=1)
    sign=A[:,0]*B[:,0]
    x,y,z=xyz.T
    side=sign>0.
    proximal=np.minimum(A[:,1],B[:,1])>a.hy*1000.-205.
    anterior=(z>a.head('Hips')[2]*1000.-38.)
    n=np.full(len(p),'fold',dtype='<U15')
    n[~side]='opposite'
    n[side&proximal&anterior&(abs(x)<72.)]='medial'
    n[side&proximal&anterior&(abs(x)>=72.)]='lateral'
    n[side&proximal&~anterior]='rear'
    n[(span<35.)&(abs(x)<10.)]='center'
    n[(span>270.)&side]='trunk'
    return n,span

def audit(a,o):
    m,w,rows=live(o.cap,a.who)
    ids,f=whole(a,'Pelvis','')
    surf=Surface(a.p[ids],f)
    skin=Skin(a,ids,normals=False)
    total=[];index=[]
    if o.focus:
        d=np.load(W/'metrics'/f'{a.who}-{o.focus}-fold.npz')
        use=np.isin(rows,d['rows'])
        m=m[use];w=w[use];rows=rows[use]
    start=time.monotonic()
    print('poses',a.who,len(m),'vertices',len(ids),flush=True)
    for i in range(0,len(m),21):
        y=to_np(skin.evaluate(m[i:i+21],w[i:i+21],False)[0])
        r,iv=scan(y,surf,np.arange(len(y)))
        if len(r):
            total.append(ids[iv]);index.append(rows[i+r])
        if not i%420:print(i,round(time.monotonic()-start,1),flush=True)
    iv=np.concatenate(total)if total else np.zeros((0,5),int)
    index=np.concatenate(index)if index else np.zeros(0,int)
    cat,span=groups(a,iv)
    for k in np.unique(cat):
        sel=cat==k
        u,c=np.unique(index[sel],return_counts=True)
        print(k,len(u),int(sel.sum()),'range',np.rint(np.percentile(span[sel],[0,50,100])).astype(int),'top',u[np.argsort(-c)[:8]],flush=True)
    np.savez(W/'metrics'/f'{a.who}-{o.dest}-seat.npz',source=a.first[iv],rows=index,groups=cat,span=span,iv=iv,active=rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest');p.add_argument('--tag',default='trial52');p.add_argument('--cap',default='motion59')
    p.add_argument('--focus');p.add_argument('--who',nargs='+',default=PAIR[::-1])
    o=p.parse_args()
    torch.set_num_threads(3);set_num_threads(4)
    for who in o.who:audit(ready(who,o.tag),o)
