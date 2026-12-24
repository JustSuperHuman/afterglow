"""Scan 66,106 poses for narrow tissue folds and chin/occiput proximity."""
from astraskin_dense_verify import *
import scipy.spatial as spatial

def sample(p,mask,radius):
    ids=np.flatnonzero(mask)
    q=p[ids]
    out=[]
    dist=np.full(len(q),1.e9)
    while dist.max()>radius:
        i=int(dist.argmax())
        out.append(ids[i])
        dist=np.minimum(dist,length(q-q[i]))
    return np.array(out)
@njit(parallel=True)
def proximity(q,a,b):
    out=np.empty(len(q),np.float32)
    for r in prange(len(q)):
        low=1.e12
        for i in a:
            for j in b:
                x=q[r,i,0]-q[r,j,0]
                y=q[r,i,1]-q[r,j,1]
                z=q[r,i,2]-q[r,j,2]
                d=x*x+y*y+z*z
                if d<low:low=d
        out[r]=np.sqrt(low)
    return out
def runs(rows):
    rows=np.unique(rows)
    return [(int(q[0]),int(q[-1])) for q in np.split(rows,np.flatnonzero(np.diff(rows)!=1)+1) if len(q)]
def scan(a,opt):
    r=Reader(a,'set100')
    b=a.p*1000.
    x,y,z=b.T
    head=(a.first<a.offsets[1])
    body=(a.first<a.offsets[2])
    zones=[head&(abs(x)<72)&(y>1558)&(y<1612)&(z>87),
           body&(abs(x)<132)&(y>1417)&(y<1504)&(z>69),
           head&(abs(x)<78)&(y>1616)&(y<1683)&(z<-8),
           body&(abs(x)<96)&(y>1495)&(y<1566)&(z<-18)]
    samples=[sample(b,m,8.5) for m in zones]
    masks=[head&(abs(x)<68)&(y>1558)&(y<1621)&(z<6),
           body&(abs(x)<71)&(y>1465)&(y<1515)&(z>45)&(z<101)]
    if opt.fullfront:
        masks[1]=body&(abs(x)<124)&(y>1416)&(y<1559)&(z>27)
    used=np.logical_or.reduce(masks)
    used[np.concatenate(samples)]=True
    ids=np.flatnonzero(used)
    lut=np.full(len(b),-1);lut[ids]=np.arange(len(ids))
    f=mapped_faces(a,ids)
    pts=b[ids][f]
    val=length(np.cross(pts[:,1]-pts[:,0],pts[:,2]-pts[:,0]))
    selections=[]
    for mask in masks:
        hit=mask[ids][f].all(1)&(val>.072)
        selections.append((f[hit],val[hit].astype('f')))
    samples=[lut[s]for s in samples]
    if opt.name!='original':apply_both(a,opt.name)
    actor=Active(a,ids)
    print('samples',list(map(len,samples)),'fold faces',[len(m[0])for m in selections],
          'vertices',len(ids),'active columns',len(actor.active),flush=True)
    rows=np.arange(len(r.store))
    if opt.limit:rows=rows[:opt.limit]
    cap=opt.batch
    stats=[]
    begin=last=time.monotonic()
    for j in range(0,len(rows),cap):
        rr=rows[j:j+cap]
        m=r.matrices(rr)
        w=complete_weights(a,m,r.coefs(rr),r.spec['shapes'])
        Q,N=actor.run(a.canonical(m,'Spine2'),w)
        N/=np.maximum(length(N)[:,:,None],1.e-7)
        vals=[proximity(Q,samples[i],samples[i+1])[:,None]for i in (0,2)]
        vals.extend([signed(Q,N,faces,base)for faces,base in selections])
        stats.append(np.column_stack(vals))
        if time.monotonic()-last>31.:
            last=time.monotonic();print('progress',j+len(rr),len(rows),round(last-begin,1),'sec',flush=True)
    A=np.vstack(stats)
    np.savez(OUT/(opt.name+'-'+opt.tag+'-hazards.npz'),results=A,rows=rows,
             napePoints=b[ids][selections[0][0]].mean(1),chestPoints=b[ids][selections[1][0]].mean(1))
    for name,col,cut in [('chin',0,16.),('cranium',1,16.),('nape',2,.07),('chest',8,.07)]:
        rows=np.flatnonzero(A[:,col]<cut);pk=np.argmin(A[:,col])
        print(name,'peak',int(pk),round(float(A[pk,col]),4),'rows',len(rows),'runs',runs(rows)[:24],flush=True)
if __name__=='__main__':
    u=argparse.ArgumentParser()
    u.add_argument('tag');u.add_argument('name')
    u.add_argument('--limit',type=int,default=0)
    u.add_argument('--batch',type=int,default=136)
    u.add_argument('--fullfront',action='store_true')
    opt=u.parse_args()
    scan(ready('mr-color',opt.tag),opt)
