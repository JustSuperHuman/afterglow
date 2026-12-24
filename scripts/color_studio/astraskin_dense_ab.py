"""Identify all local compression hazards and separate inherited jaw/neck contacts."""
from astraskin_dense_verify import *

def selection(kind):
    return (np.r_[11473:11483,15596:15608,19926:19943] if kind=='nape'
            else np.r_[33712:33740,47046:47059,57115:57123])
def one(a,r,tag,name,kind):
    layer=fetch(a,name,kind)
    p=region(a,kind)
    rows=selection(kind)
    m=a.canonical(r.matrices(rows),'Spine2')
    X=complete_weights(a,m,r.coefs(rows),r.spec['shapes'])
    gate=X[:,p.cols]@layer.gate
    active=np.isin(p.ids,layer.ix)
    tri=p.faces[active[p.faces].any(1)]
    b=p.b[tri]
    area=length(np.cross(b[:,1]-b[:,0],b[:,2]-b[:,0]))
    tri=tri[area>.072];area=area[area>.072]
    count=Surface(p.b,p.faces)
    base=Live(a,p.ids,normals=True)
    Q,N=base.pose(m,X);Q=Q.astype(float)*1.e3
    R=to_np(maps(a,m,p.ids))
    np.savez(OUT/f'{tag}-{kind}-train.npz',q=Q,n=N,R=R,k=X[:,p.cols],rows=rows,raw=p.raw)
    apply_patch(a,layer.file)
    after=Live(a,p.ids,normals=True)
    P,B=after.pose(m,X);P=P.astype(float)*1.e3
    results=[]
    for i,row in enumerate(rows):
        info=[int(row),r.name(row),round(float(gate[i]),3)]
        for v,n in [(Q,N),(P,B)]:
            e,t=count.pairs(v[i])
            hit=np.column_stack([e,t])
            hit=hit[active[hit].any(1)]
            z=signed(v[i:i+1].astype('f'),n[i:i+1].astype('f'),tri,area.astype('f'))[0]
            sample=[len(hit),int(z[4]),round(float(z[0]),3)]
            if len(hit):
                t=p.b[hit]
                x,y=t[:,:2].mean(1),t[:,2:].mean(1)
                j=np.argmax(length(x-y))
                sample+=[round(float(length(x[j]-y[j])),2),x[j].round().astype(int).tolist(),y[j].round().astype(int).tolist()]
            info.append(sample)
        results.append(info)
        if row in [11477,15601,19931,19934,19937,33717,33725,33734,47052,57118]:print(*info,flush=True)
    return results
if __name__=='__main__':
    u=argparse.ArgumentParser()
    u.add_argument('tag');u.add_argument('name')
    o=u.parse_args()
    a=ready('mr-color',o.tag);r=Reader(a,'set100')
    for k in ('nape','chest'):
        save_summary(f'{o.name}-{o.tag}-{k}-sample',one(a,r,o.tag,o.name,k))
