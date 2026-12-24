"""Localized attachment-versus-body contact diagnostics for Ms Color."""
import json
from astraskin_dense_ms import *
from astraskin_dense_neck import faces_edges
from studio import relative
from scipy.spatial.transform import Rotation
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from types import SimpleNamespace

hit_rows=[(15598,15605),(60403,60408),(60858,60863),(61585,61592),(62109,62111),(62785,62792)]
def selected_rows(pad=0):
    return np.concatenate([np.arange(u-pad,v+pad+1)for u,v in hit_rows])
def skin_patch(a,k):
    x,y,z=a.p.T*1.e3
    u,v,w=k.p.T*1.e3
    torso=(a.first<a.offsets[3])|(a.first>=a.offsets[5])
    body=torso&(abs(x)<148.)&(y>1338.)&(z<81.)
    scalp=(v>1542.)&(abs(u)<106.)&(w<45.)
    ib,ih=np.flatnonzero(body),np.flatnonzero(scalp)
    bf=mapped_faces(a,ib)
    lut=np.full(len(k.p),-1);lut[ih]=np.arange(len(ih))
    hf=lut[k.f[scalp[k.f].all(1)]].astype(np.int32)
    return SimpleNamespace(ib=ib,ih=ih,raw=a.first[ib],b=a.p[ib]*1000.,h=k.p[ih]*1000.,bf=bf,hf=hf,
                           slot=np.searchsorted(a.offsets,a.first[ib],side='right')-1)
def assemblage(p):
    n=len(p.b)
    B=np.concatenate([p.b,p.h])
    ef=faces_edges(p.bf)[0];eh=faces_edges(p.hf)[0]
    return Surface(B,p.hf+n,ef),Surface(B,p.bf,eh+n)
def details(p,c):
    z=np.concatenate([p.b,p.h])
    b,h=[],[]
    for e,f in c:
        incoming=np.column_stack([e,f])
        if not len(incoming):continue
        if np.min(e)>=len(p.b):
            b.append(f)
            h.append(e-len(p.b))
        else:
            b.append(e)
            h.append(f-len(p.b))
    if not b:return None
    bv=np.unique(np.concatenate([x.ravel() for x in b]))
    hv=np.unique(np.concatenate([x.ravel() for x in h]))
    def span(pt):return np.rint(np.stack([pt.min(0),pt.mean(0),pt.max(0)])).astype(int).tolist()
    return (sum(len(l)for l in b),span(p.b[bv]),span(p.h[hv]),np.bincount(p.slot[bv]).tolist())
def drivers(a,m):
    out=[]
    for key in ['Neck','Head']:
        u=a.idx[key]
        R=relative(m,u,a.parents[u])
        out.append(R)
    return np.stack(out,axis=1)
def ready_ms(tag='studio47'):
    a=ready('ms-color',tag)
    k=head(a)
    return a,k,Reader(a,'set100')
def record():
    a,k,r=ready_ms()
    p=skin_patch(a,k)
    print('skin',len(p.ib),len(p.ih),len(p.bf),len(p.hf),flush=True)
    rows=selected_rows(2)
    m=a.canonical(r.matrices(rows),'Spine2')
    w=r.coefs(rows)
    body=Live(a,p.ib,normals=True)
    q,R=body.pose(m,w,maps=True)
    n0=body.normal.numpy()+(w[:,body.active]@body.fields[1].numpy()).reshape(q.shape)
    n=norm(np.einsum('bvij,bvj->bvi',R,n0))
    q*=1000.
    H=k.evaluate(m,p.ih)*1000.
    panel=assemblage(p)
    bank=np.concatenate([drivers(a,r.matrices(slice(j,j+1500))) for j in range(0,len(r.store),1500)])
    labels,M,U=motions(a,['staged34'])
    staged=drivers(a,M)
    print('joints',[(j,a.joints[a.parents[a.idx[j]]])for j in ('Neck','Head')])
    for i,row in enumerate(rows):
        if row not in [15598,15601,15605,60406,60860,61589,62110,62789]:continue
        v=np.concatenate([q[i],H[i]])
        c=[s.pairs(v)for s in panel]
        print(row,'rotation',Rotation.from_matrix(bank[row]).as_rotvec(degrees=True).round(2).tolist(),'hits',details(p,c),flush=True)
    for k0,data in [('bank',bank),('staged',staged)]:
        angles=Rotation.from_matrix(data.reshape(-1,3,3)).as_rotvec(degrees=True).reshape(len(data),2,3)
        print(k0,np.percentile(angles,[0,50,100],axis=0).round(2).tolist())
    np.savez(OUT/'studio47-posterior.npz',**vars(p),q=q,n=n,n0=n0,R=R,H=H,bank=bank,staged=staged,rows=rows)
def dataset():
    with np.load(OUT/'studio47-posterior.npz')as f:
        return SimpleNamespace(**dict(f))
if __name__=='__main__':record()
