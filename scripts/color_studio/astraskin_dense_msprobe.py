"""Measure progression of self-contact in Ms Color's Head and upper collar."""
from astraskin_dense_msdiag import *
from astraskin_dense_mslimit import apply,rotate,backward,amount
def submesh(points,f,mask):
    ids=np.flatnonzero(mask)
    lut=np.full(len(mask),-1)
    lut[ids]=np.arange(len(ids))
    return ids,lut[f[mask[f].all(1)]].astype(np.int32)
def headpatch(a,k,high=1620.,zmax=22.,width=70.,low=1536.):
    x,y,z=k.p.T*1000.
    h,hf=submesh(k.p,k.f,(y>low)&(y<high)&(z<zmax)&(abs(x)<width))
    b,j,ix=np.unique(np.round(k.p[h]*1.e3,4),axis=0,return_index=True,return_inverse=True)
    f=ix.ravel()[hf].astype(np.int32)
    ok=(np.diff(np.sort(f,axis=1),axis=1)>0).all(1)
    f=f[ok]
    return h[j],f
def probe():
    a,k,r=ready_ms()
    print('parents',a.joints[a.parents[a.idx['Head']]],a.joints[a.parents[a.idx['Neck']]],flush=True)
    hi,hf=headpatch(a,k)
    b=k.p[hi]*1.e3
    s=Surface(b,hf)
    print('headpatch',len(b),len(hf),flush=True)
    angles=np.r_[np.arange(0,36.,5.),np.arange(36.,62.,1.),65.,70.]
    m=rotate(a,a.bind(len(angles)),-angles)
    p=k.evaluate(m,hi)*1000.
    for j,phi in enumerate(angles):
        edges,faces=s.pairs(p[j])
        centers1=b[edges].mean(1)
        centers2=b[faces].mean(1)
        g=length(centers1-centers2)
        print(int(phi),len(edges),np.round([np.max(g,initial=0),np.sum(g>10.),np.sum(g>30.)],2),end=' ')
        if len(g):
            u=g.argmax()
            print(np.rint([centers1[u],centers2[u]]).astype(int).tolist())
        else:print()
    print('test',flush=True)
    rows=selected_rows(2)
    raw=r.matrices(rows)
    trial=apply(a,raw)
    pitch=lambda x:backward(relative(x,a.idx['Head'],a.idx['Neck']))
    p0=pic=pitch(raw)
    x0=backward(relative(raw,a.idx['Head'],a.idx['Spine2']))
    for key,m in [('raw',raw),('test',trial)]:
        whole=backward(relative(m,a.idx['Head'],a.idx['Spine2']))
        theta=pitch(m)
        inside=s.count(k.evaluate(a.canonical(m,'Neck'),hi)*1.e3)
        b0,h0=choose_surfaces(a,k)[1]
        x,y,z=a.p.T*1000.
        b0|=(y>1529.)&(z<28.)&(abs(x)<91.)
        ii,jj,s1,s2=make(a,k,b0,h0)
        actor=Quick(a,ii)
        M=a.canonical(m,'Spine2')
        pts=np.concatenate([actor.fast(M,r.coefs(rows)),k.evaluate(M,jj)],axis=1)*1.e3
        hit=s1.count(pts)+s2.count(pts)
        print(key,'head',np.sum(inside>0),np.max(inside),'body',np.sum(hit>0),np.max(hit),flush=True)
        for i,row in enumerate(rows):
            if key=='raw' and row not in [15601,60406,60860,61589,62110,62789]:continue
            if key=='test' and hit[i]==0 and row not in [15601,60406,60860,61589,62110,62789]:continue
            print(row,np.round([p0[i],x0[i],theta[i],whole[i]],2).tolist(),inside[i],hit[i],flush=True)
if __name__=='__main__':probe()
