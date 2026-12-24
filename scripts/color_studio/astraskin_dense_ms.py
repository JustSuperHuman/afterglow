"""Check the separate head against Ms Color's torso without counting its joined neck rim."""
from astraskin_dense_search import *
from attachments import head

def choose_surfaces(a,k):
    x,y,z=a.p.T*1.e3
    u,v,w=k.p.T*1.e3
    # The intentional matching rim is close to y=1538 mm. The face and
    # occiput are distinctly separate from the clothing and torso at rest.
    torso=(a.first<a.offsets[3])|(a.first>=a.offsets[5])
    region=torso&(abs(x)<113.)&(y>1370.)&(y<1530.)
    covers=[
        (region&(z>74.),(abs(u)<66.)&(w>138.)&(v>1530.)&(v<1625.)),
        (region&(z<28.),(abs(u)<83.)&(w<11.)&(v>1580.)&(v<1740.))]
    return covers
def make(a,k,b,h):
    ib,ih=map(np.flatnonzero,(b,h))
    assert min(len(ib),len(ih))>0
    bf=mapped_faces(a,ib)
    faces=k.f[h[k.f].all(1)]
    lut=np.full(len(k.p),-1)
    lut[ih]=np.arange(len(ih))+len(ib)
    hf=lut[faces]
    def edges(f):
        return np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0)
    p=np.vstack([a.p[ib],k.p[ih]])
    return ib,ih,Surface(p,hf,edges(bf)),Surface(p,bf,edges(hf))
def run():
    a=ready('ms-color','studio47')
    k=head(a)
    r=Reader(a,'set100')
    b0,h0=zip(*choose_surfaces(a,k))
    body=[sample(a.p*1000.,b,8.)for b in b0]
    hair=[sample(k.p*1000.,h,8.)for h in h0]
    bi,hi=np.concatenate(body),np.concatenate(hair)
    ib=[np.arange(len(body[0])),np.arange(len(body[0]),len(bi))]
    ih=[len(bi)+np.arange(len(hair[0])),len(bi)+np.arange(len(hair[0]),len(hi))]
    active=Quick(a,bi)
    labels,M,U=motions(a,['staged34'])
    print('sample counts',list(map(len,body)),list(map(len,hair)),flush=True)
    results={}
    for mode in ('staged','dense'):
        def batches(indices):
            if mode=='staged':m,w=M[indices],U[indices]
            else:
                m=r.matrices(indices)
                w=complete_weights(a,m,r.coefs(indices),r.spec['shapes'])
            return a.canonical(m,'Spine2'),w
        n=len(M) if mode=='staged' else len(r.store)
        dist=[]
        for j in range(0,n,220):
            m,w=batches(slice(j,j+220))
            Q=active.fast(m,w)
            H=k.evaluate(m,hi)
            q=np.concatenate((Q,H),axis=1)*1000.
            dist.append(np.stack([proximity(q,i,h) for i,h in zip(ib,ih)],axis=1))
        dist=np.vstack(dist)
        record={}
        for j,(label,b,h) in enumerate(zip(('mandible','occiput'),b0,h0)):
            hit=np.flatnonzero(dist[:,j]<18.)
            inspect=np.union1d(hit,np.argsort(dist[:,j])[:32])
            bt,ht,one,two=make(a,k,b,h)
            ck=Quick(a,bt)
            counts=[]
            for off in range(0,len(inspect),32):
                m,w=batches(inspect[off:off+32])
                q=np.concatenate([ck.fast(m,w),k.evaluate(m,ht)],1)*1000.
                counts.extend((one.count(q)+two.count(q)).tolist())
            counts=np.asarray(counts)
            ix=inspect[counts>0]
            entry=dict(poses=n,minSampledDistanceMm=round(float(dist[:,j].min()),3),nearest=int(dist[:,j].argmin()),
                       precisePoses=len(inspect),hits=len(ix),windows=runs(ix),peak=int(counts.max()))
            record[label]=entry
            print(mode,label,entry,flush=True)
        results[mode]=record
    save_summary('studio47-head-check',results)
if __name__=='__main__':run()
