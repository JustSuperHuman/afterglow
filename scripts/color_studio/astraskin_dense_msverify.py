"""Additional exhaustive fold test and subframe interpolation checks for the Ms Color neck."""
from astraskin_dense_mscheck import *
from astraskin_dense_mslimit import amount, release
from scipy.spatial.transform import Rotation
import argparse

def micro(a,k,r,z):
    ids,f=headpatch(a,k,high=1584.5,width=49.,zmax=15.,low=1563.)
    s=Surface(k.p[ids],f)
    rows=np.arange(len(r.store))
    active=np.flatnonzero(z[:,7]>1.e-9)
    prior=r.adjacent()
    pairs=np.flatnonzero((z[:,7]>1.e-9)|(z[prior,7]>1.e-9))
    H,N=a.idx['Head'],a.idx['Neck']
    def matrix(R):
        m=a.bind(len(R))
        m[:,H,:3,:3]=R
        m[:,H,:3,3]=a.jp[H]-R@a.jp[H]
        return m
    def steps(R):
        now=R[len(pairs):]
        then=R[:len(pairs)]
        d=Rotation.from_matrix(now@then.swapaxes(1,2)).as_rotvec()
        out=[]
        for t in (.25,.5,.75):
            out.append(Rotation.from_rotvec(d*t).as_matrix()@then)
        return np.concatenate(out)
    influence=np.unique(k.J[ids][k.w[ids]>1.e-7])
    print('narrow',len(ids),'vertices',len(f),'faces','influence',[a.joints[j]for j in influence],flush=True)
    assert set(influence).issubset({H,N})
    contact=[]
    start=last=time.monotonic()
    for j in range(0,len(rows),224):
        m=r.matrices(rows[j:j+224])
        p=k.evaluate(a.canonical(apply(a,m),'Spine2'),ids)*1.e3
        contact.extend(s.count(p).tolist())
        if time.monotonic()-last>30.:
            last=time.monotonic()
            print('all clock rows',len(contact),'of',len(rows),'peak',max(contact),'seconds',round(last-start,1),flush=True)
    out=dict(clock=len(contact),triangles=len(f),intersecting=int(np.count_nonzero(contact)),peak=int(max(contact)),
             intervals=runs(np.flatnonzero(contact)))
    print('clock',out,flush=True)
    m=r.matrices(np.r_[prior[pairs],pairs])
    raw=relative(m,H,N)
    done=relative(apply(a,m),H,N)
    for label,seq in [('rawSlerpThenLimit',apply(a,matrix(steps(raw)))),('limitedThenSlerp',matrix(steps(done)))]:
        q=[]
        for i in range(0,len(seq),160):
            q.extend(s.count(k.evaluate(seq[i:i+160],ids)*1.e3).tolist())
        record=dict(interpolated=len(seq),intersecting=int(np.count_nonzero(q)),peak=int(max(q)),
                    endingRows=runs(pairs[np.flatnonzero(q)%len(pairs)]))
        out[label]=record
        print(label,record,flush=True)
    return out

def jaw(a,k,r,z):
    # Every altered frame regardless of conservative distance, not just the nearest.
    active=np.flatnonzero(z[:,7]>1.e-9)
    _,b,h=regions(a,k)[0]
    bi,hi,A,B=make(a,k,b,h)
    block=Quick(a,bi)
    q=[]
    for i in range(0,len(active),32):
        rows=active[i:i+32]
        m=apply(a,r.matrices(rows))
        w=complete_weights(a,m,r.coefs(rows),r.spec['shapes'])
        m=a.canonical(m,'Spine2')
        F=np.concatenate([block.fast(m,w),k.evaluate(m,hi)],1)*1.e3
        q.extend((A.count(F)+B.count(F)).tolist())
    out=dict(rows=len(active),intersecting=int(np.count_nonzero(q)),peak=int(max(q)),intervals=runs(active[np.flatnonzero(q)]))
    print('jaw',out,flush=True)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='studio47')
    p.add_argument('--batch',default='trial2')
    opt=p.parse_args()
    a,k,r=ready_ms(opt.tag)
    name=opt.tag+'-nape-'+opt.batch
    z=np.load(OUT/(name+'-clock.npz'))['summary']
    data=dict(jaw=jaw(a,k,r,z))
    data['micro']=micro(a,k,r,z)
    save_summary(name+'-verify',data)
