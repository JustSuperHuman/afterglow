"""Full Ms Color source-clock sweep of the guarded Head, nape and separate scalp."""
from astraskin_dense_msprobe import *
from astraskin_dense_mslimit import descendants
from scipy.spatial import cKDTree
from studio import position
import json,argparse

def regions(a,k):
    x,y,z=a.p.T*1.e3
    u,v,w=k.p.T*1.e3
    torso=((a.first<a.offsets[3])|(a.first>=a.offsets[5]))&(y>1362.)
    return [
        ('chin',torso&(abs(x)<125)&(z>73.)&(y<1531.),(abs(u)<67.)&(v>1534.)&(v<1629.)&(w>136.)),
        ('rear',torso&(abs(x)<133.)&(z<30.),(abs(u)<95.)&(w<20.)&(v>1580.)&(v<1769.)),
        ('joint',(abs(u)<72.)&(v>1536.)&(v<1570.)&(w<22.),(abs(u)<74.)&(v>1604.)&(v<1655.)&(w<23.))]

def samples(a,k,reg):
    b=[sample(a.p*1000.,m,7.7)for _,m,_ in reg[:2]]
    h=[sample(k.p*1000.,m,7.7)for _,_,m in reg]+[sample(k.p*1000.,reg[2][1],6.5)]
    mask=list(map(len,b+h))
    print('counts',mask,flush=True)
    cut=np.cumsum(mask)[:-1]
    ii=np.split(np.arange(sum(mask)),cut)
    pairs=[(ii[0],ii[2]),(ii[1],ii[3]),(ii[5],ii[4])]
    active=Quick(a,np.concatenate(b));ih=np.concatenate(h)
    def exam(m,w):
        F=np.concatenate([active.fast(m,w),k.evaluate(m,ih)],1)*1.e3
        return np.stack([proximity(F,i,j) for i,j in pairs],1)
    return exam

def seamcheck(a,k):
    d,idx=cKDTree(k.p).query(a.p)
    ids=np.flatnonzero(d<1.e-6)
    hi=idx[ids]
    print('matched',len(ids),flush=True)
    # No authored morph or dual-quaternion contribution on this shared rim.
    raw=a.first[ids]
    assert not np.any(a.D[raw]) and not np.any(a.morphs('POSITION')[:,ids])
    block=type(k).__new__(type(k))
    block.p=a.p[ids]
    block.J=a.J[raw].astype(int)
    block.w=a.W[raw]
    block.w=block.w/block.w.sum(1,keepdims=True)
    def test(m,w):
        return np.max(length(block.evaluate(m)-k.evaluate(m,hi))*1.e3,axis=1)
    return test

def matrixcheck(a,old,new):
    H=a.idx['Head'];N=a.idx['Neck'];S=a.idx['Spine2']
    ids=descendants(a)
    outside=np.setdiff1d(np.arange(len(a.joints)),ids)
    assert np.array_equal(old[:,outside],new[:,outside])
    angles=backward(relative(old,H,N));corr=backward(relative(new,H,N))
    gross=backward(relative(old,H,S));final=backward(relative(new,H,S))
    pivot=length(position(new[:,H],a.jp[H])-position(old[:,H],a.jp[H]))*1.e3
    oldchild=np.linalg.inv(old[:,H,None])@old[:,ids]
    newchild=np.linalg.inv(new[:,H,None])@new[:,ids]
    children=np.max(abs(oldchild-newchild),axis=(1,2,3))
    right=length(old[:,H,:3,0]-new[:,H,:3,0])
    d=amount(old[:,N,:3,:3],old[:,H,:3,:3])
    return np.stack([angles,corr,gross,final,pivot,children,right,d],1)

def screen(a,k,r,batches,n,reg,exam,join):
    summary=[];start=last=time.monotonic()
    for j in range(0,n,192):
        rows=slice(j,j+192)
        src,w=batches(rows)
        new=apply(a,src)
        m=a.canonical(new,'Spine2')
        summary.append(np.column_stack([matrixcheck(a,src,new),join(m,w),exam(m,w)]))
        if time.monotonic()-last>28.:
            last=time.monotonic()
            print('screen',j+len(src),'of',n,'time',round(last-start,1),flush=True)
    return np.vstack(summary)

def row_stats(z):
    d=z[:,7]
    active=d>1.e-9
    return dict(poses=len(z),changed=int(active.sum()),maxDegrees=float(d.max()),
              peakRow=int(np.argmax(d)),medianWhenActive=float(np.median(d[active])) if np.any(active)else 0.,
              pitchIn=float(z[:,0].max()),pitchOut=float(z[:,1].max()),grossIn=float(z[:,2].max()),grossOut=float(z[:,3].max()),
              pivotErrorMm=float(z[:,4].max()),childrenError=float(z[:,5].max()),
              rightError=float(z[:,6].max()),seamErrorMm=float(z[:,8].max()))
def exact_test(a,k,reg,label,batches,z,raw=False):
    j=['chin','rear','joint'].index(label)
    distance=z[:,9+j]
    active=np.flatnonzero(z[:,7]>1.e-9)
    ids=np.union1d(np.flatnonzero(distance<17.5),np.argsort(distance)[:32])
    if label=='chin':
        ids=np.union1d(ids,active[np.argsort(distance[active])[:48]])
    else:ids=np.union1d(ids,active)
    if raw:ids=active
    if not len(ids):return {}
    n=len(ids);start=time.monotonic()
    if label=='joint':
        hi,hf=headpatch(a,k,high=1624.,width=68.,zmax=21.)
        s=Surface(k.p[hi],hf)
        def evaluate(m,w):
            return s.count(k.evaluate(m,hi)*1.e3)
        print(label,'head self',len(hf),'frames',n,flush=True)
    else:
        _,b,h=reg[j]
        bi,hi,A,B=make(a,k,b,h)
        block=Quick(a,bi)
        print(label,'collar',len(A.edges),len(B.edges),'frames',n,flush=True)
        def evaluate(m,w):
            F=np.concatenate([block.fast(m,w),k.evaluate(m,hi)],1)*1.e3
            return A.count(F)+B.count(F)
    numbers=[];last=start
    for k0 in range(0,n,24):
        rows=ids[k0:k0+24]
        m,w=batches(rows)
        if not raw:m=apply(a,m)
        m=a.canonical(m,'Spine2')
        numbers.extend(evaluate(m,w).tolist())
        if time.monotonic()-last>30.:
            last=time.monotonic()
            print(label,len(numbers),n,'time',round(last-start,1),'peak',max(numbers),flush=True)
    hits=np.array(numbers)
    record=dict(checked=int(n),intersecting=int(np.sum(hits>0)),peak=int(hits.max()),worst=int(ids[hits.argmax()]),
                intervals=runs(ids[hits>0]),seconds=round(time.monotonic()-start,2))
    if not raw:record.update(minSampledMm=float(distance.min()),nearest=int(distance.argmin()))
    print(label,'raw' if raw else 'limited',record,flush=True)
    return record

def run(tag='studio47',batch='trial1',cached=False,before=False):
    a,k,r=ready_ms(tag)
    regi=regions(a,k)
    labels,M,U=motions(a,['staged34'])
    assert np.array_equal(a.bind(2),apply(a,a.bind(2)))
    exam=samples(a,k,regi)
    join=seamcheck(a,k)
    out={}
    for stem in ('film','clock'):
        def batches(t):
            if stem=='film':return M[t],U[t]
            m=r.matrices(t)
            return m,complete_weights(a,m,r.coefs(t),r.spec['shapes'])
        n=len(M)if stem=='film'else len(r.store)
        file=OUT/(tag+'-nape-'+batch+'-'+stem+'.npz')
        if cached and file.exists():z=np.load(file)['summary']
        else:
            z=screen(a,k,r,batches,n,regi,exam,join)
            np.savez(file,summary=z)
        state=row_stats(z)
        out[stem]=state
        print(stem,state,flush=True)
        if stem=='film':assert not state['changed']
        for part in ('joint','rear','chin'):
            state[part]=exact_test(a,k,regi,part,batches,z)
            save_summary(tag+'-nape-'+batch,out)
        if before and state['changed']:
            for part in ('joint','rear'):
                state[part+'Before']=exact_test(a,k,regi,part,batches,z,True)
                save_summary(tag+'-nape-'+batch,out)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='studio47')
    p.add_argument('--batch',default='trial1')
    p.add_argument('--cached',action='store_true')
    p.add_argument('--before',action='store_true')
    o=p.parse_args()
    run(**vars(o))
