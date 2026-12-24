"""Check in-between changes to upper-arm fold positions, normals and texture scale."""
from astraskin_raised_audit import *

def skin(a,tag):
    allids=[];layers=[]
    for side in ['Left','Right']:
        with np.load(W/'work'/('high'+tag)/a.who/('high'+tag+'-'+side+'Raised.npz'))as npz:d=dict(npz)
        ids=a.welded[d['rawIndex']]
        assert np.array_equal(a.first[ids],d['rawIndex'])
        allids.extend(ids.tolist())
        layers.append((ids,[a.names.index(str(x))for x in d['names']],d))
    used=np.zeros(len(a.p),bool);used[allids]=True
    F=a.f[used[a.f].any(1)]
    ids=np.unique(F)
    lut=np.full(len(a.p),-1);lut[ids]=np.arange(len(ids))
    f=lut[F]
    b=a.p[ids]*1.e3
    area=metric(b[f],b[f])[2]
    f=f[area>.10]
    return SimpleNamespace(b=b,f=f,layers=[(lut[i],u,d)for i,u,d in layers],block=Live(a,ids,normals=True))
def changes(block,R,w,layers,q,n):
    dp=np.zeros_like(q);dn=np.zeros_like(n)
    for ix,c,d in layers:
        u=(w[:,c]@d['p'].reshape(len(c),-1)).reshape(len(q),-1,3)*1.e3
        v=(w[:,c]@d['n'].reshape(len(c),-1)).reshape(len(q),-1,3)
        dp[:,ix]=np.einsum('bijl,bil->bij',R[:,ix],u)
        dn[:,ix]=v
    old=norm(np.einsum('bijk,bik->bij',R,n-dn))
    now=norm(np.einsum('bijk,bik->bij',R,n))
    return dp,now,old
def run(a,tag):
    rig=skin(a,tag)
    block=rig.block
    report={}
    for move in ['press','arnold','curl']:
        with np.load(W/'perform'/'fashion148'/a.who/(move+'.npz'))as clip:
            m=a.canonical(clip['mat'].astype(float),'Spine2')
            w=clip['w']
        samples=[]
        for i in range(0,len(w),17):
            X=w[i:i+17]
            q,R=block.pose(m[i:i+17],X,maps=True)
            q*=1.e3
            n=block.normal.numpy()+(X[:,block.active]@block.fields[1].numpy()).reshape(q.shape)
            dp,now,old=changes(block,R,X,rig.layers,q,n)
            samples.append((q,dp,now,old))
        q,dp,now,old=[np.concatenate(x)for x in zip(*samples)]
        p=q-dp
        offset=size(dp)
        d=size(np.diff(dp,axis=0)).max(1)
        n=angle(now[1:],now[:-1])
        n0=angle(old[1:],old[:-1])
        peaks=np.percentile(n,99,axis=1);base=np.percentile(n0,99,axis=1)
        maximum=angle(now,old)
        high=[]
        if move!='curl':
            for x,X in zip(q,p):
                ratio=metric(X[rig.f],x[rig.f])[0]
                high.append(np.percentile(ratio,99))
        result=dict(frames=len(w),moved=int(np.sum(offset.max(1)>.0001)),peakMm=float(offset.max()),
                    stepMm=float(d.max()),stepFrame=int(d.argmax()+1),
                    normChange=float(maximum.max()),maxNormalP99=float(peaks.max()),oldNormalP99=float(base.max()),
                    worstNormalFrame=int(peaks.argmax()+1),addedNormalP99=float(np.max(peaks-base)),
                    maxStretchP99=float(max(high,default=1.)),stretchFrame=int(np.argmax(high)) if high else 0)
        report[move]=result
        print(a.who,move,result,flush=True)
    folder=W/('skinAstraRaised'+tag)
    (folder/(a.who+'-motion.json')).write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    u=argparse.ArgumentParser()
    u.add_argument('tag',nargs='?',default='152')
    o=u.parse_args()
    for who in PAIR:
        run(Model(who,'raised'+o.tag),o.tag)
        gc.collect()
