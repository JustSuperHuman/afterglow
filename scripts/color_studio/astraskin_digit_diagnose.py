"""Intrinsic contact groups and triangle health on the hand, independent of framing."""
from astraskin_digit_bank import *
from scipy.sparse.csgraph import connected_components

def edges(f):
    return np.unique(np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0)
def clusters(p,rings=2):
    hop=neighbors(p.n,p.f,p.focus,rings)
    small=(hop<=rings)
    edge=edges(p.f[small[p.f].all(1)])
    more=np.vstack([p.iv[:,[0,k]]for k in (1,2,3,4)])
    i,j=np.vstack([edge,more]).T
    C=sparse.coo_matrix((np.ones(len(i)),(i,j)),shape=(p.n,p.n))
    _,g=connected_components(C,directed=False)
    active=np.unique(g[p.focus])
    return [np.flatnonzero(g[p.iv[:,0]]==k)for k in active]
def face_data(q,n,f,b):
    a,u,v=f.T
    normed=norm(n[:,a]+n[:,u]+n[:,v])
    tri=np.cross(q[:,u]-q[:,a],q[:,v]-q[:,a])
    raw=np.cross(b[u]-b[a],b[v]-b[a])
    rest=length(raw)
    val=dot(normed,tri)
    magnitude=length(tri)
    return val/np.maximum(rest,1.e-9),val/np.maximum(magnitude,1.e-9),magnitude/np.maximum(rest,1.e-9),rest
def trial(p):
    name='tend154'if p.actor==PAIR[0] else'tend153'
    source=W/'work'/name/p.actor/f'{name}-{p.side}Digits.npz'
    return patch(p,source)
def patch(p,source):
    with np.load(source)as d:
        assert np.array_equal(d['names'],p.names)
        lut=np.full(p.raw.max()+1,-1)
        lut[p.raw]=np.arange(p.n)
        ix=lut[d['rawIndex']]
        assert ix.min()>=0 and np.array_equal(p.ids[ix],d['ix'])
        return SimpleNamespace(ids=ix.astype(int),d=d['p'].astype(float)*1000.,dn=d['n'].astype(float),source=source)
def subset(p,focus,rings=4):
    h=neighbors(p.n,p.f,focus,rings+1)
    ids=np.flatnonzero(h<=rings+1)
    index=np.full(p.n,-1,np.int32)
    index[ids]=np.arange(len(ids))
    b=p.b[ids]
    f=localgraph(ids,p.n,p.f)
    e=edges(f)
    return SimpleNamespace(ids=ids,f=f,b=b,h=h[ids],edges=e,index=index,hot=index[focus],
                           blk=Poses(p,ids),surf=Surface(b,f),rings=rings)
def posed(p,s,rows):
    q,n,R=s.blk.transform(rows)
    s.q=q;s.n=n;s.R=R
    s.rows=rows;s.X=p.F[rows]
    return s
def stats(s,q):
    val,dot0,magnitude,area=face_data(q,s.n,s.f,s.b)
    a,b=s.edges.T
    e=length(q[:,a]-q[:,b])/np.maximum(1.e-8,length(s.b[a]-s.b[b]))
    cnt=s.surf.count(q)
    return dict(hits=int(cnt.sum()),struck=int((cnt>0).sum()),minA=float(area.min()),minP=float(val.min()),
                inv=int((val<0).sum()),negFaces=int((val.min(0)<0).sum()),thin=int((magnitude<.08).sum()),
                tiny=int(np.sum((val<0)&(area<.056))),dot=float(dot0.min()),
                edgeMax=float(e.max()),edgeMin=float(e.min()))
def local_offsets(p,s,fix):
    ix=s.index[fix.ids]
    Z=ix>=0
    scale=np.zeros((len(p.names),len(s.b),3))
    scale[:,ix[Z]]=fix.d[:,Z]
    return scale
def apply(s,d):
    return s.q+np.einsum('fvij,fvj->fvi',s.R,(s.X@d.reshape(len(d),-1)).reshape(s.q.shape))
def diagnose(p):
    variants=trial(p)
    summary={}
    for j,hits in enumerate(clusters(p)):
        focus=np.unique(p.iv[hits]);rows=np.unique(p.rows[hits])
        s=posed(p,subset(p,focus),rows)
        before=stats(s,s.q)
        delta=local_offsets(p,s,variants)
        after=stats(s,apply(s,delta))
        center=np.round(p.b[focus].mean(0),2)
        keys,cts=np.unique(p.joint_names[p.j[focus,0]],return_counts=True)
        joint=keys[cts.argmax()].replace(p.side+'Hand','')or'Palm'
        incidence=np.bincount(p.rows[hits])
        density=incidence.argmax()
        spans=np.percentile(p.span[hits],[0,50,100]).round(3)
        summary[j]=dict(name=joint,hot=len(focus),patch=len(s.b),rows=len(rows),center=center,peakRow=density,span=spans,
                        peakLabel=str(p.bankLabels[density]),before=before,trial=after)
        print(p.name,j,joint,'V',len(focus),len(s.b),'P',len(rows),density,'span',spans,'area',round(before['minA'],4),
              'hits',before['hits'],after['hits'],'proj',round(before['minP'],2),round(after['minP'],2),
              'flips',before['inv'],after['inv'],'thin',before['thin'],after['thin'],'edge',round(before['edgeMax'],2),round(after['edgeMax'],2),flush=True)
    report(p.name+'-clusters',summary)
if __name__=='__main__':
    opt=select_arguments().parse_args()
    for who in opt.who:
        for side in opt.sides:diagnose(read(who,side))
