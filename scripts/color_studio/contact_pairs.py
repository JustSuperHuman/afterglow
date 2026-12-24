"""Compare new and old arm contacts, including forearms, hands, legs and head.
Count one edge direction for screening, with the same edges in both poses.
"""
from body_check import *
from pose_bank import bank

def inventory(a,tag,cap,original,stride):
    mask=a.first<a.offsets[4]
    x,y,z=a.p.T
    source,_,labels=bank(a,original)
    m,w,l=bank(a,cap)
    assert list(labels)==list(l)
    rows=np.array([s.startswith(('secondary/capture/','test/holdout/','secondary/reaches/'))for s in l])
    diff=np.full(len(m),0.)
    for side in SIDES:
        i=a.idx[side+'ForeArm']
        diff=np.maximum(diff,np.linalg.norm(position(m[:,i],a.jp[i])-position(source[:,i],a.jp[i]),axis=-1))
    rows=np.flatnonzero(rows&(diff>.00010))[::stride]
    edges=a.edges[(mask&(abs(x)>.213))[a.edges].all(1)]
    f=a.f[mask[a.f].all(1)]
    ids=np.flatnonzero(mask)
    lut=np.full(len(x),-1)
    lut[ids]=np.arange(len(ids))
    f=lut[f];edges=lut[edges]
    section,indices=classify(a,ids)
    taglist=section[indices]
    taglist[a.first[ids]<a.offsets[1]]='face'
    names,group=np.unique(taglist,return_inverse=True)
    model=Skin(a,ids,normals=False)
    surf=Surface(a.p[ids],f,edges)
    t=time.monotonic()
    results={}
    def entries(v,hits,rec):
        if not hits:return {}
        if hits>len(rec):l,r=surf.pairs(v)
        else:
            ei,ti=rec[:hits].T
            l,r=surf.edges[ei],surf.f[ti]
        gap=np.linalg.norm(a.p[ids[l]].mean(1)-a.p[ids[r]].mean(1),axis=-1)
        sel=gap>.093
        where,count=np.unique(np.c_[group[l[sel,0]],group[r[sel,0]]],axis=0,return_counts=True)
        return {names[a]+'-'+names[b]:int(n) for (a,b),n in zip(where,count)}
    print(a.who,len(rows),'poses',len(ids),'vertices',len(edges),'arm edges',flush=True)
    for key in (original,cap):
        mm,ww,l=bank(a,key)
        total=Counter();counts=Counter()
        table={}
        for k in range(0,len(rows),12):
            ix=rows[k:k+12]
            v=1000.*to_np(model.evaluate(mm[ix],ww[ix],False)[0])
            hits,rec=record(v,surf.edges,surf.f,surf.nodes,8100)
            for j,n in enumerate(hits):
                group_hits=entries(v[j],n,rec[j])
                if group_hits:table[int(ix[j])]=group_hits
                total.update(group_hits);counts.update(group_hits.keys())
            if k and k%144==0:print(key,k,'rows',len(table),'seconds',round(time.monotonic()-t),flush=True)
        print(a.who,key,len(table),'rows','total',sum(total.values()),'peak',total.most_common(10),flush=True)
        results[key]=dict(counts=dict(counts),sum=dict(total),contacts=table)
        path=W/'metrics'/f'{a.who}-{tag}-{cap}-contact-pairs-{stride}.json'
        path.write_text(json.dumps(results))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('cap')
    p.add_argument('--source',default='palm2')
    p.add_argument('--stride',type=int,default=1)
    p.add_argument('--who',nargs='+',default=PAIR)
    opt=p.parse_args()
    torch.set_num_threads(4);set_num_threads(6)
    for who in opt.who:
        a=ready(who,opt.tag)
        inventory(a,opt.tag,opt.cap,opt.source,opt.stride)
        del a
