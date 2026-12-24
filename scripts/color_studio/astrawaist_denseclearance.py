"""Read-only paired audit of the remaining individual seam contacts.

A signed SAT gap measures separation of one edge from one triangle, in mm.
It is deliberately not reported as the depth of one body part in another.
"""
from astrawaist_denseclock import *
from astrawaist_densecauses import names as clip_names

torch.set_num_threads(2)
set_num_threads(2)


def quantiles(x,scale=1.):
    return np.round(np.percentile(np.asarray(x)*scale,[0,50,90,99,100]),5).tolist() if len(x) else []


def changes(rows,old,new):
    removed=rows[old&~new];added=rows[new&~old]
    return dict(old=int(old.sum()),new=int(new.sum()),resolved=int(len(removed)),
                created=int(len(added)),createdSample=added[:22].tolist())


def contacts(d):
    if 'rows' not in d:return np.empty(0,bool)
    return (d['bound']<=75.)&(d['spread']<10.)


def details(a,p,cache,r,phase,d0,d):
    summary0={}
    sel=contacts(d)
    prior=contacts(d0)
    oldrows=d0['rows'][prior] if len(prior) else np.empty(0,int)
    rows=d['rows'][sel] if len(sel) else np.empty(0,int)
    stats=d['stats']
    priorstats=d0['stats']
    source=d['which']
    assert np.array_equal(source,d0['which'])
    hit0=np.isin(source,oldrows)
    hit=np.isin(source,rows)
    summary0['localRows']=changes(source,hit0,hit)
    summary0['hardRows']=changes(source,priorstats[:,:5].sum(1)>0.,stats[:,:5].sum(1)>0.)
    summary0['reversedRows']=changes(source,priorstats[:,2]>0.,stats[:,2]>0.)
    summary0['lowAreaRows']=changes(source,priorstats[:,4]>0.,stats[:,4]>0.)
    summary0['displacementMM']=quantiles(d['motion'][:,0])
    angle=np.rad2deg(np.arccos(np.clip(d['motion'][:,1],-1.,1.)))
    summary0['normalDegrees']=quantiles(angle)
    summary0['peakDisplacementRow']=int(source[d['motion'][:,0].argmax()])
    summary0['peakDirectionRow']=int(source[angle.argmax()])
    summary0['reversedDetails']=[dict(row=int(i),count=int(v)) for i,v in
               zip(source[stats[:,2]>0.][:48],stats[stats[:,2]>0.,2][:48])]
    if 'rows' not in d or not len(rows):return summary0
    tag=clip_names(a.who)
    if phase=='bank':M,C,L=battery(a)
    cohort=np.unique(rows)
    gap=np.zeros(len(rows))
    qid=p.lut[d['iv'][sel]]
    assert np.all(qid>=0)
    device,original,fresh=cache
    for j in range(0,len(cohort),32):
        include=cohort[j:j+32]
        mask=np.isin(rows,include)
        if phase=='bank':m,c=M[include],C[include]
        else:m,c=read(a,r,include)
        mats=dual_skin(tensor(m[:,:,:3,:]),tensor(quat(m[:,:,:3,:3])),device.j,device.w,device.d)
        q,n=pose(device,fresh,tensor(c),mats)
        _,gap[mask]=separating(to_np(q),qid[mask],np.searchsorted(include,rows[mask]))
    summary0['edgeTriangleOverlapMM']=quantiles(np.maximum(-gap,0.))
    summary0['events']=[]
    for k in cohort:
        ids=np.flatnonzero(rows==k)
        peak=ids[np.argmin(gap[ids])]
        name,local=tag(k) if phase=='library' else (str(L[k]),int(k))
        summary0['events'].append(dict(clip=name,frame=local,row=int(k),cuts=int(len(ids)),
                        overlapMM=round(float(max(0.,-gap[peak])),5),materialPathMM=round(float(d['bound'][sel][peak]),3),
                        side=str(d['zone'][sel][peak]),restMM=d['xyz'][sel][peak].round(2).tolist(),
                        clipped=bool(d['clipped'][sel][peak]),edited=bool(d['edited'][sel][peak]),
                        clearBefore=bool(k not in oldrows)))
    summary0['events'].sort(key=lambda x:-x['overlapMM'])
    return summary0


def anchor_report(a,p,cache,r,which):
    table={}
    device,original,fresh=cache
    for key in which:
        seq=np.arange(key-15,key+16)
        m,c=read(a,r,seq)
        mats=dual_skin(tensor(m[:,:,:3,:]),tensor(quat(m[:,:,:3,:3])),device.j,device.w,device.d)
        old,n0=pose(device,original,tensor(c),mats);new,n1=pose(device,fresh,tensor(c),mats)
        distance=to_np((old-new).norm(dim=2))
        delta=to_np(new-old)
        item=dict(clip=r.name(key),exactMaxMM=round(float(distance[15].max()),6),
                  neighborhoodMaxMM=round(float(distance.max()),6),
                  stepMM=round(float(np.linalg.norm(np.diff(delta,axis=0),axis=2).max()),6))
        for slot,q in [('old',old),('new',new)]:
            frame,iv=collect(to_np(q),p.surface,seq)
            if not len(iv):
                item[slot]=dict(hits=0)
                continue
            at=np.searchsorted(seq,frame)
            _,clear=separating(to_np(q),iv,at)
            detail=classify(a,frame,p.ix[iv])
            _,spread=zones(a,detail['iv'],detail)
            use=(spread<10.)&(detail['bound']<=75.)
            item[slot]=dict(hits=len(iv),exactHits=int((frame==key).sum()),
                            rows=int(len(np.unique(frame))),local=int(use.sum()),
                            exactLocal=int((use&(frame==key)).sum()),
                            overlapMM=round(float(max(0.,-clear.min())),5))
        table[int(key)]=item
    return table


def audit(o):
    base=o.reference or BASE[o.who]
    a=ready(o.who,base);r=Reader(a,o.timeline)
    t=stacked(a,[o.layer])
    if o.expand:
        assert o.reference
        src=archive(W/'work'/base/a.who/(base+'-Crease.npz'))
        live=np.union1d(src['ix'],t.ix)
        loc=np.searchsorted(live,t.ix)
        pos=np.zeros((len(t.p),len(live),3),'f')
        normal=np.zeros_like(pos)
        pos[:,loc]=t.p;normal[:,loc]=t.n
        t.ix=live;t.p=pos;t.n=normal
    p=measure_patch(a,t,0.,False)
    cache=target_fields(a,p,t,True)
    result=dict(test='paired crease audit',base=base,trial=o.layer,timeline=o.timeline,
                percentiles=[0,50,90,99,100])
    if o.anchors:
        result['anchors']=anchor_report(a,p,cache,r,o.anchors)
        print(result['anchors'],flush=True)
    for phase,which in [('library',o.audit),('bank',o.bank)]:
        if not which:continue
        d0=archive(path(a.who,which,phase+'-old.npz'))
        d=archive(path(a.who,which,phase+'-new.npz'))
        out=details(a,p,cache,r,phase,d0,d)
        result[phase]=out
        print(a.who,phase,{k:v for k,v in out.items() if k not in ('reversedDetails','events')},flush=True)
        print(out.get('events',[])[:3],flush=True)
    path(a.who,o.audit,'clearance.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('audit')
    ap.add_argument('layer')
    ap.add_argument('--who',choices=PAIR,default='ms-color')
    ap.add_argument('--bank')
    ap.add_argument('--reference')
    ap.add_argument('--timeline',default='set100')
    ap.add_argument('--expand',action='store_true')
    ap.add_argument('--anchors',nargs='+',type=int)
    audit(ap.parse_args())
