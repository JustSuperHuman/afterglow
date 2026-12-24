"""Examine complete lower trunk, shorts and upper thighs in named motion windows."""
from astrawaist_denseclearance import *

torch.set_num_threads(2)
set_num_threads(2)


def window(t):
    if '-' in t:
        a,b=map(int,t.split('-'))
        return np.arange(a,b+1)
    return np.asarray([int(t)])


def capture(o):
    a=ready(o.who,o.reference)
    r=Reader(a,o.timeline)
    region=((a.first>=a.offsets[1])&(a.first<a.offsets[4])&
            (a.p[:,1]>a.hy-.322)&(a.p[:,1]<a.hy+.239))
    p=measure_patch(a,SimpleNamespace(ix=np.flatnonzero(region)),0.,False)
    if o.layers:
        t=stacked(a,o.layers)
        used=p.lut[t.ix]>=0
        t.ix=t.ix[used];t.p=t.p[:,used];t.n=t.n[:,used]
    else:
        t=SimpleNamespace(ix=np.empty(0,int),cols=np.empty(0,int),
                          p=np.zeros((0,0,3),'f'),n=np.zeros((0,0,3),'f'))
    cache=target_fields(a,p,t,True)
    o.before=bool(o.layers)
    o.baseline=True
    o.batch=16
    source=np.unique(np.concatenate([window(t)for t in o.targets]))
    samples=np.unique(np.add.outer(source,np.arange(-o.extend,o.extend+1))).clip(0,r.steps[-1]-1)
    print(o.who,o.timeline,o.reference,o.layers,p.n,'vertices',len(samples),'frames',flush=True)
    sweep(a,r,p,t,cache,samples,'library',o)
    result=dict(who=o.who,timeline=o.timeline,base=o.reference,layers=o.layers,target=source.tolist())
    if o.layers and o.anchors:
        result['anchors']=anchor_report(a,p,cache,r,o.anchors)
        print('anchors',result['anchors'],flush=True)
    for tag in (['old','new'] if o.before else ['new']):
        d=archive(path(a.who,o.tag,'library-'+tag+'.npz'))
        items=[]
        for i,k in enumerate(samples):
            strain=np.rint(d['stats'][i,:5]).astype(int).tolist()
            item=dict(row=int(k),motion=r.name(k),strain=strain,hits=0,components=[])
            if 'rows' in d:
                mask=d['rows']==k
                item['hits']=int(mask.sum())
                for group in np.unique(d['cc'][mask]):
                    use=d['cc']==group
                    m=np.flatnonzero(use)[0]
                    cap=float(d['bound'][m])
                    xyz=np.round(d['xyz'][m],2)
                    loc=a.p[d['iv'][use]]*1000.
                    low=np.round(loc.min((0,1)),1)
                    high=np.round(loc.max((0,1)),1)
                    item['components'].append(dict(count=int(use.sum()),center=xyz.tolist(),low=low.tolist(),
                              high=high.tolist(),zone=str(d['zone'][m]),span=round(cap,3) if np.isfinite(cap) else None,
                              cross=round(float(d['spread'][m]),3),clipped=bool(d['clipped'][m])))
            if k in source:
                print(tag,k,item['motion'],'strain',strain,'contacts',
                      [(u['count'],u['center'],u['span'],u['cross']) for u in item['components']],flush=True)
            items.append(item)
        result[tag]=items
    path(a.who,o.tag,'windows.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--who',choices=PAIR,default='ms-color')
    ap.add_argument('--reference',required=True)
    ap.add_argument('--timeline',default='set163')
    ap.add_argument('--targets',nargs='+',required=True)
    ap.add_argument('--anchors',nargs='+',type=int)
    ap.add_argument('--extend',type=int,default=4)
    ap.add_argument('--layers',nargs='+')
    capture(ap.parse_args())
