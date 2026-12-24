"""Transfer a completed paired audit across a source-clock retarget.

Every changed skin matrix and every changed coefficient with a nonzero
effect in this same local patch is re-evaluated. Reused samples require
bit-identical normalized skinning inputs on that patch.
"""
from astrawaist_denseclearance import *
from astrawaist_densemanifest import summary as summarize_audit

torch.set_num_threads(2)
set_num_threads(2)


def changed_rows(a,first,second,cache):
    assert np.array_equal(first.steps,second.steps)
    s,base,fresh=cache
    joints=np.unique(s.j.numpy())
    cols=np.unique(np.concatenate([k.numpy() for group in (base,fresh) for k,_ in group]))
    changed=np.zeros(first.steps[-1],bool)
    for start in range(0,len(changed),560):
        sl=slice(start,min(len(changed),start+560))
        m,c=read(a,first,sl)
        v,u=read(a,second,sl)
        matrices=(m[:,joints].view('u4')!=v[:,joints].view('u4')).any((1,2,3))
        shapes=(c[:,cols].view('u4')!=u[:,cols].view('u4')).any(1)
        changed[sl]=matrices|shapes
    return np.flatnonzero(changed)


def combine(prior,new):
    keys=('which','stats','top_edge','top_tri','motion')
    out={k:v.copy() for k,v in prior.items() if k in keys}
    if new is None:return prior
    rows=new['which']
    assert np.array_equal(prior['which'][rows],rows)
    for k in keys[1:]:out[k][rows]=new[k]
    kept=[]
    if 'rows' in prior:kept.append((prior,~np.isin(prior['rows'],rows)))
    if 'rows' in new:kept.append((new,np.ones(len(new['rows']),bool)))
    if kept:
        values={k:[] for k in kept[0][0] if k not in keys}
        offset=0
        for data,mask in kept:
            for k in values:
                v=data[k][mask]
                if k=='cc':
                    v=v+offset
                    offset=int(v.max(initial=-1))+1
                values[k].append(v)
        order=np.argsort(np.concatenate(values['rows']),kind='stable')
        for k,v in values.items():out[k]=np.concatenate(v)[order]
        if len(order):out['cc']=np.unique(out['cc'],return_inverse=True)[1]
    return out


def follow(o):
    a=ready(o.who,o.reference)
    t=stacked(a,[o.layer])
    if o.expand:
        prior=archive(W/'work'/o.reference/a.who/(o.reference+'-Crease.npz'))
        ids=np.union1d(prior['ix'],t.ix)
        loc=np.searchsorted(ids,t.ix)
        for k in ('p','n'):
            f=np.zeros((len(t.cols),len(ids),3),'f')
            f[:,loc]=getattr(t,k)
            setattr(t,k,f)
        t.ix=ids
    p=measure_patch(a,t,0.,False)
    cache=target_fields(a,p,t,True)
    first=Reader(a,o.old)
    second=Reader(a,o.timeline)
    rows=changed_rows(a,first,second,cache)
    print('source',o.old,'to',o.timeline,'rows changed',len(rows),'of',int(first.steps[-1]),flush=True)
    source=archive(path(a.who,o.audit,'library-new.npz'))
    assert np.array_equal(source['which'],np.arange(first.steps[-1]))
    payload=dict(base=o.reference,trial=o.layer,sourceAudit=o.audit,source=o.old,
                 target=o.timeline,changed=len(rows),rows=int(first.steps[-1]))
    if len(rows)>o.limit:
        print('restricting to changed risk sample',flush=True)
        guards=archive(path(a.who,o.sample,'library-new.npz'))['which']
        risk=np.union1d(source['rows'],source['which'][source['stats'][:,:5].sum(1)>0])
        rows=np.union1d(risk,guards)
        extras=np.add.outer(o.anchors,np.arange(-15,16)).clip(0,first.steps[-1]-1)
        rows=np.union1d(rows,extras)
        payload['restricted']=len(rows)
    o.before=True;o.baseline=True;o.batch=48
    if len(rows):sweep(a,second,p,t,cache,rows,'changed',o)
    d={}
    for key in ('old','new'):
        prior=archive(path(a.who,o.audit,'library-'+key+'.npz'))
        new=archive(path(a.who,o.tag,'changed-'+key+'.npz')) if len(rows) else None
        final=new if 'restricted' in payload else combine(prior,new)
        d[key]=final
        vals=summarize_audit(final)
        payload[key]=vals
        print(key,vals['frames'],'local',vals.get('completeLocal'),vals['strain'][:5],flush=True)
        np.savez_compressed(path(a.who,o.tag,'library-'+key+'.npz'),**final)
    payload['anchors']=anchor_report(a,p,cache,second,o.anchors)
    print(payload['anchors'],flush=True)
    payload['details']=details(a,p,cache,second,'library',d['old'],d['new'])
    path(a.who,o.tag,'paired.json').write_text(json.dumps(payload,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--who',choices=PAIR,default='ms-color')
    ap.add_argument('--old',default='set145')
    ap.add_argument('--timeline',required=True)
    ap.add_argument('--audit',default='Full28')
    ap.add_argument('--sample',default='Focus28')
    ap.add_argument('--reference',default='waistAstraDenseLine18')
    ap.add_argument('--layer',default='waistAstraDenseFold28')
    ap.add_argument('--expand',action='store_true')
    ap.add_argument('--limit',type=int,default=6400)
    ap.add_argument('--anchors',nargs='+',type=int,default=[5496,30881,30917])
    follow(ap.parse_args())
