"""Probe selected pose fans and control fields on the actual unbaked integration source."""
from astrawaist_denseproof import *

torch.set_num_threads(2)
set_num_threads(2)


def ordered_files(who,tag):
    assert tag.startswith(PREFIX)
    return sorted((W/'work'/tag/who).glob('*'+tag+'*.npz'))


def capture(a,tag):
    files=ordered_files(a.who,tag)
    loc=np.unique(np.concatenate([archive(f)['ix'] for f in files]))
    use=np.zeros(len(a.p),bool);use[loc]=True
    for _ in range(2):use[a.edges[use[a.edges].any(1)]]=True
    ids=np.flatnonzero(use)
    skin=Skin(a,ids)
    marks=digest([a.first,a.P[a.first[ids]],a.N[a.first[ids]],a.J[a.first[ids]],a.W[a.first[ids]],a.D[a.first[ids]]])
    names=sorted(a.names)
    m={kind:{name:a.morphs(kind)[a.names.index(name),ids].copy() for name in names
             if np.any(a.morphs(kind)[a.names.index(name),ids])}
             for kind in ('POSITION','NORMAL')}
    return dict(sites=len(ids),static=marks,fields=m)


def check(o):
    results=dict(actor=o.who,reference=o.reference,trial=o.layer,target=o.target)
    prior=ready(o.who,o.reference)
    source=capture(prior,o.layer)
    del prior
    gc.collect()
    a=ready(o.who,o.target)
    src=W/'work'/o.target/o.who
    required=[]
    for item in o.required:
        for f in ordered_files(a.who,item):
            already=(src/f.name).is_file()
            if already:assert (src/f.name).read_bytes()==f.read_bytes()
            else:apply_patch(a,f)
            required.append(dict(file=f.name,alreadyPresent=already))
    results['required']=required
    state0=capture(a,o.layer)
    assert source['sites']==state0['sites']
    arc={};peak={}
    for kind,lookup in source['fields'].items():
        compare=state0['fields'][kind]
        diffs={name:float(np.max(np.abs(lookup.get(name,0.)-compare.get(name,0.))))
                for name in sorted(set(lookup)|set(compare))}
        arc[kind]=[k for k,v in diffs.items() if v]
        peak[kind]=max(diffs.values(),default=0.)
    results['sites']=source['sites']
    results['staticEqual']=source['static']==state0['static']
    results['differingFields']=arc
    results['maxComponentDifference']=peak
    channels=controls(a)[0]
    fixed=[name for name in a.names if name not in channels]
    before=state(a,fixed)
    for f in ordered_files(a.who,o.layer):apply_patch(a,f)
    assert before==state(a,fixed)
    results['preservedControls']=len(fixed)
    results['finalCount']=len(a.names)
    results['unbakedTag']=a.tag
    results['rawMap']=digest([a.first])
    print(results,flush=True)
    path(a.who,o.stamp,'unbaked.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stamp')
    ap.add_argument('who')
    ap.add_argument('reference')
    ap.add_argument('layer')
    ap.add_argument('required',nargs='+')
    ap.add_argument('--target',default='high152')
    check(ap.parse_args())
