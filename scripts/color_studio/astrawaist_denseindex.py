"""Check unbaked and baked vertex indexing separately, with no file transfer."""
from astrawaist_denseproof import *

torch.set_num_threads(2)
set_num_threads(2)


def check(who,reference,stamp,layers):
    paths=[]
    for tag in layers:
        assert tag.startswith(PREFIX)
        paths.extend(sorted((W/'work'/tag/who).glob('*'+tag+'*.npz')))
    report=dict(who=who,source=reference,checks={})
    original=None
    for target in [reference,'high152','raised152']:
        a=ready(who,target)
        result=dict(mesh=a.tag,vertices=len(a.first),map=digest([a.first]),patches=[])
        if original is not None:
            result['identicalToSource']=bool(np.array_equal(original,a.first))
        else:original=a.first.copy()
        for file in paths:
            info=archive(file)
            if not len(info['ix']):continue
            ix=info['ix'];raw=info['rawIndex']
            valid=(ix<len(a.first))&(raw<len(a.welded))
            count=int((a.first[ix[valid]]==raw[valid]).sum())
            result['patches'].append(dict(file=file.name,size=len(ix),matched=count,
                  rawToWeldedMatched=int((a.welded[raw[valid]]==ix[valid]).sum()),
                  sameNamedLayer=(W/'work'/target/who/file.name).is_file()))
            print(who,target,a.tag,file.name,count,'of',len(raw),flush=True)
            if target!='raised152':assert count==len(ix)
        report['checks'][target]=result
        del a
        gc.collect()
    path(who,stamp,'indices.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stamp')
    ap.add_argument('who')
    ap.add_argument('reference')
    ap.add_argument('layers',nargs='+')
    o=ap.parse_args()
    check(o.who,o.reference,o.stamp,o.layers)
