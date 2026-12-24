"""Publish verified localized ankle and toe deltas on a new transfer stack.

Every inherited test has a record of the actual run. Copy a report forward
only if all of its input vertices are disjoint from this revision, and the
pre-existing corrective layers match by content.
"""
import argparse
import gc
import json
import shutil
import numpy as np
import torch
from astraleg_bundle import BASE,PAIR,SIDES,SOURCES,W,file_sha,inherited_files,region,start


def finish(who,src,update,dest):
    stack=W/'work'/src/who
    prev=BASE/src
    extra=BASE/update/who
    out=BASE/dest
    out.mkdir(exist_ok=True,parents=True)
    checks={}
    for side in SIDES:
        foot=prev/f'{who}-pathTrialJ-{side}Foot.json'
        count=json.loads(foot.read_text())['intersections']
        file=extra/f'legAstra-{side}.npz'
        assert file.is_file()==(count!=0),(file,count)
        checks[side]=dict(oldIntersections=count)
    a,folder=start(who,SOURCES[who],dest)
    assert inherited_files(stack)==inherited_files(folder)
    metrics=json.loads((prev/(who+'-sculpt.json')).read_text())
    changed=[]
    for side in SIDES:
        fname=f'legAstra-{side}.npz'
        old=stack/fname
        new=extra/fname if (extra/fname).is_file() else old
        with np.load(old)as before,np.load(new)as after:
            assert set(before.files)==set(after.files)
            assert all(np.array_equal(before[k],after[k])for k in before.files if k not in ('p','n'))
            assert np.array_equal(a.first[after['ix']],after['rawIndex'])
            assert all(np.isfinite(after[k]).all()for k in ('p','n'))
            diff=(before['p']!=after['p'])|(before['n']!=after['n'])
            changed_ids=after['ix'][diff.any((0,2))]
            fields=after['names'][diff.any((1,2))].tolist()
            if len(changed_ids):
                assert a.p[changed_ids,1].min()>.0054 and a.p[changed_ids,1].max()<.166
                assert all(k.startswith(('Response'+side+'Ankle','Response'+side+'Toes')) for k in fields)
                checks[side]['fit']=json.loads((extra/f'legAstraClear-{side}.json').read_text())
            changed.extend(changed_ids.tolist())
            metrics[side]['maxDriver']=float(np.linalg.norm(after['p'],axis=-1).max()*1000.)
            checks[side].update(changedControls=fields,changedVertices=len(changed_ids),
                                sourceHash=file_sha(old),finalHash=file_sha(new))
        shutil.copyfile(new,folder/fname)
        assert file_sha(folder/fname)==checks[side]['finalHash']
    for side,sign in zip(SIDES,(1,-1)):
        for take,part in [('sweep38','Knee'),('pathTrialJ','Foot'),('pathTrialJ','Shaft')]:
            name=f'{who}-{take}-{side}{part}.json'
            proof=prev/name
            if not proof.exists():continue
            if part=='Shaft':
                pts=a._original[a.first]
                mask=(pts[:,0]*sign>.001)&(pts[:,1]>.11)&(pts[:,1]<a.knee-.092)
                ids=np.flatnonzero(mask&(a.first>=a.offsets[1])&(a.first<a.offsets[4]))
            else:ids,_=region(a,part,sign)
            overlap=np.intersect1d(ids,changed)
            assert not len(overlap)or part!='Knee'
            if len(overlap):continue
            d=json.loads(proof.read_text())
            assert d['vertices']==len(ids)and d['intersections']==0
            d['testedTag']=d.get('testedTag',src)
            d['proof']=dict(parent=src,sha256=file_sha(proof),regionUnchanged=True,
                changedVerticesInRegion=0,previous=d.get('proof'),
                explanation='Identical regional input. Changes to ankle and toe controls are disjoint from this mask.')
            (out/name).write_text(json.dumps(d,indent=2))
    (out/(who+'-clearance.json')).write_text(json.dumps(checks,indent=2))
    (out/(who+'-sculpt.json')).write_text(json.dumps(metrics,indent=2))
    print(who,'revised below 166 mm',len(changed),'vertices',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('update')
    p.add_argument('dest')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--threads',type=int,default=3,choices=[1,2,3])
    opt=p.parse_args()
    torch.set_num_threads(opt.threads)
    assert all(t.isalnum() and t.startswith('legAstra')for t in (opt.src,opt.update,opt.dest))
    for who in ([opt.who] if opt.who else PAIR):
        finish(who,opt.src,opt.update,opt.dest)
        gc.collect()
