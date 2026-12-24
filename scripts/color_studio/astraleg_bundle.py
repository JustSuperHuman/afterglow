"""Bundle the optional toe-only refinement and prove identity of the knee tests."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import gc
import numpy as np
from astraleg_views import BASE,PAIR,SIDES,SOURCES,W
from surface_test import region
from touch_up import start


def file_sha(file):
    return sha256(file.read_bytes()).hexdigest()


def inherited_files(folder):
    paths=[*folder.glob('*.npz'),folder/'base.txt']
    return {p.name:file_sha(p)for p in paths if not p.name.startswith('legAstra-')}


def package(who,src,pressure,dest):
    a,out=start(who,SOURCES[who],dest)
    original=W/'work'/src/who
    assert inherited_files(original)==inherited_files(out)
    before=BASE/src
    updates=BASE/pressure/who
    summary=BASE/dest
    summary.mkdir(parents=True,exist_ok=True)
    info=json.loads((updates/'legAstraPressure.json').read_text())
    assert info['source']==src and info['clipShift']<=.001
    assert info['after']['collapsed']==0 and info['after']['above90deg']==0
    metrics=json.loads((before/(who+'-sculpt.json')).read_text())
    masks={side:region(a,'Knee',1 if side=='Left'else -1)for side in SIDES}
    union=np.unique(np.r_[tuple(v[0]for v in masks.values())])
    records={}
    for side in SIDES:
        name=f'legAstra-{side}.npz'
        old=original/name
        patch=updates/name if side=='Left' else old
        with np.load(old) as base,np.load(patch) as new:
            assert set(base.files)==set(new.files)
            assert all(np.array_equal(base[k],new[k])for k in base.files if k!='p')
            assert np.array_equal(new['rawIndex'],a.first[new['ix']])
            assert np.isfinite(new['p']).all()
            used=base['p']!=new['p']
            affected=new['ix'][used.any((0,2))]
            names=set(new['names'][used.any((1,2))])
            assert not len(np.intersect1d(affected,union))
            if side=='Left':
                assert names==set(info['controls']) and len(affected)==info['sites']
                assert set(names)=={'ResponseLeftToesSide','ResponseLeftToesRoll'}
                assert a.p[affected,1].min()>.0054 and a.p[affected,1].max()<.095
            else:
                assert not names and not len(affected)
            metrics[side]['maxDriver']=float(np.linalg.norm(new['p'],axis=-1).max()*1000.)
            records[side]=dict(original=file_sha(old),updated=file_sha(patch),
                               changedSites=int(len(affected)),changedControls=sorted(names),
                               changedKneeSites=0)
        shutil.copyfile(patch,out/name)
        assert file_sha(out/name)==records[side]['updated']
    (summary/(who+'-sculpt.json')).write_text(json.dumps(metrics,indent=2))
    info['patches']=records
    info['sourceStackMatch']=True
    info['kneeUnion']=len(union)
    (summary/(who+'-pressure.json')).write_text(json.dumps(info,indent=2))
    for side,(ids,faces) in masks.items():
        filename=f'{who}-sweep38-{side}Knee.json'
        proof=before/filename
        d=json.loads(proof.read_text())
        assert d['samples']==38830 and d['intersections']==0
        assert d['vertices']==len(ids) and d['faces']==len(faces)
        d['testedTag']=src
        d['proof']=dict(sha256=file_sha(proof),regionUnchanged=True,
            explanation='Both knee masks were disjoint from every changed position. The rest pose, normals, controls and prior stack are identical.')
        (summary/filename).write_text(json.dumps(d,indent=2))
    print(who,'unchanged knee vertices',len(union),'toe changes',info['sites'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('pressure')
    p.add_argument('dest')
    opt=p.parse_args()
    assert all(t.isalnum()and t.startswith('legAstra')for t in (opt.src,opt.pressure,opt.dest))
    for who in PAIR:
        package(who,opt.src,opt.pressure,opt.dest)
        gc.collect()
