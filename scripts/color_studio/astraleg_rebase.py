"""Re-express the verified leg edits in the final proportion stacks.

This is a material-space conversion, with source and result checked on all
raw vertices below knee + 112 mm. Skin weights stay those of the target.
"""
import argparse
import gc
import json
import numpy as np
import torch
from astraleg_compare import TARGET,changes,BASE,PAIR,SOURCES,W,ready
from touch_up import start
from fit import apply_patch
from astraleg_bundle import file_sha


def exact(report,where):
    assert all(not report[k]['different']for k in ('P','N','J','D')),where
    assert not report['POSITION'],where
    assert report['W']['max']<1.e-9,where
    assert all(d['maximum']<3.e-6 for d in report['NORMAL'].values()),where


def run(who,src,dest):
    a=ready(who,SOURCES[who])
    b,out=start(who,TARGET[who],dest)
    assert np.array_equal(a.offsets,b.offsets)
    assert a.joints==b.joints and a.names==b.names
    assert np.array_equal(a.jp,b.jp) and np.array_equal(a.parents,b.parents)
    for x,y in zip(a.ps,b.ps):
        assert x['material']==y['material']
        assert np.array_equal(a.g.accessor(x['indices']),b.g.accessor(y['indices']))
    raw=np.where(a.P[:,1]<a.knee+.112)[0]
    original=changes(a,b,raw)
    exact(original,'base')
    x=a.W[raw].astype('f');y=b.W[raw].astype('f')
    ids=raw[(x!=y).any(1)]
    diffs={'rawCount':len(raw),'differentWeightRowsFloat32':int(len(ids)),
           'maxWeightFloat32':float(np.max(abs(x-y))),
           'affectedRaw':ids.tolist(),'source':SOURCES[who],'target':TARGET[who],
           'before':original,'sourceTestTag':src,'payloads':{}}
    for side in ('Left','Right'):
        name=f'legAstra-{side}.npz'
        file=W/'work'/src/who/name
        with np.load(file)as stored:payload=dict(stored)
        material=payload['rawIndex']
        j=a.welded[material]
        i=b.welded[material]
        assert np.array_equal(a.first[j],material) and np.array_equal(b.first[i],material)
        assert np.all(np.isin(material,raw))
        assert np.array_equal(payload['ix'],j)
        payload['ix']=i
        cols=np.array([a.names.index(k)for k in payload['names']])
        apply_patch(a,file)
        # Keep the intended shading after a sparse save/load cycle on Ms.
        goal=a.morphs('NORMAL')[np.ix_(cols,j)]
        current=b.morphs('NORMAL')[np.ix_(cols,i)]
        change=goal!=current+payload['n']
        payload['n'][change]=(goal-current)[change]
        converted=out/name
        np.savez_compressed(converted,**payload)
        apply_patch(b,converted)
        diffs['payloads'][side]={'count':len(i),'sha256':file_sha(converted),
                               'normalComponentsAdjusted':int(change.sum())}
    result=changes(a,b,raw)
    exact(result,'result')
    assert all(d['maximum']<1.e-7 for d in result['NORMAL'].values())
    diffs['after']=result
    root=BASE/dest
    root.mkdir(exist_ok=True,parents=True)
    (root/(who+'-conversion.json')).write_text(json.dumps(diffs,indent=2))
    print(who,'converted',len(raw),'weight differences in float32',len(ids),diffs['maxWeightFloat32'],
          'remaining position and normal differences',len(result['POSITION']),len(result['NORMAL']),flush=True)
    del a,b
    gc.collect()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('dest')
    p.add_argument('--who',choices=PAIR)
    opt=p.parse_args()
    torch.set_num_threads(1)
    assert all(t.isalnum()and t.startswith('legAstra')for t in (opt.src,opt.dest))
    for who in ([opt.who] if opt.who else PAIR):run(who,opt.src,opt.dest)
