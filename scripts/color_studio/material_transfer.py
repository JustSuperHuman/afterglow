"""Transfer isolated proof patches between bakes with changed welded ordering.

The target must have the exact same material vertex stream and control basis.
Only non-overlapping displacements can transfer by raw vertex identity.
"""
from bend_view import ready
from studio import W,Model
from touch_up import start
from fit import apply_patch
from rig import write
import numpy as np,json,gc,argparse

def combine(who,src,dest,patches,bake):
    a,out=start(who,src,dest)
    report=dict(source=src,edits={})
    for term in patches:
        tag,mask=term.split(':')
        d=W/'work'/tag/who
        b=Model(who,(d/'base.txt').read_text().strip())
        assert a.joints==b.joints and a.names[:len(b.names)]==b.names
        assert np.array_equal(a.offsets,b.offsets)
        for x,y in zip(a.ps,b.ps):
            assert x['material']==y['material']
            assert np.array_equal(a.g.accessor(x['indices']),b.g.accessor(y['indices']))
        paths=sorted(d.glob(mask+'.npz'))
        assert paths,term
        for path in paths:
            data=dict(np.load(path))
            raw=data['rawIndex']
            assert np.array_equal(raw,b.first[data['ix']])
            idx=a.welded[raw]
            assert np.array_equal(a.first[idx],raw)
            assert np.array_equal(a.P[raw],b.P[raw]),(path,'edit overlaps rest changes')
            assert np.array_equal(a.J[raw],b.J[raw]) and np.array_equal(a.W[raw],b.W[raw])
            assert np.array_equal(a.D[raw],b.D[raw])
            data['ix']=idx
            file=out/path.name
            assert not file.exists()
            np.savez(file,**data)
            apply_patch(a,file)
            report['edits'][path.name]=dict(tag=tag,base=b.tag,count=len(raw))
            print('transferred',path.stem,len(raw),flush=True)
        del b
        gc.collect()
    (out/'provenance.json').write_text(json.dumps(report,indent=2))
    if bake:write(a,dest)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who');p.add_argument('src');p.add_argument('dest')
    p.add_argument('patches',nargs='+')
    p.add_argument('--bake',action='store_true')
    opt=p.parse_args()
    combine(opt.who,opt.src,opt.dest,opt.patches,opt.bake)

