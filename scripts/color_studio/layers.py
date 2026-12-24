"""Combine reviewed material-space revisions with an unambiguous parent.
Refuse a stale revision, a duplicate or any mismatch in welded indexing.
"""
from pathlib import Path
from touch_up import start
from fit import apply_patch
from studio import W,PAIR,Model
import argparse,shutil,numpy as np,json

def collect(src,dest,patterns,actors=PAIR):
    out={}
    for who in actors:
        a,folder=start(who,src,dest)
        tag=(folder/'base.txt').read_text().strip()
        out[who]=[]
        for spec in patterns:
            parent,selector=spec.split(':')
            branch=W/'work'/parent/who
            if not branch.exists():continue
            assert (branch/'base.txt').read_text().strip()==tag,(parent,who,tag)
            for f in sorted(branch.glob(selector+'.npz')):
                assert not (folder/f.name).exists(),f.name
                assert f.stem!='grips'
                apply_patch(a,f)
                shutil.copy2(f,folder/f.name)
                out[who].append(f.name)
        print(who,tag,src,'+',out[who],flush=True)
        del a
    for spec in patterns:
        parent,selector=spec.split(':')
        assert any(list((W/'work'/parent/who).glob(selector+'.npz'))for who in actors),spec
    (W/'work'/dest/'sources.json').write_text(json.dumps(dict(src=src,dest=dest,items=out),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('dest')
    p.add_argument('patterns',nargs='+')
    opt=p.parse_args()
    collect(opt.src,opt.dest,opt.patterns)

