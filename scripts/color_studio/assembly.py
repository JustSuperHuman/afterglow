"""Assemble one motion library for the master edit, Blender takes and motion QA.
All substitutions are complete clips of equal frame rate. Never alter originals.
The gear remains attached to the same bones whose poses were fitted offline.
"""
from bend_view import ready
from batched_response import coefficients
from studio import W,PAIR,complete_weights
from pathlib import Path
import argparse,hashlib,shutil,json,numpy as np

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def assemble(who,tag,dest,slates,base=None):
    a=ready(who,tag)
    location=W/'perform'
    src=location/(base or ('formMr7' if who==PAIR[0] else 'stage120'))/who
    out=location/dest/who
    assert src.is_dir() and not out.exists(),out
    files={p.name:p for p in src.glob('*') if p.suffix in ('.npz','.glb')}
    for ref in slates:
        take,parts=ref.split(':')
        for slug in parts.split(','):
            f=location/take/who/(slug+'.npz')
            assert f.is_file(),f
            files[f.name]=f
    out.mkdir(exist_ok=False,parents=True)
    manifest={}
    for name,file in sorted(files.items()):
        meta=manifest[name]=dict(src=file.parent.parent.name,sha256=sha(file))
        if file.suffix=='.glb':
            shutil.copy2(file,out/name)
            continue
        d=dict(np.load(file))
        assert list(d['names'])==a.joints
        m=d['mat']; n=len(m)
        assert m.shape==(120,len(a.joints),4,4) and np.isfinite(m).all()
        assert len(d['gear'])==n and np.isfinite(d['gear']).all()
        w=complete_weights(a,m,d['w'],d['shapes'])
        assert np.isfinite(w).all() and len(w)==n
        val=coefficients(a,m,check=16)
        mask=np.array([k.startswith(('ArmPose','Bend','Response'))for k in a.names])
        residual=float(np.abs(w-val)[:,mask].max())
        assert residual<2.e-5,(name,residual)
        meta.update(keys=len(a.names),frames=n,error=residual)
        print(who,name,meta['src'],'frames',n,'keys',len(a.names),'max error',round(residual,9),flush=True)
        d.update(w=w,shapes=np.asarray(a.names))
        np.savez(out/name,**d)
        meta['result']=sha(out/name)
    (W/'metrics'/f'{who}-{dest}-take.json').write_text(json.dumps(manifest,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who',choices=PAIR);p.add_argument('tag');p.add_argument('dest')
    p.add_argument('slates',nargs='+');p.add_argument('--base')
    assemble(**vars(p.parse_args()))

