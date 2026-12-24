"""Retain the captured motion and accessories when adding model controls."""
from bend_view import ready
from studio import W,PAIR,complete_weights
from batched_response import coefficients
import numpy as np,shutil,argparse

def copy_take(a,src,dst):
    src=W/'perform'/src/a.who;dst=W/'perform'/dst/a.who
    assert src!=dst and src.is_dir()
    dst.mkdir(exist_ok=True,parents=True)
    assert not any(dst.glob('*.npz')),'Use an unoccupied take'
    for f in sorted(src.glob('*')):
        if not f.is_file():continue
        if f.suffix!='.npz':
            shutil.copy2(f,dst/f.name)
            continue
        clip=dict(np.load(f))
        assert list(clip['names'])==a.joints
        w=complete_weights(a,clip['mat'],clip['w'],clip['shapes'])
        alt=coefficients(a,clip['mat'],check=16)
        assert w.shape==alt.shape
        control=np.array([k.startswith(('ArmPose','Bend','Response'))for k in a.names])
        err=np.abs(alt-w)*control
        i,j=np.unravel_index(err.argmax(),err.shape)
        print(a.who,f.stem,len(w),len(a.names),f'max error {err.max():.8g}',i,a.names[j],flush=True)
        assert err.max()<2e-5
        clip.update(w=w,shapes=np.array(a.names))
        np.savez(dst/f.name,**clip)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('src');p.add_argument('dst')
    p.add_argument('--who',choices=PAIR,default='mr-color')
    opt=p.parse_args()
    copy_take(ready(opt.who,opt.tag),opt.src,opt.dst)
