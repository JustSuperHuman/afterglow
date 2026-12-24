"""A source-clock footwork comparison using the same floor and camera on both rigs."""
from studio import *
from cycle_eval import Reader
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits
import argparse,torch

def extract(a,clock,rows):
    r=Reader(a,clock)
    m=r.matrices(rows)
    w=np.stack([a.weights(frame)for frame in m])
    use=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(a.p[:,1]<.16)
    s=Skin(a,np.flatnonzero(use),normals=False)
    height=[]
    for i in range(0,len(m),15):
        patch=to_np(s.evaluate(m[i:i+15],w[i:i+15],False)[0])
        height.append(patch[:,:,1].min(1))
    return dict(mat=m,shapes=a.names,names=a.joints,w=w,rows=rows,kit=np.array([],dtype='U'),gear=np.zeros((len(rows),0,4,4))),np.concatenate(height)

def run(o):
    who='ms-color'
    rows=np.arange(o.center-60,o.center+60)
    before,h0=extract(Model(who),'dense0',rows)
    after,h1=extract(Model(who,o.tag),o.library,rows)
    # Shared vertical stage contact at the lowest point of either mesh,
    # preserving both the source's airtime and the relative leg paths.
    low=np.minimum(h0,h1)
    raw=np.maximum(0.,.001-low)
    shift=gaussian_filter1d(raw,1.64,mode='nearest')
    shift+=np.logaddexp(0.,(raw-shift)*510.)/510.
    for data,h,folder in [(before,h0,o.incoming),(after,h1,o.staged)]:
        d=W/'perform'/folder/who
        d.mkdir(parents=True,exist_ok=True)
        path=d/'step.npz'
        assert not path.exists(),path
        data['mat'][:,:,1,3]+=shift[:,None]
        assert (h+shift).min()>=-.00002
        print(path,'mm heights',(np.percentile(h+shift,[0,25,75,100])*1.e3).round(2),flush=True)
        np.savez(path,**data,stage_y=shift)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('tag','library','incoming','staged'):p.add_argument(key)
    p.add_argument('--center',type=int,default=42560)
    torch.set_num_threads(3)
    with threadpool_limits(limits=1,user_api='blas'):run(p.parse_args())

