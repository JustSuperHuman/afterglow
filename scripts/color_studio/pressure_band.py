"""Additional non-repeating poses around light contact for calibration."""
from shoulder_path import *

def gather(opt):
    torch.set_num_threads(3);set_num_threads(6)
    for who in PAIR:
        a=ready(who,opt.tag)
        params=json.loads((W/'work'/opt.profile/f'{who}-envelope.json').read_text())
        source,w0,l=bank(a,'palm2')
        vm,vw,labels=bank(a,opt.movie)
        assert labels==l
        m,w=train_poses(a,opt.order,opt.seed)
        for side in SIDES:
            path=W/'metrics'/f'{a.who}-{opt.tag}-{side}-sleeve-{opt.seed}.npz'
            if path.exists():continue
            t=time.monotonic()
            # Select a wide continuum around contact, also retaining soft
            # contacts that were just separated by a first pass.
            X=np.asarray(params['rows'])
            g=envelope(frames(a,side,m),X)[0]
            top=np.flatnonzero((g>-19.)&(g<27.))
            update=(np.abs(vm[:,a.idx[side+'Arm']]-source[:,a.idx[side+'Arm']])).max((1,2))
            add=np.flatnonzero((update>.0001)&np.array([s.startswith(('test/holdout','secondary/'))for s in l]))
            mm=np.concatenate((vm[add],m[top]))
            ww=np.concatenate((vw[add],w[top]))
            keys=np.r_[add,-1-top]
            print(who,side,len(add),'projected',len(top),'fresh',flush=True)
            freq=measure(a,side,mm,ww,opt.skip)
            np.savez(path,rows=keys,**frames(a,side,mm),**freq)
            print(a.who,side,'samples',len(mm),'hits',np.count_nonzero(freq['hits']),
             'depth',np.percentile(freq['gap'],[0,5,25,50,90]).round(1),'sec',round(time.monotonic()-t),flush=True)
        del a,m,w,vm,vw
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('profile')
    ap.add_argument('movie')
    ap.add_argument('--order',type=int,default=12)
    ap.add_argument('--skip',type=int,default=2)
    ap.add_argument('--seed',type=int,default=10401)
    gather(ap.parse_args())

