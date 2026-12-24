"""Evaluate pose-transfer paths near the arm-to-chest contact surface."""
from shoulder_path import *

def gather(opt):
    torch.set_num_threads(3);set_num_threads(6)
    for who in PAIR:
        a=ready(who,opt.tag)
        m,w,l=bank(a,'palm2')
        rng=np.random.default_rng(opt.seed)
        results={side:[]for side in SIDES}
        for cap in opt.sources:
            target,v,_=bank(a,cap)
            for side in SIDES:
                A=frames(a,side,m);B=frames(a,side,target)
                selection=np.array([s.startswith(('test/holdout/','secondary/capture/','secondary/reaches/'))for s in l])
                ids=np.flatnonzero(selection&(size(A['E']-B['E'])>.10))
                region=target[ids]
                weight=v[ids]
                h=measure(a,side,region,weight,skip=2)
                results[side].append(dict(rows=ids,**frames(a,side,region),**h))
                print(who,side,cap,len(ids),np.count_nonzero(h['hits']),flush=True)
        for side in SIDES:
            dst=W/'metrics'/f'{who}-{opt.saveas}-{side}-sleeve-{opt.seed}.npz'
            assert not dst.exists()
            np.savez(dst,**{k:np.concatenate([d[k]for d in results[side]])for k in results[side][0]})
        del a
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('saveas')
    p.add_argument('seed',type=int)
    p.add_argument('sources',nargs='+')
    gather(p.parse_args())
