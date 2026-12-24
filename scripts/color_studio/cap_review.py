"""Compare the complete shoulder surface for a fixed risk set across poses."""
from cap_space import *
from motion_replay import Preview

def selection(a,risk,side,radius):
    data=np.load(W/'metrics'/(a.who+'-'+risk+'.npz'))
    p=data['parts'][data['pair']]
    rows=np.unique(data['rows'][(p==side[0]+'shoulder').any(1)])
    return np.unique((rows[:,None]+np.arange(-radius,radius+1)).ravel())

def main(a,o):
    tic=time.monotonic()
    left,right=[selection(a,o.risk,s,o.radius)for s in SIDES]
    rows=np.union1d(left,right)
    poses={}
    for field in o.fields:
        bank=Preview(a.who,o.source,field)
        m=bank.matrices(rows)
        poses[field]=(m,complete_weights(a,m,bank.coefs(rows),bank.spec['shapes']))
    for side,sel in zip(SIDES,[left,right]):
        j=np.searchsorted(rows,sel)
        zone=Sleeve(a,side)
        out={}
        for field in o.fields:
            m,w=poses[field]
            score=zone.assess(m[j],w[j],o.batch)
            out[field]=score
            hit,span,bad,low,tiny,thin,short,shrink,long,hi=score.T
            print(side,field,len(sel),'strikes',int(hit.sum()),'at',int(np.sum(hit>0)),'frames','flips',int(bad.sum()),'at',int((bad>0).sum()),'min',low.min().round(3),
                'thin',int(tiny.sum()),'short',int(short.sum()),'long',int(long.sum()),'max',hi.max().round(3),'s',round(time.monotonic()-tic,2),flush=True)
            events=sel[(hit>0)|(bad>0)]
            groups=[]
            for group in np.split(events,np.where(np.diff(events)>5)[0]+1):
                if not len(group):continue
                idx=np.searchsorted(sel,group)
                groups.append((int(group[0]),int(group[-1]),int(hit[idx].sum()),int(bad[idx].sum())))
            print(field,side,'groups',groups,flush=True)
        np.savez(W/'metrics'/(a.who+'-'+o.dest+'-'+side+'.npz'),rows=sel,**out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest');p.add_argument('--fields',nargs='+',default=['reach181','reach194','reach195','reach196'])
    p.add_argument('--source',default='march177');p.add_argument('--tag',default='build190')
    p.add_argument('--who',choices=PAIR,default='ms-color')
    p.add_argument('--risk',default='figure177-set181-mini181')
    p.add_argument('--radius',default=3,type=int)
    p.add_argument('--batch',default=32,type=int)
    o=p.parse_args()
    torch.set_num_threads(4);set_num_threads(5)
    with threadpool_limits(1,user_api='blas'):
        main(ready(o.who,o.tag),o)

