"""Compare deformed proximity probes with skin triangle intersections."""
from touch_samples import *
from stance import live
import argparse,time
def run(who,o):
    a=Model(who,o.tag)
    m,w,r=live(o.cap,who)
    pr=Samples(a,o.density)
    t=time.monotonic()
    cells,est=pr.report(m,w)
    d=np.load(W/'metrics'/f'{who}-{o.reference}.npz')
    g=regions(a)[a.welded[d['iv'][:,[0,2]]]]
    data={};row=d['rows']
    for j,(s,t0)in enumerate(cells):
        q=est[:,j]
        sel=(g==s).any(1)&(g==t0).any(1)
        exact=np.isin(r,row[sel])
        data[s+'-'+t0]=np.stack([r,q,exact],1)
        if not exact.any():continue
        print(s,t0,int(exact.sum()),np.round(np.percentile(q[exact],[0,50,90,100]),2),'extra',[(int(sum((q<k)&~exact)),int(sum((q>=k)&exact)))for k in [-4,0,3,6]],flush=True)
    np.savez(W/'metrics'/f'{who}-{o.dest}-touch.npz',**data)
    print('elapsed',round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dest');p.add_argument('--cap',default='guard52');p.add_argument('--tag',default='trial52')
    p.add_argument('--reference',default='trial52-guard52-risk52');p.add_argument('--density',default=1.,type=float)
    p.add_argument('--who',nargs='+',default=PAIR)
    o=p.parse_args();torch.set_num_threads(3)
    for who in o.who:run(who,o)
