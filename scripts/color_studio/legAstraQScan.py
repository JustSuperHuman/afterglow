"""Resolve lower-leg candidates by checking edge/triangle pairs in both directions."""
from legAstraQDetail import *


def part(a,k):
    y=a.p[:,1]
    # Overlap at both ends to include triangles crossing a cut.
    foot=y<.209
    shin=(y>.154)&(y<a.knee+.128)
    upper=(y>a.knee+.075)&(y<a.hy+.086)
    L,R=[mask(a,s)for s in SIDES]
    i,j=[(foot,foot),(foot,shin),(shin,foot),(foot,upper),(upper,foot)][k]
    return pair_mesh(a,np.flatnonzero(L&i),np.flatnonzero(R&j))


def scan(a,p,rr):
    collected=[]
    t=time.monotonic()
    for j in range(0,len(rr),44):
        sl=rr[j:j+44]
        m,c=motion(a,a.Q,sl)
        q=p.skin.pose(m,c)
        ck=crossings(p,q)
        collected.append(np.c_[sl[ck[:,0]],p.raw[ck[:,1:]]])
        if j in (0,220,880)or j%4400==0:
            print('  exact',j,len(rr),'seconds',round(time.monotonic()-t,1),flush=True)
    data=np.concatenate(collected)
    ix,cnt=np.unique(data[:,0],return_counts=True)
    print('  exact done',len(rr),'seconds',round(time.monotonic()-t,1),'hits',len(data),list(zip(ix.tolist(),cnt.tolist()))[:20],flush=True)
    return data


def run(a,opt):
    r=np.load(directory('Close',a.who)/'legAstraQClocks.npz')['r']
    out=directory(opt.tag,a.who)
    for k in opt.zones:
        test=r[:,k]
        val=opt.radii[k]
        rr=np.flatnonzero((test<=val)&(test>opt.minima[k]))
        if not len(rr):continue
        rr=rr[np.argsort(test[rr])]
        p=part(a,k)
        print('zone',k,'radii',opt.minima[k],val,len(rr),'exact verts',len(p.ids),'unique matrices',len(p.skin.J),flush=True)
        hits=scan(a,p,rr)
        np.savez_compressed(out/f'legAstraQZone{k}.npz',indices=rr,rows=hits[:,0],iv=hits[:,1:])
        del p
        gc.collect()


if __name__=='__main__':
    opt=argparse.ArgumentParser()
    opt.add_argument('--who',nargs='+',default=PAIR)
    opt.add_argument('--zones',type=int,nargs='+',default=list(range(5)))
    opt.add_argument('--radii',type=float,nargs=5,default=[50.,61.,61.,66.,66.])
    opt.add_argument('--minima',type=float,nargs=5,default=[-500.]*5)
    opt.add_argument('--tag',default='Scan')
    options=opt.parse_args()
    for who in options.who:
        a=open_set(who)
        run(a,options)
        del a
        gc.collect()
