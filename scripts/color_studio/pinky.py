"""Recover a few degrees of little-finger MCP extension on a tightly closed fist.
Drive the response with PIP and MCP flexion rather than with time or motion names.
"""
from digit_limits import *
from studio import step

def opening(d,s):
    onset,knee,amt=s
    d[:,3,0,2]+=amt*step((-d[:,3,1,2]-onset)/(knee-onset))*step((-d[:,3,0,2]-.23)/.16)
    return d

def assess(a,o):
    m,w,l=bank(a,o.cap)
    rows=np.flatnonzero([s.startswith(('test/holdout/','secondary/capture/'))for s in l])
    for side in SIDES:
        M=m[rows].astype(float)
        v=inputs(a,M,side)
        sel=(-v[:,3,1,2]>.79)&(-v[:,3,0,2]>.23)
        idx=np.flatnonzero(sel)
        print(a.who,side,'eligible',len(idx),flush=True)
        angles=o.angles
        trial=idx
        if not len(trial):continue
        orig=M[trial]
        q=[];rep=[]
        for angle in angles:
            p=opening(v[trial].copy(),(.803,.895,angle))
            changed=articulate(a,orig.copy(),side,p)
            q.append(changed)
            offset=1000.*np.linalg.norm(position(changed,a.jp)-position(orig,a.jp),axis=-1).max(1)
            rep.append(np.percentile(offset,[0,50,90,100]).round(4))
        X=np.concatenate(q)
        wt=coefficients(a,X,10)
        hits=np.array(analyze(a,X,wt,np.arange(len(X)),side),int)
        for j,(angle,r) in enumerate(zip(angles,rep)):
            active=rows[trial[hits[hits//len(idx)==j]%len(idx)]]
            print(side,angle,len(active),'affected',np.unique(active)[:12],'motion',r,flush=True)
        if o.dest:
            assert len(angles)==1
            m[rows[trial]]=X
            w[rows[trial]]=wt
    if o.dest:
        dest=W/'perform'/'battery'/o.dest
        dest.mkdir(exist_ok=True,parents=True)
        file=dest/(a.who+'-long.npz')
        assert not file.exists()
        np.savez(file,joints=a.joints,keys=a.names,mat=m,w=w,labels=l)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source');p.add_argument('--cap',default='wrist37')
    p.add_argument('--dest');p.add_argument('--who',choices=PAIR,nargs='+',default=['ms-color'])
    p.add_argument('--angles',type=float,nargs='+',default=[.014,.018,.021,.024,.028])
    o=p.parse_args()
    torch.set_num_threads(3);set_num_threads(4)
    for who in o.who:assess(ready(who,o.source),o)

