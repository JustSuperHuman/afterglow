"""Check rare full-hand closures against an optional secondary PIP curve."""
from digit_limits import *
from hands import soften
def scan_caps(who,tag,opts):
    a=ready(who,tag)
    m,w,l=bank(a,'wrist37')
    rows=np.flatnonzero([s.startswith(('test/holdout/','secondary/capture/'))for s in l])
    for side in SIDES:
        M=m[rows].astype(float)
        v=inputs(a,M,side)
        ix=np.flatnonzero((-v[:,1:4,1,2]).max(1)>min(opts)-.066)
        print(who,side,'strong grips',len(ix),flush=True)
        # Use the already corrected wrist and the real articulated hand.
        # Do not involve the thumb, index, or the interphalangeal tip joints.
        for cap in opts:
            inp=v[ix].copy()
            inp[:,1:4,1,2]=-soften(-inp[:,1:4,1,2],cap)
            t=M[ix].copy()
            T=articulate(a,t,side,inp)
            X=coefficients(a,T,8)
            hits=analyze(a,T,X,rows[ix],side)
            delta=1000.*np.linalg.norm(position(T,a.jp)-position(M[ix],a.jp),axis=-1).max(1)
            print(side,cap,len(hits),np.unique(hits)[:18],'peak mm',round(float(delta.max()),2),flush=True)
if __name__=='__main__':
    import sys
    torch.set_num_threads(3);set_num_threads(5)
    scan_caps(sys.argv[1],sys.argv[2],list(map(float,sys.argv[3:])))
