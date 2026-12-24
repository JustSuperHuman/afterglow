"""Inspect a raw-index transfer before composing independently edited regions."""
from bend_view import ready
from studio import W,Model
from pathlib import Path
import sys,numpy as np,gc
def ranges(a,b,file):
    z=dict(np.load(file));raw=z['rawIndex']
    p=a.P[raw];q=b.P[raw]
    d=np.linalg.norm(p-q,axis=-1)*1e3
    kin=np.linalg.norm(z['p'],axis=-1).max(0)*1e3
    s=np.linalg.norm(z.get('baseP',np.zeros_like(p)),axis=-1)*1000.
    n=np.linalg.norm(z['n'],axis=-1).max(0)+np.linalg.norm(z.get('baseN',np.zeros_like(p)),axis=-1)
    print(file.stem,'total',len(raw),'differing',int((d>0).sum()),'new controls',len(z['names']),flush=True)
    for mask in [(d>0),(d>.01)&(s+kin>.0005),(d>.1)&(s+kin>.01)]:
        if not mask.any():continue
        print('size',mask.sum(),'range',np.rint(np.stack([p[mask].min(0),p[mask].max(0)])*1e3).astype(int).tolist(),'peak diff, base, motion, normals',np.array([x[mask].max()for x in [d,s,kin,n]]).round(6).tolist(),flush=True)
        ix=np.flatnonzero(mask)[(d[mask]*(kin[mask]+s[mask]+1.e-8)).argmax()]
        print('worst',raw[ix],(p[ix]*1e3).round(2),np.round([d[ix],s[ix],kin[ix],n[ix]],6))
def run(who,source,tag,pattern):
    a=ready(who,source)
    t=W/'work'/tag/who
    b=Model(who,(t/'base.txt').read_text().strip())
    for f in t.glob(pattern+'.npz'):ranges(a,b,f)
if __name__=='__main__':run(*sys.argv[1:])

