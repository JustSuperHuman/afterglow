"""Verify every authored sample against the actual native runtime.
Read frame and shape names from both caches. Old takes lack the last pose
responses. Reconstruct them from the pose itself, on the indicated rig.
"""
import argparse
from cycle_eval import Reader
from studio import *

def errors(a,source,ref,step=512):
    p=Reader(a,source)
    r=Reader(a,ref)
    assert p.frames==r.frames and r.spec['shapes']==a.names
    max_m,max_w,max_j=[],[],[]
    for i in range(0,len(p.store),step):
        idx=slice(i,i+step)
        m=p.matrices(idx)
        cm=r.matrices(idx)
        w=complete_weights(a,m,p.coefs(idx),p.spec['shapes'])
        u=r.coefs(idx)
        max_m.append(abs(m-cm).max((-1,-2)))
        max_w.append(abs(w-u))
        max_j.append(np.linalg.norm(position(m,a.jp)-position(cm,a.jp),axis=-1)*1000.)
    return tuple(map(np.concatenate,[max_m,max_w,max_j]))

def compare(a,o):
    dm,dw,dj=errors(a,o.source,o.ref)
    print(a.who,len(dm),'samples',dm.shape[1],'bones',dw.shape[1],'shapes',flush=True)
    passed=True
    data={}
    for name,d,keys,limit in [('matrix',dm,a.joints,o.matrix),('joint_mm',dj,a.joints,o.mm),('shape',dw,a.names,o.shape)]:
        assert d.shape[1]==len(keys) and np.isfinite(d).all()
        i,j=map(int,np.unravel_index(np.argmax(d),d.shape))
        top=d.max(1)
        outside=int((top>limit).sum())
        print(name,'peak',float(d[i,j]),keys[j],'@',i,'outside',outside,'over',limit,flush=True)
        data[name]=dict(peak=float(top.max()),where=i,channel=keys[j],threshold=limit,failures=outside)
        if outside:
            passed=False
            print('worst',[(int(idx),keys[d[idx].argmax()],float(top[idx])) for idx in np.argsort(-top)[:8]],flush=True)
        if name=='shape':
            for group in ('Response','Bend','HipAir','KneePressure'):
                idx=[i for i,k in enumerate(keys)if group in k]
                if len(idx):print(group,float(d[:,idx].max()),flush=True)
    out=W/'test'/(o.ref+'-'+o.source+'-'+a.who+'-parity.json')
    out.write_text(json.dumps(dict(tag=a.tag,rows=len(dm),passed=passed,metrics=data),indent=2))
    return passed

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('source');p.add_argument('ref')
    p.add_argument('--who',choices=PAIR,nargs='+',default=PAIR)
    p.add_argument('--matrix',type=float,default=.0008)
    p.add_argument('--shape',type=float,default=.001)
    p.add_argument('--mm',type=float,default=.25)
    o=p.parse_args()
    result=[compare(Model(w,o.tag,weld=False),o) for w in o.who]
    if not all(result):raise SystemExit(1)

