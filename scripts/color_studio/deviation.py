"""Measure the actual sum of revisions in skin coordinates at every sampled pose.
The Euclidean point delta is an upper bound in world coordinates, including
any linear-blend portion. Normal deltas are pre-normalization chord lengths.
"""
import sys,argparse,json,time
import numpy as np
from studio import W,PAIR

def magnitude(A,B):
    L=np.empty(len(A))
    peak=np.zeros(B.shape[1])
    M=B.reshape(len(B),-1)
    for i in range(0,len(A),96):
        delta=(A[i:i+96]@M).reshape(-1,len(peak),3)
        d=np.einsum('ijk,ijk->ij',delta,delta)
        L[i:i+len(d)]=d.max(1)
        peak=np.maximum(peak,d.max(0))
    return np.sqrt(L),np.sqrt(peak)

def region(folder,parent):
    subsets={}
    for f in sorted(folder.glob("*.npz")):
        if f.name=='grips.npz' or parent and (parent/f.name).exists():continue
        subsets.setdefault(f.stem.split('-')[-1],[]).append(f)
    return subsets

def check(tag,who,cap,source):
    data=np.load(W/'perform/battery'/cap/(who+'-long.npz'))
    labels=data['labels'].tolist()
    byname={name:i for i,name in enumerate(data['keys'])}
    F=data['w'].astype('f')
    cases={r:np.flatnonzero([s.startswith(t)for s in labels]) for r,t in [('film',('palm2/','intermediate/','stage120/')),('captured',('test/holdout/','secondary/capture/')),('bank','')]}
    d=W/'work'/tag/who
    report={}
    for part,items in region(d,W/'work'/source/who if source else None).items():
        patches=[dict(np.load(f))for f in items]
        vid=np.unique(np.concatenate([p['rawIndex']for p in patches]))
        cn=np.unique(np.concatenate([p['names']for p in patches])).tolist()
        A=F[:,[byname[s]for s in cn]]
        out={}
        for k in ['p','n']:
            B=np.zeros((len(cn),len(vid),3),'f')
            for p in patches:
                B[np.ix_([cn.index(n)for n in p['names']],np.searchsorted(vid,p['rawIndex']))]+=p[k]
                assert 'baseP' not in p
            if k=='p':B*=1000.
            row,cols=magnitude(A,B)
            out[k]={'maxFrame':labels[int(row.argmax())],'rawVertex':int(vid[int(cols.argmax())])}
            for key,ids in cases.items():
                if len(ids):out[k][key]=np.round(np.percentile(row[ids],[50,95,100]),4).tolist()
        print(who[:2],part,'film',out['p'].get('film'),'global',out['p']['bank'],out['p']['maxFrame'],'normal',out['n']['bank'][-1],flush=True)
        report[part]=out
    (W/'metrics'/f'{who}-{tag}-{cap}-delta.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('cap')
    p.add_argument('--parent')
    p.add_argument('--who',choices=PAIR)
    opt=p.parse_args()
    for who in ([opt.who] if opt.who else PAIR):check(opt.tag,who,opt.cap,opt.parent)

