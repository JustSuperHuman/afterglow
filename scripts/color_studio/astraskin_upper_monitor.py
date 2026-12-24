"""In-memory ipsilateral hand and forearm clearance check in the real upper-arm motion."""
from astraskin_upper_transition import *

def samples(p):
    deep=np.flatnonzero(p.weights[:p.dense,list(p.active).index('Bend'+p.side+'Elbow158')]>0.)
    adjacent=np.clip(deep[:,None]+np.arange(-2,3),0,p.dense-1).ravel()
    dense=np.flatnonzero(dense_angles(p)[:p.dense]>.86)
    film=p.film[:p.staged]
    stages=[]
    for slug in ('row','press','wide','arnold','deadlift'):
        selection=np.flatnonzero(np.char.startswith(p.labels[:p.staged],'staged34/'+slug+'/'))
        if not len(selection):continue
        idx=film[selection]
        stages.append(idx[::9])
        stages.append(idx[np.argsort(-dense_angles(p)[idx])[:6]])
    risk=np.unique(np.r_[p.risk[::3],special(p),p.exterior])
    return np.unique(np.r_[adjacent,dense,risk,np.concatenate(stages),p.axis[p.angles>=149.5]])
def check_pose(a,lib,p,label):
    r=samples(p)
    z=capture_far(a,lib,p,label='selections',cases=r)
    d=result(p,label)
    data=crossing(p,z,label,d)
    output=dict(side=p.side,total=len(r),denseSamples=int((r<p.dense).sum()),
                filmSamples=int(((r>=p.dense)&(r<p.hinge)).sum()),hingeSamples=int((r>=p.hinge).sum()))
    for key,record in zip(['before','after'],data):
        rows=record[:,0]
        cases=record[:,1:]
        k=np.unique(rows[rows<p.hinge])
        high=(rows>=p.hinge)
        distal=(cases>=p.n)&high[:,None]
        x=z.b[cases[distal]-p.n,0]*p.sign
        output[key]=dict(library=int((rows<p.dense).sum()),stage=int(((rows>=p.dense)&(rows<p.hinge)).sum()),
                         hinge=int(high.sum()),hingeFrames=len(np.unique(rows[high])),affected=k.tolist(),
                         distalBindPercentilesMm=np.percentile(x,[0,10,50,90,100]).tolist()if len(x)else [])
        print(key,'affected real',k[:33].tolist(),'synthetic wrist x',output[key]['distalBindPercentilesMm'],flush=True)
    (OUT/f'{p.name}-{label}-far.json').write_text(json.dumps(output,indent=2))

if __name__=='__main__':
    cli=select_arguments();cli.add_argument('label');cli.add_argument('--bank',default='set197')
    args=cli.parse_args()
    a=combined(args.bank);lib=library(a,args.bank)
    for side in args.sides:
        p=upper(side,args.bank,keys='all')
        check_pose(a,lib,p,args.label)
        del p
        gc.collect()
