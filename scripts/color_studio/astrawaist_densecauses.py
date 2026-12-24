"""Give explicit source-clock examples and distinguish isolated crease contacts."""
import json
import argparse
import os
from pathlib import Path
os.environ.update(COLOR_DEVICE='cpu',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',
                  MKL_NUM_THREADS='2',NUMBA_NUM_THREADS='2')
import numpy as np
from collections import Counter
from astrawaist_densemanifest import W,PREFIX
import itertools


def names(who):
    d=json.loads((W/'test'/'set100'/(who+'-cycles.json')).read_text())
    phrases=json.loads((W/'sources'/'clips.json').read_text())
    steps=np.r_[0,np.cumsum(d['frames'])]
    def label(i):
        j=np.searchsorted(steps,i,side='right')-1
        return phrases[j],int(i-steps[j])
    return label


def examples(o):
    directory=W/'metrics'
    label=names(o.who)
    output={}
    for group in ['old','new']:
        base=directory/f'{PREFIX}{o.audit}-{o.who}-library-{group}.npz'
        if not base.exists():continue
        with np.load(base) as d:
            if 'rows' not in d:continue
            rows=d['rows'];zone=d['zone'];span=d['bound'];spread=d['spread'];xyz=d['xyz']
        result={}
        for key,sel in [('short',(spread<10.)&(span<=35.)),
                        ('local',(spread<10.)&(span<=75.)),
                        ('medium',(spread<10.)&(span>75.)&(span<=115.)),
                        ('external',(spread>=10.)|(span>115.))]:
            u,c=np.unique(rows[sel],return_counts=True)
            record={'frames':int(len(u)),'cuts':int(c.sum())}
            record['moves']=dict(Counter(label(i)[0] for i in u).most_common(14))
            size=0
            details=[]
            top=set()
            for j in np.argsort(-c):
                row=u[j]
                motion,index=label(row)
                if motion in top:continue
                top.add(motion)
                mask=(rows==row)&sel
                details.append(dict(id=int(row),move=motion,frame=index,cuts=int(c[j]),
                                    location=Counter(zone[mask].tolist()).most_common(1)[0][0],
                                    restMM=np.round(xyz[mask].mean(0),1).tolist()))
                if len(details)==10:break
            record['examples']=details
            result[key]=record
            print(group,key,len(u),int(c.sum()),list(record['moves'].items())[:4],flush=True)
            if group=='new':
                print('  ',[(r['id'],r['cuts'],r['restMM'])for r in details[:5]],flush=True)
        output[group]=result
    dst=directory/f'{PREFIX}{o.audit}-{o.who}-causes.json'
    dst.write_text(json.dumps(output,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('audit')
    p.add_argument('--who',default='ms-color')
    examples(p.parse_args())
