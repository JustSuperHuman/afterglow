"""Summarize connected crossing islands and cloth threshold counts by take."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from astrawaist_plate import PAIR,W


def islands(rows,iv,geod):
    group=[]
    order=np.argsort(rows,kind='stable')
    begin=0
    unique,counts=np.unique(rows,return_counts=True)
    for row,n in zip(unique,counts):
        hits=order[begin:begin+n]
        begin+=n
        points,idx=np.unique(iv[hits],return_inverse=True)
        x=idx.reshape(-1,5)
        graph=sparse.csr_matrix((np.ones(n*4),(x[:,0].repeat(4),x[:,1:].ravel())),
                                shape=(len(points),len(points)))
        size,comp=sparse.csgraph.connected_components(graph,directed=False)
        key=comp[x[:,0]]
        for k in range(size):
            use=hits[key==k]
            group.append((int(row),len(use),float(geod[use].max())))
    return group


def metrics(tag,who):
    prefix=W/'metrics'/f'{tag}-{who}'
    report={}
    with np.load(str(prefix)+'-contacts.npz') as d:
        checked=d['checked']
        rows=d['rows']
        labels=d['labels']
        iv=d['iv']
        geod=d['geod']
        group=islands(rows,iv,geod)
    with np.load(str(prefix)+'-strain.npz')as d:
        assert np.array_equal(labels,d['labels'])
        tests=d['tests'].tolist()
        totals=d['totals']
    takes={'bank':np.arange(0,5503)}
    for tag in sorted(set(i.split('/')[0]for i in labels[5503:])):
        takes[tag]=np.where(np.char.startswith(labels,tag+'/'))[0]
    for label,take in takes.items():
        check=np.isin(rows,take)
        picked=rows[check]
        which=sorted(set(picked.tolist()))
        summary={'strain':dict(zip(tests,np.rint(totals[take].sum(0)).astype(int).tolist())),
                 'frames':int(len(take)),'checked':int(np.isin(take,checked).sum()),
                 'contactCount':len(which),'cuts':len(picked),'materialDistance':{}}
        eligible=set(take.tolist())
        for radius in (12,24,42,54,68,82):
            local=[(row,n,g)for row,n,g in group if row in eligible and g<=radius]
            summary['materialDistance'][radius]={'islands':len(local),'cuts':sum(n for _,n,_ in local),
                                                'poses':len(set(k for k,_,_ in local))}
        report[label]=summary
    return report,np.unique(rows),labels


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--who',choices=PAIR)
    opt=ap.parse_args()
    assert opt.tag.startswith('waistAstra')
    for who in ([opt.who] if opt.who else PAIR):
        base,old,_=metrics('waistAstraInitial',who)
        result,after,labels=metrics(opt.tag,who)
        added=labels[np.setdiff1d(after,old)].tolist()
        removed=labels[np.setdiff1d(old,after)].tolist()
        report=dict(source=base,result=result,new=added,cleared=removed)
        print(who,result['bank']['strain'],'new',added,'cleared',len(removed),flush=True)
        for label,record in result.items():
            print(label,'poses',record['contactCount'],'cuts',record['cuts'],'checked',record['checked'])
            if label!='bank':continue
            for r,new in record['materialDistance'].items():
                print(r,base[label]['materialDistance'][r],'to',new)
        path=W/'metrics'/f'{opt.tag}-{who}-summary.json'
        path.write_text(json.dumps(report,indent=2))
