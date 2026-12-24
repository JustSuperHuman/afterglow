"""Rebuild known clips using the exact app hand and contact response.
The archived DCC stress library includes pre-grip hands and synthetic hinges.
Keep their names and order, and clearly separate them in every audit.
"""
import argparse
import numpy as np
from studio import Model,PAIR,SIDES,W,position
from batched_response import coefficients
from pose_bank import bank

def run(who,o):
    a=Model(who,o.tag,weld=False)
    m,w,l=bank(a,o.source)
    for label,valid in [('test/holdout/',True),('secondary/capture/',False)]:
        rows=np.flatnonzero([k.startswith(label)for k in l])
        a.load(valid,extras=False)
        assert len(rows)==len(a.m)
        diff=position(a.m,a.jp)-position(m[rows].astype(float),a.jp)
        norm=1000.*np.linalg.norm(diff,axis=-1)
        wx=coefficients(a,a.m,10)
        print(who,label,len(rows),'top delta mm',sorted([(float(np.round(np.max(norm[:,j]),2)),name)for j,name in enumerate(a.joints)],reverse=True)[:6],flush=True)
        for family in ('UpLeg','Arm','ForeArm','Hand','HandThumb3','HandIndex3'):
            v=norm[:,[a.idx[s+family]for s in SIDES]]
            print(family,np.round(np.percentile(v,[0,50,90,99,100]),5))
        print('key change',float(abs(wx-w[rows]).max()))
        m[rows]=a.m
        w[rows]=wx
    folder=W/'perform'/'battery'/o.dest
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/(a.who+'-long.npz')
    assert not file.exists()
    np.savez(file,joints=a.joints,keys=a.names,mat=m.astype('f'),w=w.astype('f'),labels=l)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('dest');p.add_argument('--source',default='pathTrialJ')
    p.add_argument('--who',choices=PAIR)
    o=p.parse_args()
    for who in ([o.who]if o.who else PAIR):run(who,o)

