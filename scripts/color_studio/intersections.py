"""Report where a non-incident triangle cuts the skin using controlling bones."""
import sys
import argparse
from collections import Counter
import re
import numpy as np
from studio import Skin,PAIR,to_np,SIDES
from surface_test import load_series, region
from collision import Surface

def shorten(j):
    return re.sub(r'((Left|Right)Hand(?=[A-Z])|Left|Right|CC_Base_[RL]_?|CC_Base_)','',j).replace('Twist0','').replace('ShareBone','Center')

def contacts(a,rows,group='Hand',side='Left',count=50):
    ids,f=region(a,group,1 if side=='Left' else -1)
    surf=Surface(a.p[ids],f)
    body=Skin(a,ids,normals=False)
    ix=a.first[ids]
    joint=np.array([shorten(j) for j in a.joints])
    b=a.J[ix][np.arange(len(ix)),a.W[ix].argmax(1)]
    tag=joint[b]
    state=Counter();loc=Counter()
    poses=[]
    for i in range(0,len(rows),24):
        sel=rows[i:i+24]
        v,_=body.evaluate(a.m[sel],a.coefs[sel],False)
        for j,p in zip(sel,to_np(v)):
            edges,faces=surf.pairs(p)
            pairs=np.sort(np.stack([b[edges[:,0]],b[faces[:,0]]],axis=1),axis=1)
            local={};coord=Counter()
            for (b1,b2),n in zip(*np.unique(pairs,axis=0,return_counts=True)):
                title=joint[b1]+'-'+joint[b2]
                local[title]=int(n)
            loc.update(local)
            poses.append((len(pairs),a.labels[j],sorted(local.items(),key=lambda x:-x[1])[:4],j))
            if len(pairs):
                pts=np.round(a.p[ids[edges[:,0]]]*1000/20).astype(int)
                state.update(map(tuple,pts))
    print(group,side,'sample count',len(rows),'hits',sum(loc.values()),loc.most_common(15))
    print('mm',[(tuple(int(x)*20 for x in k),c) for k,c in state.most_common(4)])
    print('peak',sorted(poses,reverse=True)[:3])
    print('median',sorted(poses)[len(poses)//2],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--groups',nargs='+',default=['Hand','Shoulder','Hip','Waist'])
    p.add_argument('--side',default='Left')
    p.add_argument('--mode',default='sample')
    args=p.parse_args()
    for who in ([args.who] if args.who else PAIR):
        print(who,args.tag,flush=True)
        a,rows=load_series(who,args.tag,args.mode)
        for group in args.groups:
            contacts(a,rows,group,args.side)
        del a
