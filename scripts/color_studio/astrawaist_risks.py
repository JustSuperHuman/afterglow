"""Classify the longest material crossing in each affected library pose.

The two low-cost screens are a trigger for an exact surface test only. They
are intentionally conservative and are not anatomical caps on motion.
"""
import argparse
from collections import Counter
import csv
import gc
import json

import numpy as np

from studio import Model,PAIR,SIDES,W,position
from setlist import programs


def geometry(who,model):
    d=W/'work'/model/who
    a=Model(who,(d/'base.txt').read_text().strip())
    for path in d.glob('*.npz'):
        with np.load(path)as h:
            if 'baseP' in h:
                assert np.array_equal(a.first[h['ix']],h['rawIndex'])
                a.p[h['ix']]+=h['baseP']
    return a


def pose_metrics(a):
    with np.load(W/'perform'/'battery'/'pathTrialJ'/(a.who+'-long.npz'))as d:
        M=[d['mat']]
        l=d['labels'].tolist()
    selected={v.slug for v in programs[a.who]}|{'switch','release'}
    for slug in sorted(selected):
        with np.load(W/'perform'/'staged19'/a.who/(slug+'.npz'))as d:
            M.append(d['mat'])
            l.extend(f'{slug}/{j}' for j in range(len(M[-1])))
    mat=a.canonical(np.concatenate(M).astype(float),'Hips')
    limbs=[a.idx[s+'UpLeg']for s in SIDES]
    T=mat[:,limbs]
    directions=-T[:,:,:3,1]
    torso=mat[:,a.idx['Spine2'],:3,1]
    pitch=np.degrees(np.arctan2(directions[:,:,2],-directions[:,:,1]))
    out=np.degrees(np.arcsin(np.clip(directions[:,:,0],-1.,1.)))*np.array([1.,-1.])
    trunk=np.degrees(np.arctan2(torso[:,2],torso[:,1]))
    angle=np.degrees(np.arccos(np.clip((directions*torso[:,None]).sum(-1),-1.,1.)))
    hips=position(T,a.jp[limbs])*1000.
    d=hips[:,0]-hips[:,1]
    t=directions[:,0]-directions[:,1]
    # Minimum distance between *matching* thigh stations, not arbitrary
    # closest points on the two limbs. This accounts for sagittal offsets.
    s=np.clip(-(d*t).sum(1)/np.maximum((t*t).sum(1),1.e-8),112.,418.)
    gap=np.linalg.norm(d+s[:,None]*t,axis=1)
    return l,pitch,out,trunk,angle.min(1),gap


def source_clip(who,label):
    clips=json.loads((W/'sources'/'clips.json').read_text())
    for name,src in [('secondary/capture','samples'),('test/holdout','holdout')]:
        if label.startswith(name+'/'):
            f=json.loads((W/'baseline'/f'{who}-{src}.json').read_text())['frames']
            row=int(label.rsplit('/',1)[1])
            if row//f<len(clips):return clips[row//f]+' '+str(row%f)
    return label


def assess(who,opt):
    a=geometry(who,opt.base)
    l,pitch,out,trunk,angle,gap=pose_metrics(a)
    prefix=W/'metrics'/f'{opt.tag}-{who}'
    data=np.load(str(prefix)+'-contacts.npz')
    r=data['rows']
    selected=r<5503
    iv=data['iv'][selected]
    r=r[selected]
    rest=a.p[iv]*1e3
    rest[:,:,1]-=a.hy*1e3
    A=rest[:,:2].mean(1)
    B=rest[:,2:].mean(1)
    span=np.linalg.norm(A-B,axis=1)
    depth=json.loads((W/'metrics'/f'{opt.tag}-{who}-depth.json').read_text())
    group=np.full(len(l),'clear',dtype='U20');group[5503:]='workout'
    rows=[]
    for i in np.unique(r):
        use=np.flatnonzero(r==i)
        j=use[np.argmax(span[use])]
        lo,hi=sorted([A[j],B[j]],key=lambda p:p[1])
        # Count every pose once, using the most widely separated crossing
        # from the resting mesh to classify compound contacts consistently.
        if lo[0]*hi[0]<0. and hi[1]<-100.:
            case='opposite thighs'
        elif hi[1]<0. and max(abs(lo[0]),abs(hi[0]))<60.:
            case='central seam'
        elif span[j]>=215. and lo[1]<0.<hi[1]:
            case='thigh to trunk'
        else:
            case='front or outer hip'
        group[i]=case
        signed=depth[str(i)]
        estimated=''
        if case=='thigh to trunk':
            estimated=round(signed['thighTrunk'],2)
        elif case=='opposite thighs':
            estimate=max(signed['rightIntoLeft'],signed['leftIntoRight'])
            if estimate<95.:estimated=round(estimate,2)
        rows.append(dict(index=int(i),label=l[i],source=source_clip(who,l[i]),region=case,
            pairs=len(use),materialSpanMM=round(float(span[j]),1),estimatedDepthMM=estimated,
            lowerX=round(float(lo[0]),1),lowerFromHip=round(float(lo[1]),1),lowerZ=round(float(lo[2]),1),
            upperX=round(float(hi[0]),1),upperFromHip=round(float(hi[1]),1),upperZ=round(float(hi[2]),1),
            leftPitch=round(float(pitch[i,0]),1),rightPitch=round(float(pitch[i,1]),1),
            leftOut=round(float(out[i,0]),1),rightOut=round(float(out[i,1]),1),trunkPitch=round(float(trunk[i]),1),
            minAngle=round(float(angle[i]),1),thighGap=round(float(gap[i]),1)))
    with open(str(prefix)+'-risk.csv','w',newline='',encoding='utf-8')as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    report={}
    for case in sorted(set(row['region'] for row in rows)):
        sub=[x for x in rows if x['region']==case]
        used=group==case
        strongest=sorted(sub,key=lambda x:-x['pairs'])[:4]
        widest=sorted(sub,key=lambda x:-x['materialSpanMM'])[:3]
        deepest=sorted(sub,key=lambda x:-(x['estimatedDepthMM']or 0.))[:3]
        summary=dict(poses=len(sub),origin=dict(Counter(x['label'].rsplit('/',1)[0]for x in sub)),
                     largestPairCount=strongest,largestSpan=widest,
                     largestEstimatedDepth=deepest if deepest[0]['estimatedDepthMM'] else [],
                     rangeGapMM=np.percentile(gap[used],[0,50,100]).round(2).tolist(),
                     rangeAngleDeg=np.percentile(angle[used],[0,50,100]).round(2).tolist())
        print(who,case,len(sub),'max span',widest[0]['index'],'pairs',strongest[0]['index'],
              'depth',[(h['index'],h['estimatedDepthMM'])for h in deepest],flush=True)
        report[case]=summary
    select=group=='workout'
    screens={}
    for name,test in [('gapUnder190',gap<190.),('angleUnder78',angle<78.),('angleUnder35',angle<35.)]:
        screens[name]=dict(Counter(group[test].tolist()))
    for label in ['gap','angle']:
        metric=gap if label=='gap'else angle
        j=5503+np.argmin(metric[select])
        screens['minFilm'+label]=[l[j],round(float(metric[j]),2)]
    report['screens']=screens
    print(who,screens,flush=True)
    (W/'metrics'/f'{opt.tag}-{who}-risk.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base');p.add_argument('tag')
    opt=p.parse_args()
    assert opt.tag.startswith('waistAstra')
    for who in PAIR:
        assess(who,opt)
        gc.collect()
