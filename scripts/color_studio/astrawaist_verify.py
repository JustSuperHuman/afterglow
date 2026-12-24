"""Confirm hand contact, equipment clearance and deformation on the film takes."""
import argparse
import gc
import json
import time
import numpy as np
import torch
from scipy.spatial import cKDTree

from astrawaist_plate import BASE
from bend_view import ready
from closest import evaluate
from collision import Surface,set_num_threads
from contact_check import tube
from elastic import maps
from grasp import sets,distance
from handle_fit import path
from load_path import width
from pose_bank import bank
from setlist import programs
from studio import PAIR,SIDES,Skin,W,tensor,to_np,mul3


def joined(a,bodies,hands):
    items=np.r_[bodies,hands]
    lut=np.full(len(a.p),-1)
    lut[items]=np.arange(len(items))
    f=lut[a.f]
    f=f[(f>=0).all(1)]
    torso=f[(f<len(bodies)).all(1)]
    palm=f[(f>=len(bodies)).all(1)]
    def edges(tri):
        return np.unique(np.sort(np.c_[tri.ravel(),np.roll(tri,1,axis=1).ravel()],1),axis=0)
    return Surface(a.p[items],torso,edges(palm)),Surface(a.p[items],palm,edges(torso))


def hands(a,film):
    x,y,z=a.p.T
    bodies=np.where((a.first>=a.offsets[1])&(a.first<a.offsets[4])&(abs(x)<.27)
                    &(y>a.hy-.228)&(y<a.hh-.105))[0]
    trunk=Skin(a,bodies,normals=False)
    reports={}
    for slug in ('lunge','switch'):
        with np.load(W/'perform'/film/a.who/(slug+'.npz')) as data:
            m=data['mat'];w=data['w']
        Q=[]
        for k in range(0,len(m),24):
            sl=slice(k,k+24)
            Q.append(to_np(trunk.evaluate(m[sl],w[sl],False)[0])*1e3)
        Q=np.concatenate(Q)
        for side in SIDES:
            ids,grp=sets(a,side)
            palm=Skin(a,ids,normals=False)
            wall,fingers=joined(a,bodies,ids)
            gaps=[];hits=[]
            for k in range(0,len(m),18):
                sl=slice(k,k+18)
                h=to_np(palm.evaluate(m[sl],w[sl],False)[0])*1e3
                body=Q[sl]
                pts=np.concatenate((body,h),axis=1)
                hits.extend((wall.count(pts)+fingers.count(pts)).tolist())
                test=[]
                for p,q in zip(body,h):
                    d=cKDTree(p).query(q,distance_upper_bound=10.)[0]
                    keep=np.where(d<10.)[0]
                    assert len(keep)
                    test.append(q[keep])
                cap=max(len(v) for v in test)
                req=np.stack([v[np.arange(cap)%len(v)] for v in test])
                result=evaluate(body,wall.f,wall.nodes,req)
                gaps.extend(np.min(result[:,:,0],axis=1).tolist())
            key=slug+'-'+side
            reports[key]={'hits':int(sum(hits)),'gapMM':np.round(np.percentile(gaps,[0,50,100]),4).tolist()}
            print(a.who,film,key,reports[key],flush=True)
            del palm
    return reports


def equipment(a,film,ids):
    body=Skin(a,ids,normals=False)
    grip=path(a)
    if not grip.is_file():grip=W/'work'/'grasp1'/a.who/'grips.npz'
    config=np.load(grip)
    report={}
    for move in programs[a.who]:
        slug=move.slug
        data=np.load(W/'perform'/film/a.who/(slug+'.npz'))
        kit=data['kit'].tolist()
        if not kit:continue
        m=data['mat'];w=data['w'];gear=data['gear']
        hardware=json.loads((W/'sources'/a.who/(slug+'.json')).read_text())['hardware']
        bar=len(kit)==1
        low=[np.inf,np.inf]
        for k in range(0,len(m),24):
            sl=slice(k,k+24)
            Q=to_np(body.evaluate(m[sl],w[sl],False)[0])
            for j in range(len(kit)):
                center,axis=gear[sl,j,:3,3],gear[sl,j,:3,1]
                r,h=distance(a,Q,center,axis)
                R=config['radius'][(2 if bar else 0)+j]
                if bar:
                    plate=tube(r,abs(h)-.600,hardware[0][1][0],.025)
                    shaft=tube(r,h,R,.572)
                else:
                    f=width(a,hardware[j][2][2])
                    plate=tube(r,abs(h)-f,.066,.0215)-.006
                    shaft=tube(r,h,R,f-.0275)
                low=[min(low[0],plate.min()),min(low[1],shaft.min())]
        report[slug]=np.round(np.asarray(low)*1000.,3).tolist()
    print(a.who,film,'minimum equipment plate / shaft mm',report,flush=True)
    return report


def shifts(a,data,film):
    ids=data['ix']
    base=tensor(data['baseP']*1000.)
    delta=tensor(data['p'].reshape(len(data['p']),-1)*1000.)
    cols=[a.names.index(k) for k in data['names']]
    m,w,l=bank(a,'pathTrialJ')
    report={}
    def read(m,w):
        out=[]
        for k in range(0,len(m),32):
            sl=slice(k,k+32)
            R=maps(a,m[sl],ids)
            v=base+(tensor(w[sl][:,cols])@delta).view(len(R),len(ids),3)
            out.append(to_np(mul3(R,v)))
        return np.concatenate(out)
    shift=[]
    for start in range(0,len(m),180):
        sl=slice(start,start+180)
        D=read(m[sl],w[sl])
        shift.extend(np.linalg.norm(D,axis=2).max(1).tolist())
    report['bankMax']=dict(label=l[int(np.argmax(shift))],peakMM=round(max(shift),3))
    from studio import complete_weights
    for slug in [v.slug for v in programs[a.who]]+['switch']:
        clip=np.load(W/'perform'/film/a.who/(slug+'.npz'))
        M=clip['mat'];C=complete_weights(a,M,clip['w'])
        D=read(a.canonical(M,'Hips'),C)
        peaks=[np.linalg.norm(np.diff(D,n=j,axis=0),axis=2).max() for j in range(3)]
        report[slug]=np.round(peaks,4).tolist()
    print(a.who,film,'relative shift, speed, acceleration per frame',report,flush=True)
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stamp')
    ap.add_argument('--who',choices=PAIR)
    ap.add_argument('--tag',default='base')
    ap.add_argument('--film')
    ap.add_argument('--equipment',action='store_true')
    ap.add_argument('--shift',action='store_true')
    ap.add_argument('--no-hands',action='store_true')
    opt=ap.parse_args()
    assert opt.stamp.startswith('waistAstra')
    torch.set_num_threads(4);set_num_threads(5)
    for who in ([opt.who] if opt.who else PAIR):
        t=time.monotonic()
        a=ready(who,BASE[who] if opt.tag=='base'else opt.tag)
        film=opt.film or ('formMr7' if who==PAIR[0] else 'stage120')
        report=dict(who=who,tag=opt.tag,film=film)
        if not opt.no_hands:report['hands']=hands(a,film)
        if opt.equipment or opt.shift:
            file=W/'work'/opt.tag/who/(opt.tag+'-Waist.npz')
            data=dict(np.load(file))
            if opt.equipment:report['gear']=equipment(a,film,data['ix'])
            if opt.shift:report['shifts']=shifts(a,data,film)
        (W/'metrics'/f'{opt.stamp}-{who}-verify.json').write_text(json.dumps(report,indent=2))
        print('elapsed',round(time.monotonic()-t,2),flush=True)
        del a
        gc.collect();torch.cuda.empty_cache()
