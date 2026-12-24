"""Small feathered contour corrections on the oblique and side panel.

Use the existing hip/waist responses. Protect prior pressure poses and
hand contacts during regression. Support is expressed on the welded mesh,
with the material vertex id for exact transfer. No model bake.
"""
import argparse
import gc
import json
import time
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
import torch

from astrawaist_sides import contour
from bend_view import ready
from clay import vertex_normals
from fit import apply_patch
from film_check import motions
from pose_bank import bank
from studio import PAIR,W,norm,step
from touch_up import start


def scalar(a,opt):
    mr=a.who==PAIR[0]
    labels,_,weights=motions(a,['staged19'])
    _,w,library=bank(a,'pathTrialJ')
    names=[name for name in a.names if ('Hip' in name or 'Waist' in name)
           and not name.endswith('Hip30')]
    cols=[a.names.index(k)for k in names]
    F=np.concatenate((w,weights))[:,cols].astype('d')
    m=len(library)
    assert m==5503
    label=library+labels
    stage=np.arange(len(F))>=m
    release=np.array([k.startswith('staged19/release/')for k in label])
    grip=np.array([k.startswith(('staged19/switch/','staged19/lunge/'))for k in label])
    with np.load(W/'metrics'/f'waistAstraJoined15-{a.who}-contacts.npz')as d:
        hard=np.isin(np.arange(len(F)),np.unique(d['rows']))
    # Let the iliac crest stay subtly rounded at rest on Mr. Ms's outer
    # panel is already smooth in neutral and needs only a moving response.
    bias=float(mr)
    target=np.full(len(F),.79 if mr else .0)
    rates=np.ones(len(F))
    if not mr:
        # The outer panel tucks in during standing abduction + thigh roll.
        # The pose response follows that combination across the library.
        lateral=F[:,names.index('ResponseLeftHipOpen')]
        side=-F[:,names.index('ResponseLeftHipSide')]
        target=np.clip(.98*lateral+.84*side,-.3,.85)
    rates[stage]=3.
    rates[hard]=7.
    target[hard]=.76 if mr else .0
    rates[release]=72.
    target[release]=1.
    rates[grip]=350. if mr else 36.
    target[grip]=0.
    if opt.guard:
        checks=set()
        stressed=set()
        for trial in opt.guard:
            record=json.loads((W/'metrics'/f'{trial}-{a.who}-delta.json').read_text())['library']
            checks.update(record['rows'])
            checks.update(record.get('additional',[]))
            stressed.update(record.get('contacts',[]))
        rates[release]=220.
        rates[grip]=820.
        if not mr:
            rates[list(stressed)]=82.
            target[list(stressed)]=0.
        rates[list(checks)]=36000.
        target[list(checks)]=.08 if mr else 0.
    anchor=27. if mr else 8.
    ridge=anchor*np.eye(len(names))
    gram=F.T*rates
    c=np.linalg.solve(gram@F+ridge,gram@(target-bias))
    def objective(c):
        y=bias+F@c
        d=y-target
        high=np.maximum(y-1.14,0.)+np.minimum(y+(.27 if mr else .45),0.)
        avoid=(np.maximum(y-.06,0.)+np.minimum(y+.06,0.))*grip
        cost=rates@(d*d)+187.*(high@high)+1250.*(avoid@avoid)+anchor*(c@c)
        grad=2.*(F.T@(rates*d+187.*high+1250.*avoid)+anchor*c)
        return cost,grad
    c=minimize(objective,c,jac=True,method='L-BFGS-B',options={'ftol':1.e-12,'maxiter':1100,'maxcor':65}).x
    active=abs(c)>.0005
    c=c[active]
    names=np.array(names)[active]
    y=bias+F[:,active]@c
    report={}
    for k,mask in [('release',release),('grip',grip),('pressure',hard),('all',np.arange(len(y))>=0)]:
        report[k]=np.percentile(y[mask],[0,50,100]).round(4).tolist()
    print(a.who,'controller',len(c),'peak',round(float(max(abs(c))),3),report,flush=True)
    return names,c,bias,report


def field(a,opt):
    x,y,z=a.p.T*1e3
    def bell(d,s):
        return np.exp(-.5*(d/s)**2)*step((3.0-abs(d)/s)/.8)
    if a.who==PAIR[0]:
        # Soften the ledge between the lateral abdominal wall and the
        # waistband, preserving the upper muscle and the lower belt lip.
        side=np.where(x<0.,-1.,1.)
        center=np.where(x<0.,1039.+.215*(z-26.),1051.+.20*(z-11.))
        amp=np.where(x<0.,4.7,2.75)
        middle=amp*bell(y-center,21.8)
        if opt.crest:
            center=np.where(x<0.,1035.+.335*(z-41.),1048.+.22*(z-11.))
            middle=np.where(x<0.,3.24*bell(y-center,25.)+6.38*bell(y-center,12.1)*bell(z-45.,19.6),
                           3.72*bell(y-center,22.6))
        if opt.round:
            center=np.where(x<0.,1041.+.24*(z-46.),1048.+.20*(z-12.))
            middle=np.where(x<0.,3.24*bell(y-center,25.)+5.17*bell(y-center,14.5)*bell(z-50.,24.),
                           3.58*bell(y-center,22.8))
        tuck=.61*bell(y-center-55.,25.)+.47*bell(y-center+43.,18.)
        seam=step((abs(x)-105.)/31.)*step((109.-z)/35.)*step((z+66.)/42.)
        value=side*seam*(middle-tuck)
    else:
        # Redistribute the small lateral indentation over the outer panel,
        # taper to zero before entering either the tape or the gluteal arc.
        center=949.+.095*(z-81.)
        amp=4.82*bell(y-center,20.3)-1.1*bell(y-center+53.,23.5)-.55*bell(y-center-52.,26.)
        if opt.crest:
            amp=3.76*bell(y-center,24.5)+1.35*bell(y-center+1.,10.6)-.79*bell(y-center+58.,21.)-.32*bell(y-center-54.,26.)
        seam=step((x-139.)/45.)*step((143.-z)/40.)*step((z-14.)/46.)
        if opt.round:
            seam=step((x-139.)/45.)*step((141.-z)/39.)*step((z+20.)/64.)
        if opt.wrap:
            turn=step((z-93.)/48.)
            amp+=opt.turn*turn*(2.04*bell(y-center-1.,22.)+1.71*bell(y-center-.3,10.6))
            seam=step((x-122.)/48.)*step((opt.limit-z)/39.)*step((z+20.)/64.)
        value=amp*seam
    value*=opt.factor
    value[(a.first<a.offsets[1])|(a.first>=a.offsets[4])|(y<a.knee*1000.+116.)|(y>a.hh*1000.-330.)]=0.
    value[abs(value)<.0006]=0.
    P=np.zeros_like(a.p)
    P[:,0]=value*.001
    return P


def build(who,opt):
    a,folder=start(who,opt.base,opt.dest)
    names,c,bias,report=scalar(a,opt)
    dp=field(a,opt)
    prior=np.zeros(len(a.p),bool)
    for path in folder.glob('*.npz'):
        with np.load(path)as d:
            if 'baseP' in d:
                prior[d['ix'][np.abs(d['baseP']).max(1)>0.]]=True
    active=abs(dp).max(1)>0.
    if prior.any():
        gap=cKDTree(a.p[prior]).query(a.p[active])[0]
        dp[active]*=step((gap-.006)/.018)[:,None]
        dp[abs(dp).max(1)<.0000006]=0.
    before=a.p
    after=before+dp*bias
    n0=vertex_normals(before,a.f)
    n1=vertex_normals(after,a.f)
    author=a.N[a.first]
    dn=norm(author+n1-n0)-author
    # The same response amplitude controls the shading correction. This
    # central derivative retains the original weighted custom normals.
    delta_n=(vertex_normals(after+.34*dp,a.f)-vertex_normals(after-.34*dp,a.f))/.68
    active=abs(dp).max(1)>0.
    wall=np.zeros(len(before),bool)
    wall[np.unique(a.f[active[a.f].any(1)])]=True
    wall&=(before[:,1]<a.hh-.33)&(before[:,1]>a.knee+.116)
    wall&=~prior
    dn[~wall]=0.
    delta_n[~wall]=0.
    ix=np.flatnonzero(active|(abs(dn).max(1)>.000015)|(abs(delta_n).max(1)>.000022))
    p=(c[:,None,None]*dp[None,ix]).astype('f')
    n=(c[:,None,None]*delta_n[None,ix]).astype('f')
    p[np.abs(p).max(2)<.00000012]=0.
    n[np.abs(n).max(2)<.000079]=0.
    data=dict(names=names,ix=ix,rawIndex=a.first[ix],p=p,n=n)
    if bias:
        data.update(baseP=dp[ix].astype('f'),baseN=dn[ix].astype('f'))
    assert all(np.isfinite(data[k]).all()for k in data if k!='names')
    # A transfer built on the latest stack must still match the exact source
    # rest surface at every material vertex used by the additive patch.
    for path in folder.glob('*.npz'):
        with np.load(path)as d:
            if 'baseP' not in d:continue
            x,j,k=np.intersect1d(d['rawIndex'],data['rawIndex'],return_indices=True)
            if not len(x):continue
            assert not np.any(d['baseP'][j]),(path.name,len(x),abs(d['baseP'][j]).max())
    file=folder/(opt.dest+'-Side.npz')
    np.savez_compressed(file,**data)
    print(who,len(ix),'vertices',round(float(abs(dp).max()*1000.),3),'mm field',flush=True)
    apply_patch(a,file)
    shot,frame=(6,0)if who==PAIR[0]else(7,90)
    profile=contour(a,opt.dest,shot,frame)
    path=W/'metrics'/f'{opt.dest}-{who}-profile.csv'
    np.savetxt(path,profile,delimiter=',',fmt='%.5f')
    (W/'metrics'/f'{opt.dest}-{who}-field.json').write_text(json.dumps(dict(bias=bias,keys=names.tolist(),c=c.tolist(),stats=report),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base');p.add_argument('dest')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--factor',type=float,default=1.)
    p.add_argument('--crest',action='store_true')
    p.add_argument('--round',action='store_true')
    p.add_argument('--wrap',action='store_true')
    p.add_argument('--turn',type=float,default=1.)
    p.add_argument('--limit',type=float,default=185.)
    p.add_argument('--guard',nargs='*')
    opt=p.parse_args()
    assert opt.dest.startswith('waistAstra')
    torch.set_num_threads(1)
    for who in ([opt.who]if opt.who else PAIR):
        build(who,opt)
        gc.collect()
