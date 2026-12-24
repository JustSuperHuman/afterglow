"""Digit coupling checks on imported motion only.
Filter a short list of implausible lateral and independent finger rotations.
Keep thumb opposition, the index trigger, and the global grip unchanged.
"""
from hands import inputs,adjusted,articulate
from palms import bank,whole,scan,Surface,W,PAIR,SIDES,torch,set_num_threads
from bend_view import ready
from studio import Skin,to_np,position
from batched_response import coefficients
from touch_up import start
from fit import apply_patch
import numpy as np,json,argparse

def feather(v,onset,cap):
    return np.minimum(v,onset)+(cap-onset)*np.tanh(np.maximum(v-onset,0.)/(cap-onset))
def couple(p,settings):
    spread,bend,gate,mix,extension,knuckle,tip=settings
    out=p.copy()
    # Follow the source at ordinary finger spreads. Soften hyperextension
    # and close the lateral fan of the last three fingers at wide angles.
    c=out[:,:4,0]
    c[:,:,1]=np.sign(c[:,:,1])*feather(abs(c[:,:,1]),.45*spread,spread)
    c[:,:,2]=feather(c[:,:,2],.42*extension,extension)
    c[:,:,2]=-feather(-c[:,:,2],.8*knuckle,knuckle)
    f=out[:,:4,1,2]
    f[:]=-feather(-f,bend-.097,bend)
    f=out[:,:4,2,2]
    f[:]=-feather(-f,tip-.07,tip)
    # Interdependence of the ulnar digits. Use equal and opposite changes
    # in flexion, preserving the aggregate grip and leaving the index free.
    for i,k in [(1,2),(2,3),(1,2)]:
        a=out[:,i,:,2]
        b=out[:,k,:,2]
        d=a-b
        y=np.maximum(abs(d)-gate,0.)
        h=.5*mix*np.sign(d)*y*y/(y+.035)
        a-=h;b+=h
    return out

def separate(who,source,dest,donor,low,high,key):
    a,out=start(who,source,dest)
    for file in (W/'work'/donor/who).glob(donor+'-*.npz'):
        data=dict(np.load(file));p=a.p[data['ix']]*1000.
        assert np.array_equal(a.first[data['ix']],data['rawIndex'])
        region=(p[:,2]>low)&(p[:,2]<high)
        if not region.any():continue
        print('include',file.stem,int(region.sum()),'of',len(region),'range',np.min(p[region],0).round(1),np.max(p[region],0).round(1),flush=True)
        for t in ('ix','rawIndex'):data[t]=data[t][region]
        for t in ('p','n'):data[t]=data[t][:,region]
        filename=out/(dest+'-'+file.stem+'.npz')
        np.savez_compressed(filename,**data)
        apply_patch(a,filename)
    return a
def analyze(a,m,w,rows,side,report=False):
    ids,f=whole(a,'Wrist',side)
    surf=Surface(a.p[ids],f)
    sk=Skin(a,ids,normals=False)
    hits=[];probes=[]
    for i in range(0,len(m),28):
        q=1000.*to_np(sk.evaluate(m[i:i+28],w[i:i+28],False)[0])
        r,v=scan(q,surf,np.arange(len(q)))
        if not len(r):continue
        hits.extend(rows[r+i])
        probes.extend(1000.*a.p[ids[v]].mean(1))
    if report:
        print('details',[(int(r),int(np.sum(np.array(hits)==r)),np.mean(np.array(probes)[np.array(hits)==r],0).round().astype(int).tolist())for r in np.unique(hits)[:12]],flush=True)
    return hits
def run(o,who):
    a=separate(who,o.source,o.dest,o.donor,*o.z,None)if o.donor else ready(who,o.source)
    m,w,l=bank(a,o.cap)
    rows=np.flatnonzero([s.startswith(('test/holdout/','secondary/capture/')) for s in l])
    if o.sweep:
        variants=[None,[.15,.89,.20,.65,.22,.69,.54],[.115,.88,.15,.66,.195,.68,.54],[.088,.85,.113,.73,.181,.676,.52],
                  [.063,.812,.097,.75,.16,.67,.51],[.055,.79,.082,.92,.138,.651,.49],[.043,.78,.064,.93,.12,.636,.48]]
    else:variants=[o.settings]
    for side in o.sides:
        if o.sweep:
            rf=json.loads((W/'metrics'/f'{who}-real35-{side}-palms.json').read_text())
            ix=np.unique(np.r_[list(map(int,rf)),rows[::29]])
        else:ix=rows
        M=m[ix].astype(float)
        p=inputs(a,M,side)
        for j,settings in enumerate(variants):
            if settings is not None:
                test=couple(p,settings)
                T=articulate(a,M.copy(),side,test)
                W0=coefficients(a,T,8)
                move=1000.*np.linalg.norm(position(T,a.jp)-position(M,a.jp),axis=-1).max(1)
            else:T=M;W0=w[ix];move=np.zeros(len(M))
            hot=analyze(a,T,W0,ix,side,len(variants)==1 or j in [0,4])
            print(who,side,j,'poses',len(np.unique(hot)),'hits',len(hot),'motion mm',np.percentile(move,[50,90,99,100]).round(2),
                  'poses',np.unique(hot)[:20],flush=True)
        if o.save:m[ix]=T;w[ix]=W0
    if o.save:
        dst=W/'perform'/'battery'/o.save
        dst.mkdir(parents=True,exist_ok=True)
        file=dst/(who+'-long.npz')
        assert not file.exists()
        np.savez(file,joints=a.joints,keys=a.names,mat=m,w=w,labels=l)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who',choices=PAIR);p.add_argument('source');p.add_argument('dest')
    p.add_argument('--donor');p.add_argument('--z',type=float,nargs=2,default=[-15.,56.])
    p.add_argument('--sweep',action='store_true');p.add_argument('--save')
    p.add_argument('--settings',nargs=7,type=float);p.add_argument('--cap',default='wrist37')
    p.add_argument('--sides',choices=SIDES,nargs='+',default=SIDES)
    o=p.parse_args()
    assert not (o.save and o.sweep)
    torch.set_num_threads(3);set_num_threads(5)
    run(o,o.who)

