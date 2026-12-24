"""Re-skin measured motions and check for changed intersections and new contacts."""
from legAstraReachMeasure import *
import legAstraReachEnvelope as fit0
import legAstraReachView as views
from types import SimpleNamespace as NS


def read_rule(tag,index):
    p=path(tag)/'legAstraReachRules.json'
    rule=json.loads(p.read_text())[index]
    return rule


def value(F,who,rule):
    if 'airGate'in rule:
        from legAstraReachCurve import evaluate_rule
        phi=evaluate_rule(F,who,rule)
    elif 'center'in rule:phi=fit0.project(F,who,rule)
    else:phi=fit0.profile(F,who,rule)
    phi*=rule.get('strength',1.)
    if rule.get('guard'):
        knee,wide=rule['guard']
        phi*=fit0.smooth((F[:,7]-knee)/wide)
    if rule.get('ease'):
        p,r=rule['ease']
        phi*=fit0.smooth((F[:,22]-p)/r)
    return np.minimum(phi,rule.get('limit',26.))


def transform(rule):
    def method(a,m,w,side):
        phi=value(feature(a,m,side),a.who,rule)
        axis=direction(a,m,side,rule.get('lateral',.38))
        return (*change(a,m,w,side,axis,phi),phi)
    return method


def track(a,r,side,rows,m,y,phi,results):
    idx=np.union1d(rows,np.clip((rows[:,None]+np.arange(-2,3)).ravel(),0,len(r.store)-1))
    subset=np.searchsorted(idx,rows)
    i,j=r.adjacent()[idx],r.adjacent()[r.adjacent()[idx]]
    src=r.matrices(idx)
    dst=src.copy();dst[subset]=y
    beg=anchors(a,src,side);end=anchors(a,dst,side)
    label=['knee','foot','toes']
    usable=np.flatnonzero(np.isin(i,idx)&np.isin(j,idx))
    now=usable
    prev=np.searchsorted(idx,i[usable])
    pp=np.searchsorted(idx,j[usable])
    def summary(v):
        speed=norm1(v[now]-v[prev])
        accel=norm1(v[now]-2.*v[prev]+v[pp])
        return dict(speedPeak=round(float(speed.max()),3),accelPeak=round(float(accel.max()),3),
                    speedRms=round(float(np.sqrt(np.mean(speed**2))),3),
                    accelRms=round(float(np.sqrt(np.mean(accel**2))),3))
    motion={}
    for name in label:
        u=beg[name];v=end[name];dif=v-u
        depth=norm1(dif[subset])
        entry=dict(peakMm=round(float(depth.max()),3),peakRow=int(rows[depth.argmax()]),
            minY=[round(float(z[subset,1].min()),3)for z in (u,v)],
            before=summary(u),after=summary(v),change=summary(dif))
        motion[name]=entry
    angular=np.zeros(len(idx))
    angular[subset]=phi
    velocity=abs(angular[now]-angular[prev])
    acceleration=abs(angular[now]-2*angular[prev]+angular[pp])
    motion.update(peakAngle=round(float(phi.max()),4),angleRow=int(rows[phi.argmax()]),
        peakStep=round(float(velocity.max()),4),stepRow=int(idx[now[velocity.argmax()]]),
        peakAccel=round(float(acceleration.max()),4),accelRow=int(idx[now[acceleration.argmax()]]),
        bendError=round(float(np.max(abs(beg['bend']-end['bend']))),7),
        hipError=round(float(abs(beg['hip']-end['hip']).max()),7),supportFootError=round(float(abs(beg['other']-end['other']).max()),7))
    results['motion']=motion
    print('angles',motion['peakAngle'],motion['peakStep'],motion['peakAccel'],'peak moves mm',
          [motion[k]['peakMm']for k in label],'knee accel',motion['knee']['before']['accelPeak'],motion['knee']['after']['accelPeak'],
          'foot accel',motion['foot']['before']['accelPeak'],motion['foot']['after']['accelPeak'],flush=True)


def side_check(a,r,d,side,rule,opt):
    start=time.monotonic()
    z=dict(np.load(path('Measure',a.who)/f'legAstraReach{side}.npz'))
    counts=z['counts']
    dose=value(z['F'].astype(float),a.who,rule)
    rows=np.flatnonzero(dose>1.e-6)
    m,w=motion(a,r,rows)
    y,u,phi=transform(rule)(a,m,w,side)
    assert np.max(abs(dose[rows]-phi))<.0002
    air=np.flatnonzero(z['F'][:,0]>.99)
    high=np.flatnonzero((counts>0)&(z['F'][:,0]>.99)&(z['span']>300.))
    focus=np.isin(rows,high)
    planted=(z['F'][rows,0]<1.)
    print(a.who,side,'candidate',len(rows),'over1',int((phi>1).sum()),'gate<1',int(planted.sum()),flush=True)
    log=dict(who=a.who,side=side,active=len(rows),over1=int((phi>1).sum()),
             activeSourceRows=int((counts[rows]>0).sum()),all=int(counts.sum()),air=int(counts[air].sum()),
             totalHigh=int(counts[high].sum()),highFrames=len(high),rule=rule)
    track(a,r,side,rows,m,y,phi,log)
    if opt.quick: return log
    watch=Contact(a,side,whole=opt.full)
    direct,orig=watch.eval(m,w)
    final,bounds=watch.eval(y,u)
    original=counts[rows]
    delta=direct[:,0]-original
    post=counts.copy();post[rows]=final[:,0]
    missing=original!=direct[:,0]
    print('baseline discrepancy',int(abs(delta).sum()),'at',rows[missing][:10],'after',
          int(post.sum()),'air',int(counts[air].sum()),int(post[air].sum()),'high',int(post[high].sum()),
          'new rows',rows[(original==0)&(final[:,0]>0)][:10],flush=True)
    log.update(directDiscrepancy=int(abs(delta).sum()),missingRows=rows[missing].tolist(),
        afterAll=int(post.sum()),afterAir=int(post[air].sum()),afterHigh=int(post[high].sum()),
        remainingAir=air[post[air]>0].tolist(),highRemaining=high[post[high]>0].tolist(),
        grossNewRows=rows[(original==0)&(final[:,0]>0)].tolist(),
        moreRows=rows[final[:,0]>original].tolist(),beforeBounds=direct.sum(0).tolist(),afterBounds=final.sum(0).tolist())
    log['windows']=[]
    for lo,hi,j,n,dist in windows(d,side):
        sel=(rows>=lo)&(rows<=hi)
        phi0=phi[sel]
        log['windows'].append(dict(lo=lo,hi=hi,peak=j,motion=r.name(j),before=n,after=int(post[lo:hi+1].sum()),
            peakMm=round(float(dist),3),turn=round(float(phi0.max()),3)if len(phi0)else 0.))
    if opt.full:
        del watch
        folded=Contact(a,side,'fold')
        fbefore=folded.eval(m,w)[0][:,0]
        fafter=folded.eval(y,u)[0][:,0]
        log.update(hipBefore={str(j):int(k)for j,k in zip(rows,fbefore)if k},
                   hipAfter={str(j):int(k)for j,k in zip(rows,fafter)if k})
        print('same hip folds',int(fbefore.sum()),int(fafter.sum()),'new',rows[(fbefore==0)&(fafter>0)][:10],flush=True)
        del folded
        extra=Contact(a,side,'other',whole=True)
        for stage,(M,C)in [('before',(m,w)),('after',(y,u))]:
            subset={}
            for k in range(0,len(rows),4):
                sl=slice(k,k+4)
                q=extra.pose.pose(M[sl],C[sl])
                fr,span,iv=extra.report(q)
                if not len(fr):continue
                keys=extra.tags[iv[:,[0,2]]]
                leg=[side[0]+k for k in ('hip','thigh','knee','shin','ankle','toes')]
                regions=np.where(np.isin(keys[:,0],leg),keys[:,1],keys[:,0])
                for code in np.unique(regions):
                    ids=np.flatnonzero(regions==code)
                    store=subset.setdefault(str(code),np.zeros(len(rows),int))
                    np.add.at(store,k+fr[ids],1)
            log[stage+'Others']={key:{str(rows[t]):int(z[t])for t in np.flatnonzero(z)}for key,z in subset.items()if key!='trunk'}
            print(stage,'other elapsed',round(time.monotonic()-start,2),flush=True)
        print('other regions',str(log['beforeOthers'])[:155],str(log['afterOthers'])[:155],flush=True)
        low=mask(a,side)&(a.p[:,1]<.081)
        foot=Live(a,np.flatnonzero(low))
        minY=[]
        for M,C in [(m,w),(y,u)]:
            lowY=[]
            for k in range(0,len(rows),18):
                sl=slice(k,k+18)
                lowY.extend(foot.pose(M[sl],C[sl])[:,:,1].min(1)*1.e3)
            minY.append(float(np.min(lowY)))
        log['soleMinimum']=minY
        print('sole minimum mm',np.round(minY,2),flush=True)
    out=path(opt.out,a.who)
    log['seconds']=round(float(time.monotonic()-start),2)
    (out/f'legAstraReach{side}Check.json').write_text(json.dumps(log,indent=2))
    np.savez_compressed(out/f'legAstraReach{side}Check.npz',rows=rows,before=direct,after=final,
                        beforeSpan=orig,afterSpan=bounds,angle=phi)
    print('elapsed',log['seconds'],'s',flush=True)
    return log


def run(opt,rule):
    out=path(opt.out)
    (out/'legAstraReachRule.json').write_text(json.dumps(rule,indent=2))
    for who in opt.who:
        a=ready(who,SOURCE)
        r=Reader(a,BANK);d=read(who)
        results={}
        for side in opt.side:results[side]=side_check(a,r,d,side,rule,opt)
        if opt.pictures:
            with np.load(W/'metrics'/f'{who}-{SCAN}.npz')as z:
                test=(z['rows']>=29487)&(z['rows']<=29566)&(z['span']>135.)&(z['parts'][z['pair']]=='Rhip').all(1)
                if test.any():
                    for key in ('rows','span','iv'):d[key]=np.concatenate([d[key],z[key][test]])
                    d['side']=np.r_[d['side'],np.full(test.sum(),'R')]
            opts=NS(out=opt.out,rows=opt.pictures,size=opt.size,aa=opt.aa,name='Compare')
            views.pages(a,r,d,opts,method=transform(rule))
        del a,r,d
        gc.collect()

def parser():
    p=argparse.ArgumentParser()
    p.add_argument('--who',nargs='+',choices=list(TAG),default=list(TAG))
    p.add_argument('--side',nargs='+',choices=SIDES,default=['Right','Left'])
    p.add_argument('--out',default='Check')
    p.add_argument('--fit',default='Kernel')
    p.add_argument('--index',type=int,default=8)
    p.add_argument('--full',action='store_true')
    p.add_argument('--quick',action='store_true')
    p.add_argument('--pictures',type=int,nargs='+')
    p.add_argument('--size',type=int,default=243)
    p.add_argument('--aa',type=int,default=2)
    p.add_argument('--strength',type=float)
    p.add_argument('--limit',type=float)
    p.add_argument('--lateral',type=float)
    p.add_argument('--guard',type=float,nargs=2)
    p.add_argument('--ease',type=float,nargs=2)
    return p

if __name__=='__main__':
    opt=parser().parse_args()
    rule=read_rule(opt.fit,opt.index)
    for name in ['strength','limit','lateral','guard','ease']:
        if getattr(opt,name)is not None:rule[name]=getattr(opt,name)
    run(opt,rule)
