"""Fit a smooth low-dimensional pose map for elevated, flexed thighs."""
from legAstraReachFit import *
from scipy.optimize import minimize


def lift(F):
    return F[:,0]*smooth((F[:,3]-.16)/.23)*smooth((F[:,2]-.22)/.20)


def basis(x):
    u=np.maximum(0.,1.-x)
    return u**3*(1.+3.*x)


def project(F,who,config):
    val=F[:,config['terms']]
    centers=np.asarray(config['center'])
    metric=np.asarray(config['metric'])
    squared=(((val[:,None]-centers)*metric)**2).sum(2)
    return lift(F)*(basis(squared)@config[who])


def solve(records,terms,refs,opt):
    centers=[]
    for side,row in refs:
        mats=[F[row,terms] for who,u,F,T,d in records if side==u]
        centers.append(np.mean(mats,axis=0))
    center=np.array(centers)
    scale=np.array([{1:2.,2:2.65,3:2.3,7:.016,8:2.,9:4.2,14:2.7,15:3.4,
                     16:2.7,19:2.1,22:2.3,23:2.6}[k]for k in terms])
    segments=[]
    for who,side,F,T,d in records:
        gate=lift(F)
        active=np.flatnonzero(gate>0.)
        sel=np.unique((active[:,None]+np.arange(-2,3)).clip(0,len(F)-1))
        A=F[sel][:,terms]
        mask=(T[sel]>0.)&(F[sel,2]>.37)
        weight=np.where(mask,1.,0.)
        if opt.proximal:weight*=smooth((d['span'][sel]-205.)/145.)
        segments.append((A,gate[sel],T[sel],weight,np.full(len(sel),int(who=='ms-color'))))
    X,G,T,L,actor=[np.concatenate(y)for y in zip(*segments)]
    M=len(refs);D=len(terms)
    peaks=np.array([r for _,r in refs])
    amp=np.empty((2,M))
    for i,who in enumerate(actors):
        amp[i]=[max(3.,max(T0[row]for a,s,F,T0,d in records if a==who and side==s))for side,row in refs]
    x0=np.r_[np.zeros(M*D+D),amp.ravel()*.05]
    def unpack(x):
        ctr=center+x[:M*D].reshape(M,D)/scale
        med=scale*np.exp(x[M*D:M*D+D])
        gain=x[-2*M:].reshape(2,M)*20.
        return ctr,med,gain
    def evaluate(x,gout=False):
        c,m,b=unpack(x)
        delta=X[:,None]-c[None]
        d2=(delta*m)**2
        v=d2.sum(-1)
        t=basis(v)
        a=G*(t*b[actor]).sum(1)
        if gout:return a
        moving=np.diff(a)
        jerk=np.diff(moving)
        floor=np.minimum(a-T-opt.margin,0.)*L
        cap=np.maximum(a-opt.cap,0.)
        steep=np.maximum(abs(moving)-opt.step,0.)*np.sign(moving)
        mask=np.where(T>0.,.65,1.)
        def sq(y):return np.dot(y.ravel(),y.ravel())
        e=sq(a*mask)+sq(moving*opt.velocity)+sq(jerk*opt.acceleration)
        e+=sq(floor*opt.penalty)+sq(cap*18.)+sq(steep*13.)
        shift=x[:M*D]
        pen=x[M*D:M*D+D]
        e+=sq(shift*29.)+sq(pen*13.)+sq((b[0]-b[1])*1.6)
        grad=a*mask**2 + floor*L*opt.penalty**2+cap*324.
        velocity=moving*opt.velocity**2+steep*169.
        velocity[1:]+=jerk*opt.acceleration**2
        velocity[:-1]-=jerk*opt.acceleration**2
        grad[1:]+=velocity
        grad[:-1]-=velocity
        gain=np.vstack([((grad*G*(actor==j))[:,None]*t).sum(0)for j in range(2)])
        gain[0]+=(b[0]-b[1])*1.6**2
        gain[1]-=(b[0]-b[1])*1.6**2
        ds=-12.*v*np.maximum(0.,1.-v)**2*b[actor]*(G*grad)[:,None]
        gcenter=(-2.*np.einsum('nk,nkd->kd',ds,delta)*m**2/scale).ravel()+shift*29.**2
        gmetric=2.*np.einsum('nk,nkd->d',ds,d2)+pen*13.**2
        return e,2.*np.r_[gcenter,gmetric,gain.ravel()*20.]
    bounds=[(-opt.move,opt.move)]*(M*D)+[(-.73,.81)]*D+[(0.,1.5)]*(M*2)
    result=minimize(evaluate,x0,jac=True,method='L-BFGS-B',bounds=bounds,
                    options={'maxiter':opt.iters,'maxcor':18,'ftol':1.e-10})
    xc,met,gains=unpack(result.x)
    a=evaluate(result.x,True)
    info=dict(terms=terms,center=xc.round(5).tolist(),metric=met.round(5).tolist(),
              **{w:gains[j].round(4).tolist()for j,w in enumerate(actors)})
    gap=(T-a)[L>.5]
    print('fit',terms,M,'cost',round(result.fun,1),'peak',a.max().round(2),
          'step',abs(np.diff(a)).max().round(2),'accel',abs(np.diff(a,n=2)).max().round(2),
          'under',int((gap>0.).sum()),gap.max().round(2),'active',int((a>.01).sum()),
          'over1',int((a>1.).sum()),'sum',round(float(a.sum())),flush=True)
    return info


def inspect(records,conf):
    for who,side,F,T,d in records:
        a=project(F,who,conf)
        sig=np.flatnonzero((a>1.)|(T>0.))
        print(who,side,'touched',int((a>1.e-7).sum()),'peak',a.max().round(2),'step',abs(np.diff(a)).max().round(2),
          'accel',abs(np.diff(a,n=2)).max().round(2))
        for k in np.split(sig,np.flatnonzero(np.diff(sig)>3)+1):
            if not len(k):continue
            print(k[0],k[-1],'need',T[k].max().round(2),'peak',a[k].max().round(2),
                'worstGap',round(float((a[k]-T[k]).min()),2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='Kernel')
    p.add_argument('--cap',type=float,default=25.)
    p.add_argument('--step',type=float,default=5.)
    p.add_argument('--velocity',type=float,default=2.5)
    p.add_argument('--acceleration',type=float,default=6.)
    p.add_argument('--penalty',type=float,default=40.)
    p.add_argument('--margin',type=float,default=.8)
    p.add_argument('--move',type=float,default=.31)
    p.add_argument('--iters',type=int,default=260)
    p.add_argument('--detail',type=int,default=1)
    p.add_argument('--proximal',action='store_true')
    opt=p.parse_args()
    records=list(data())
    sets=[('Right',62522),('Right',61052),('Left',61021)]
    tests=[sets,sets+[('Right',62548)],sets+[('Right',62548),('Left',62910)]]
    dims=[[1,2,14],[1,2,14,15],[1,2,14,22],[1,14,15,22],[2,14,15,22],[9,14,15,22],[1,2,9,14,15,22]]
    fits=[]
    for refs in tests:
        for q in dims:fits.append(solve(records,q,refs,opt))
    dst=base/('legAstraReach'+opt.out)
    dst.mkdir(exist_ok=True)
    (dst/'legAstraReachRules.json').write_text(json.dumps(fits,indent=2))
    if opt.detail>=0:inspect(records,fits[opt.detail])
