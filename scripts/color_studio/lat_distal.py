"""Unload the lateral fibres when the upper arm approaches the ribs.
Keep the neutral shoulder and redistribute the broad movement over the
same 20 directional controls per side. No state or action names at playback.
"""
from thorax_fit import *
from sleeve import frames
from film_check import motions

def run(opt):
    torch.set_num_threads(4)
    a,folder=start(PAIR[0],opt.src,opt.dest)
    patch=W/'work'/opt.layer/a.who/(opt.layer+'-Scapular.npz')
    d=dict(np.load(patch))
    ids=a.welded[d['rawIndex']]
    assert np.array_equal(d['ix'],ids) and np.array_equal(a.first[ids],d['rawIndex'])
    X,Y,Z=(1000.*a.p[ids]).T
    U=abs(X+3.8)
    T=1000.*a.hh-Y
    coverage=step((U-49.)/68.)*band(T,25.,93.,268.,339.)*band(Z,-237.,-165.,-23.,20.)
    m,w,l=bank(a,opt.bank)
    L,M,C=motions(a,['stage120'])
    cut=len(w)
    w=np.concatenate((w,C));m=np.concatenate((m,M))
    columns=[a.names.index(k)for k in d['names']]
    F=np.column_stack((np.ones(len(w)),w[:,columns])).astype('d')
    for side,sign in zip(SIDES,[1.,-1.]):
        allrows=json.loads((W/'metrics'/f'{a.who}-{opt.contacts}-{opt.bank}-{side}Shoulder-depth1.json').read_text())
        rows=np.asarray([int(j) for j,x in allrows.items() if x['span']>111.],int)
        b=frames(a,side,m)
        # Form a soft risk band from the distance of the arm axis to a
        # short row of sites in the posterior thorax. Blend through the
        # whole arm arc to avoid changes in volume around the threshold.
        clearance=np.full(len(w),1000.)
        for place in [(135,-159,-107),(149,-194,-104),(139,-245,-91),(166,-131,-76)]:
            q=np.asarray(place)-b['A']
            j=np.clip((q*b['D']).sum(-1),62.,294.)
            r=np.linalg.norm(q-j[:,None]*b['D'],axis=-1)
            clearance=np.minimum(r,clearance)
        risk=step((opt.fade-clearance)/(opt.fade-54.))
        risk[rows]=1.
        strength=1.+risk*2.4
        strength[cut:]*=opt.film
        strength[rows]=opt.load
        cols=np.flatnonzero([side in k for k in d['names']])
        Z=F[:,cols+1]
        # Project the requested attenuation into the existing basis.
        fit=Z.T*strength
        R=fit@Z+np.eye(len(cols))*opt.ridge*len(m)
        K=np.linalg.solve(R,fit@(F*risk[:,None]))
        gain=(np.sign(X+3.8)==sign)*coverage*opt.factor
        print(side,'proximity mm',np.percentile(clearance[rows],[0,50,100]).round(2),'area',np.count_nonzero(gain),'activation',np.percentile((Z@K)[rows,0],[0,50,100]).round(3),flush=True)
        for field,base in [('p','baseP'),('n','baseN')]:
            stacked=np.concatenate((d[base][None],d[field]),axis=0).reshape(F.shape[1],-1)
            shift=(K@stacked).reshape(len(cols),len(ids),3)*gain[None,:,None]
            if field=='p':
                active=np.flatnonzero(gain>.7)
                trial=(Z@K)[:,0]
                print('projected value',np.round(np.percentile(trial,[0,2,50,98,100]),2),'key mm',np.round(1000*np.abs(shift).max(),3))
            d[field][cols]-=shift
    path=folder/(opt.dest+'-FreeLat.npz')
    np.savez(path,**d)
    apply_patch(a,path)
    for side in SIDES:
        from pressure import identify
        rows=json.loads((W/'metrics'/f'{a.who}-{opt.contacts}-{opt.bank}-{side}Shoulder-depth1.json').read_text())
        keys=np.array(sorted(map(int,rows)),int)
        info=identify(a,'Shoulder',side,m,w,keys,depth=False)
        print(side,'initial contacts remaining',len(info),sorted((k,v['count'])for k,v in info.items()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src');p.add_argument('dest')
    p.add_argument('--layer',default='scapula17')
    p.add_argument('--contacts',default='scapula17')
    p.add_argument('--bank',default='pathTrialJ')
    for k,v in [('film',3.1),('factor',1.03),('load',246.),('fade',154.),('ridge',.0023)]:
        p.add_argument('--'+k,type=float,default=v)
    with threadpool_limits(limits=1,user_api='blas'):run(p.parse_args())
