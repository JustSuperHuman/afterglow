"""Restore a trusted end range and repair isolated contacts in a pose bank.
The same bend responses remain active in the DCC, browser, and native viewer.
"""
from crowded_elbow import *
from light_direction import take_data
from fit import apply_patch
from pathlib import Path

def anchor(a,folder,source,degrees,name):
    b=ready(a.who,source)
    assert a.joints==b.joints and np.array_equal(a.first,b.first)
    ids=np.arange(len(a.p))
    for s in SIDES:
        keys=['Bend'+s+'Elbow'+str(k)for k in degrees]
        def diff(role):
            return b.morphs(role)[[b.names.index(k)for k in keys]]-a.morphs(role)[[a.names.index(k)for k in keys]]
        v,n=diff('POSITION'),diff('NORMAL')
        ix=np.flatnonzero((np.abs(v).max((0,2))>2.e-8)|(np.abs(n).max((0,2))>.000019))
        dst=folder/(name+'-anchor-'+s+'.npz')
        np.savez_compressed(dst,ix=ix,rawIndex=a.first[ix],names=keys,p=v[:,ix],n=n[:,ix])
        print('restored',s,keys,len(ix),'vertices',np.round(np.linalg.norm(v*1000,axis=2).max(1),3),flush=True)
        apply_patch(a,dst)
    del b;gc.collect()

def run(o):
    a,folder=start(o.who,o.src,o.dest)
    if o.restore:anchor(a,folder,o.restore,o.angle,o.dest)
    films,weights,_=take_data(a,o.slate)
    m=[films];w=[weights];rates=[np.full(len(films),o.preserve)]
    focus={s:[] for s in SIDES}
    for name in o.bank:
        r={s:[]for s in SIDES}
        for src in o.watch:
            path=W/'metrics'/f'{a.who}-{src}-{name}-study-Elbow-Left-1.json'
            if not path.exists():continue
            data=json.loads(path.read_text())['areas']
            for s in SIDES:
                cases=data.get(s+'Elbow',dict(contacts={}))['contacts']
                r[s].extend(v['row']for v in cases.values())
        M,X,labels=bank(a,name)
        ids=np.unique(np.asarray(sum(r.values(),[]),int))
        neighbours=(ids[:,None]+np.arange(-3,4)[None,:]).clip(0,len(M)-1).ravel()
        use=np.arange(len(M))if len(M)<8000 else np.unique(np.r_[np.arange(0,len(M),o.stride),neighbours])
        offset=sum(map(len,m))
        for s in SIDES:
            rows=np.unique(np.asarray(r[s],int))
            focus[s].extend(offset+np.searchsorted(use,rows))
        m.append(M[use]);w.append(X[use])
        rates.append(np.full(len(use),o.other if len(M)<8000 else 1.))
        del M,X,labels
    M=np.concatenate(m,0);X=np.concatenate(w,0)
    o.pose_weights=np.concatenate(rates,0)
    del m,w;gc.collect()
    for s in SIDES:
        p=Patch(a,'Elbow',s)
        p.mask*=step((abs(p.p[:,0])-295.)/55.)
        bx,tri=region(a,'Elbow',1 if s=='Left' else -1)
        surf=Surface(a.p[bx],tri)
        order=np.searchsorted(p.ix,bx);assert np.array_equal(p.ix[order],bx)
        rows=np.unique(np.asarray(focus[s],int))
        F=X[:,p.cols]
        if not len(rows):continue
        test=np.unique(np.r_[rows,np.arange(0,len(films),7),diverse(F,135)])
        sel=rows
        name=o.dest
        for j in range(o.steps+1):
            c=hits(a,p,M,X,sel,surf,order)
            live=np.flatnonzero(c)
            print(s,'pass',j,'cases',len(live),'edges',c.sum(),'poses',live[:18].tolist(),flush=True)
            if not len(live):
                if j==0:
                    sel=test
                    continue
                break
            if j==o.steps:break
            o.dest=name+f'-{j:02}'
            patches=constraints(F,live,c,o.count)
            stage_patch(a,p,M,X,patches,o,folder)
            sel=test
        o.dest=name

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who',choices=PAIR);p.add_argument('src');p.add_argument('dest')
    p.add_argument('--restore');p.add_argument('--angle',type=int,nargs='+',default=[158])
    p.add_argument('--slate',default='staged34')
    p.add_argument('--watch',nargs='+',required=True)
    p.add_argument('--bank',nargs='+',default=['set67','sweep38'])
    for k,v in dict(stride=7,count=42,steps=4,rounds=7,iters=516,margin=.24,maxshift=4.5,bound=410.,
                     stretch=63.,bend=1150.,ridge=.0028,tol=.00035,preserve=94.,other=3.1).items():
        p.add_argument('--'+k,type=type(v),default=v)
    torch.set_num_threads(3);set_num_threads(3)
    with threadpool_limits(limits=1,user_api='blas'):run(p.parse_args())

