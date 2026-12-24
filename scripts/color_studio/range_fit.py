"""Search for missing combinations of deep flexion, upper roll and pronation.
Fit retained feature channels to the crossings, including all previously
unseen angles now promoted to a training stream. Keep a separate seed for QA.
"""
from elastic import *
from spectrum import independent

def mixbank(a,opt):
    t=opt.cap
    dst=W/'perform'/'battery'/t
    dst.mkdir(parents=True,exist_ok=True)
    path=dst/(a.who+'-long.npz')
    if path.is_file():return bank(a,t)
    m,w,labels=bank(a,opt.movie)
    series=[(11,129011,1.,False),(12,199033,1.045,True)]
    if getattr(opt,'edges',False):
        series=[(11,28197,1.,False),(12,70091,1.02,False),(11,70638,1.07,False)]
    for order,seed,wide,biased in series:
        vm,vw,n=independent(a,order,seed,wide,focus=biased,edges=seed in [70091,70638])
        m=np.concatenate((m,vm))
        w=np.concatenate((w,vw))
        labels+=[f'sobol{seed}/{s.split("/")[-1]}' for s in n]
    np.savez(path,joints=a.joints,keys=a.names,mat=m,w=w,labels=labels)
    print('sample count',len(m),flush=True)
    return m,w,labels

def run(opt):
    set_num_threads(9);torch.set_num_threads(3)
    for who in ([opt.who] if opt.who else PAIR):
        a,folder=start(who,opt.src,opt.dest)
        m,w,labels=mixbank(a,opt)
        opt.pose_weights=np.array([opt.guard if n.startswith((opt.movie+'/','latest96/','intermediate/')) else 1. for n in labels])
        for group in opt.groups:
            for side in opt.sides:
                p=Patch(a,group,side)
                ids,f=region(a,group,1 if side=='Left' else -1)
                surf=Surface(a.p[ids],f)
                t=time.monotonic()
                q=tests(a,None,m,w,ids)
                rows,iv=scan(q,surf,np.arange(len(m)))
                del q
                describe(who+' '+p.id,rows,labels)
                if not len(rows):continue
                order=np.unique(rows)
                if len(order)>opt.limit:
                    # Avoid redundant constraints from almost identical poses.
                    sets=np.bincount(rows,minlength=len(m))[order].astype(float)
                    imp=np.sqrt(sets/sets.max())
                    features=w[order][:,p.cols]
                    u=np.full(len(order),1.e10);chosen=[]
                    for k in range(opt.limit):
                        i=int(np.argmax(u*(.4+imp)))
                        chosen.append(i)
                        u=np.minimum(u,((features-features[i])**2).sum(1))
                        if u.max()<1.e-8:break
                    order=order[chosen]
                with threadpool_limits(limits=1,user_api='blas'):
                    stage_patch(a,p,m,w,order,opt,folder)
                print('elapsed',round(time.monotonic()-t,2),flush=True)
        del a,m,w
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('dest')
    p.add_argument('--movie',default='palm2')
    p.add_argument('--cap',default='broad1')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--sides',nargs='+',default=SIDES)
    p.add_argument('--groups',nargs='+',default=['Elbow','Knee'])
    p.add_argument('--edges',action='store_true')
    p.add_argument('--guard',type=float,default=8.)
    p.add_argument('--ridge',type=float,default=.011)
    p.add_argument('--limit',type=int,default=64)
    p.add_argument('--stretch',type=float,default=48.)
    p.add_argument('--bend',type=float,default=1030.)
    p.add_argument('--tol',type=float,default=.00072)
    p.add_argument('--margin',type=float,default=.46)
    p.add_argument('--iters',type=int,default=352)
    p.add_argument('--rounds',type=int,default=8)
    p.add_argument('--bound',type=float)
    p.add_argument('--maxshift',type=float,default=4.)
    run(p.parse_args())
