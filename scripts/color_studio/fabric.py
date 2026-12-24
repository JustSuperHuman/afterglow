"""Fair the moving cloth around the seat and front seam under hip flexion."""
from seams import *
from microdif import correction
from contour import refine

def make(opt):
    torch.set_num_threads(5);set_num_threads(5)
    for who in opt.who:
        a,folder=start(who,opt.src,opt.dest)
        m,w,l=bank(a,opt.bank)
        M=a.canonical(m,'Hips').astype('f')
        p,examples=seat(a,opt.span,opt.study)
        keep=np.flatnonzero(p.mask>1.e-5)
        # Increase the representation of compact poses without discarding the
        # straight-leg and single-step cases that constrain the same seam.
        F=w[:,p.cols].astype(float)
        choose=np.unique(np.r_[np.arange(0,len(m),opt.skip),list(examples)])
        with threadpool_limits(limits=1,user_api='blas'):
            d=correction(a,p,M[choose],w[choose],keep,opt.width,opt.amount,opt.ridge)
            if opt.contour:d=refine(a,p,keep,M,w,d,steps=opt.steps)
            K=np.unique(np.r_[diverse(F,164),list(examples)[::4]])
            N=normal(a,p.ix,p.faces,M[K],w[K],F[K],d)
        used=(abs(d).max((0,2))>.00012)|(abs(N).max((0,2))>.00012)
        data=dict(ix=p.ix[used],rawIndex=a.first[p.ix[used]],names=p.names,p=d[:,used]*.001,n=N[:,used])
        file=folder/(opt.dest+'-'+p.id+'.npz')
        np.savez(file,**data);apply_patch(a,file)
        new=review_seat(a,p,M,w,l)
        print('sites',len(keep),'peak',np.max(abs(d)),np.max(abs(N)),flush=True)
        (W/'metrics'/f'{a.who}-{opt.dest}-seams.json').write_text(json.dumps(dict(after=new)))
        del a
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src');p.add_argument('dest')
    p.add_argument('--study',default='skinfine1')
    p.add_argument('--bank',default='palm2')
    p.add_argument('--span',type=float,default=11.)
    p.add_argument('--who',nargs='+',default=PAIR)
    p.add_argument('--skip',type=int,default=4)
    p.add_argument('--width',type=float,default=6.)
    p.add_argument('--amount',type=float,default=.78)
    p.add_argument('--ridge',type=float,default=.00042)
    p.add_argument('--contour',action='store_true')
    p.add_argument('--steps',type=int,default=64)
    make(p.parse_args())
