"""Final pose tests can expose new contacts. Resolve just these and their neighbours."""
from touch import *
from bend_view import ready
import shutil

def start(who,src,dst):
    a=ready(who,src)
    folder=pathof(dst,a)
    if (folder/'base.txt').is_file() or any(folder.glob('*.npz')):
        raise FileExistsError(f'Use a fresh trial name. Existing corrective set at {folder}')
    folder.mkdir(exist_ok=True,parents=True)
    if (W/src/(who+'.glb')).exists():
        (folder/'base.txt').write_text(src)
    else:
        old=pathof(src,a)
        for file in [*old.glob('*.npz'),old/'base.txt']:
            if file.is_file() and file.name!='grips.npz':shutil.copyfile(file,folder/file.name)
    return a,folder

def run(opt):
    set_num_threads(12)
    for who in ([opt.who]if opt.who else PAIR):
        a,folder=start(who,opt.src,opt.dest)
        cuts=enrich(a,opt.src)
        if opt.movie:
            for movie in opt.movie:
                j=cuts[-1]
                _,m,w=motions(a,[movie])
                a.m=np.concatenate((a.m[:j],m,a.m[j:]))
                a.coefs=np.concatenate((a.coefs[:j],w,a.coefs[j:]))
                cuts=(*cuts[:2],j+len(m))
        initial=time.monotonic()
        for group in opt.groups:
            if opt.main and group=='Elbow' and who==PAIR[1]:continue
            for side in ([opt.side] if opt.side else SIDES):
                p=Patch(a,group,side)
                select=cases(a,p,cuts)
                if not len(select):
                    print('clean',who,p.id,flush=True);continue
                center=abs(a.elbow if group=='Elbow' else a.knee)*1000.
                d=abs(abs(p.p[:,0 if group=='Elbow' else 1])-center)
                p.mask*=step(((176. if group=='Elbow' else 253.)-d)/21.)
                fit=Touch(a,p,select,opt)
                extra=folder/'extra'
                extra.mkdir(exist_ok=True)
                file=fit.save(extra,opt.iters,opt.rounds)
                apply_patch(a,file)
                shutil.copyfile(file,folder/(opt.dest+'-'+file.name))
                del fit
                torch.cuda.empty_cache()
                print(who,p.id,'elapsed',round(time.monotonic()-initial,1),flush=True)
        if opt.export:write(a,opt.dest)
        del a
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('dest')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--groups',nargs='+',default=['Elbow','Knee'])
    p.add_argument('--side',choices=SIDES)
    p.add_argument('--iters',type=int,default=86)
    p.add_argument('--rounds',type=int,default=11)
    p.add_argument('--stiffness',type=float,default=1.55)
    p.add_argument('--margin',type=float,default=1.41)
    p.add_argument('--movie',nargs='+')
    p.add_argument('--export',action='store_true')
    p.add_argument('--main',action='store_true')
    run(p.parse_args())
