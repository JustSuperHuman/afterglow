"""Assemble the calibrated helper profile and solve compatible corrective fields."""
import argparse,time
import torch
from fit import Solver,Patch,prepare,pathof,apply_patch,write
from studio import PAIR,SIDES,W
# Representative motion coverage, optimization steps, intersection refinements.
plan={
    'Elbow':(483,670,5),'Knee':(417,553,4),
    'Waist':(191,410,5),'Shoulder':(397,618,13),'Pelvis':(353,623,13),
    'Ankle':(157,331,4),'Toes':(155,353,4),'Wrist':(194,355,3),'Digits':(243,532,14)
}
def build(who,tag,bases=None,keep=False,refresh=None):
    start=time.monotonic()
    a=prepare(who)
    folder=pathof(tag,a)
    folder.mkdir(exist_ok=True,parents=True)
    for group,(n,iters,rounds) in plan.items():
        for side in (('',) if group in ('Waist','Pelvis') else SIDES):
            name=side+group
            dest=folder/(name+'.npz')
            if keep and dest.exists():
                print('existing',name,flush=True)
            elif bases and refresh is not None and group not in refresh and name not in refresh:
                import shutil
                source=next(pathof(other,a)/dest.name for other in bases if (pathof(other,a)/dest.name).is_file())
                shutil.copy2(source,dest)
                print('reuse',name,source,flush=True)
            else:
                patch=Patch(a,group,side)
                solver=Solver(a,patch,patch.selection(a,limit=n))
                solver.save(folder,iters,rounds)
                del solver
                torch.cuda.empty_cache()
                print('elapsed',round(time.monotonic()-start,1),'sec peak GB',round(torch.cuda.max_memory_allocated()/1.e9,2),flush=True)
            apply_patch(a,dest)
    write(a,tag)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('tag')
    cli.add_argument('--who',choices=PAIR)
    cli.add_argument('--resume',action='store_true')
    cli.add_argument('--base',nargs='+')
    cli.add_argument('--refresh',nargs='*')
    args=cli.parse_args()
    for who in ([args.who] if args.who else PAIR):
        build(who,args.tag,args.base,args.resume,args.refresh)
