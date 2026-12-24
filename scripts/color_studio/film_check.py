"""Use exactly the motion frames sent through the two cameras to test local self-contact."""
from studio import *
from setlist import *
from surface_test import region
from collision import Surface,set_num_threads
from motion import helper_rotations,hinges
import sys,torch

def motions(a,names):
    paths=[]
    for k in names:
        if k.startswith('show'):
            for move in programs[a.who]:
                for r in [0,1]:
                    path=W/'perform'/k/a.who/(slug_for(move,r)+'.npz')
                    if path not in paths:paths.append(path)
        else:
            paths.extend(sorted((W/'perform'/k/a.who).glob('*.npz')))
    labels=[];parts=[];weights=[]
    for path in paths:
        clip=np.load(path)
        assert list(clip['names'])==list(a.joints)
        assert list(clip['shapes'])==a.names[:len(clip['shapes'])]
        m=clip['mat']
        labels.extend(f'{path.parent.parent.name}/{path.stem}/{i}' for i in range(len(m)))
        parts.append(m);weights.append(complete_weights(a,m,clip['w'],clip['shapes']))
    return labels,np.concatenate(parts),np.concatenate(weights)

def run(a,names,parts=('Elbow','Knee'),include=False):
    labels,m,w=motions(a,names)
    if include:
        vm,vlabs=a.load_capture(True)
        study=hinges(a,np.arange(159))
        em=helper_rotations(a,np.concatenate([study,vm]),a.profile)
        m=np.concatenate([m,em]);w=np.concatenate([w,np.stack([a.weights(t) for t in em])])
        labels.extend('test/hinge/'+str(i)for i in range(len(study)))
        labels.extend('test/holdout/'+str(i)for i in range(len(vlabs)))
    stats={}
    for part in parts:
        for side in ([''] if part in ['Hip','Waist'] else SIDES):
            ids,f=region(a,part,1 if side!='Right' else -1)
            surf=Surface(a.p[ids],f)
            skinpart=Skin(a,ids,normals=False)
            vec=[]
            for i in range(0,len(m),64):
                q=skinpart.evaluate(m[i:i+64],w[i:i+64],False)[0]
                vec.extend(surf.count(to_np(q)))
            hits={k:int(v) for k,v in zip(labels,vec)if v}
            stats[side+part]=dict(total=len(vec),hits=hits)
            groups={k.rsplit('/',1)[0] for k in hits}
            print(a.who,side+part,len(vec),'hits',len(hits),sum(vec),
                 {g:sum(k.rsplit('/',1)[0]==g for k in hits) for g in sorted(groups)},
                 'worst',labels[int(np.argmax(vec))],max(vec),flush=True)
    (W/'metrics'/f'{a.who}-{a.tag}-film-{parts[0]}.json').write_text(json.dumps(stats,indent=2))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--names',nargs='+',default=['show120','latest96'])
    p.add_argument('--groups',nargs='+',default=['Elbow','Knee'])
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--test',action='store_true')
    opts=p.parse_args()
    torch.set_num_threads(5)
    set_num_threads(13)
    for who in ([opts.who] if opts.who else PAIR):
        run(Model(who,opts.tag),opts.names,opts.groups,opts.test)
