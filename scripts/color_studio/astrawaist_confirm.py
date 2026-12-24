"""Transfer and confirm the isolated side correction on the combined base."""
import argparse
import gc
import json

import numpy as np
import torch
from bend_view import ready
from collision import set_num_threads
from fit import apply_patch
from material_transfer import combine
from studio import PAIR,W
from astrawaist_verify import hands


def check(who,opt):
    tag=opt.tag
    parent=opt.base
    test=tag+'Transfer'
    patch=tag+'-Side'
    file=W/'work'/tag/who/(patch+'.npz')
    if not opt.skip_transfer:
        combine(who,parent,test,[tag+':'+patch],False)
        gc.collect()
        with np.load(file)as f,np.load(W/'work'/test/who/file.name)as h:
            assert all(np.array_equal(f[k],h[k])for k in f.files)
    a=ready(who,parent)
    with np.load(file)as f:
        names=f['names'].tolist()
        assert all(('Waist'in k or 'Hip'in k) and not k.endswith('Hip30')for k in names)
        neutral=a.weights(a.bind()[0])[[a.names.index(k)for k in names]]
        peak=float(np.linalg.norm((neutral@f['p'].reshape(len(names),-1)).reshape(-1,3),axis=1).max())
        mode='static + moving' if 'baseP'in f else 'moving'
        print(who,mode,'neutral dynamic mm',peak*1000.,flush=True)
    apply_patch(a,file)
    if not opt.no_hands:
        report=hands(a,'staged19')
        (W/'metrics'/f'{tag}-{who}-hands.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('base');p.add_argument('tag')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--skip-transfer',action='store_true')
    p.add_argument('--no-hands',action='store_true')
    p.add_argument('--threads',type=int,default=2)
    opt=p.parse_args()
    assert opt.tag.startswith('waistAstra')
    torch.set_num_threads(opt.threads);set_num_threads(opt.threads)
    for who in ([opt.who]if opt.who else PAIR):
        check(who,opt)
        gc.collect()
