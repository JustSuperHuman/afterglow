"""Collect independent patches after a follow-up pass, carrying forward checks
only for unchanged sides with byte-identical files."""
from astraleg_densereport import WORK,source
import argparse,hashlib,shutil,json


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def duplicate(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():
        assert digest(src)==digest(dst)
        return
    shutil.copyfile(src,dst)
    assert digest(src)==digest(dst)


def assemble(opt,who):
    root=source(WORK,opt.src,who)
    update=source(WORK,opt.update,who)
    out=source(WORK,opt.dest,who)
    modified=[]
    for orig in sorted(root.glob('*.npz')):
        name=orig.name
        src=update/name if (update/name).exists()else orig
        duplicate(src,out/name)
        if digest(src)!=digest(orig):modified.append(name)
    for side in ('Left','Right'):
        if any(side in name for name in modified):
            print('retest',who,side,[k for k in modified if side in k])
            continue
        for mode,location in [('Film',opt.film),('All',opt.scan)]:
            directory=source(WORK,location,who)
            files=list(directory.glob(f'legAstraDense{side}*{mode}.json'))
            assert len(files)==1
            proof=json.loads(files[0].read_text())
            assert proof['samples']==(840 if mode=='Film'else 66106)
            assert proof['countVerified']==0
            for previous in proof['patches'].values():
                assert digest(out/previous['file'])==previous['sha256']
            duplicate(files[0],source(WORK,opt.dest+'Proof'+mode,who)/files[0].name)
        for file in source(WORK,opt.proof,who).glob(f'legAstraDense{side}*Guard.json'):
            duplicate(file,source(WORK,opt.dest+'Proof',who)/file.name)
        print('same files and evidence',who,side)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('update')
    p.add_argument('dest')
    p.add_argument('--proof',default='Proof')
    p.add_argument('--film',default='ProofFilm')
    p.add_argument('--scan',default='Clock')
    args=p.parse_args()
    for who in ('mr-color','ms-color'):assemble(args,who)
