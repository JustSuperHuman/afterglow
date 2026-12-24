"""Move a named correction between geometrically different versions of one mesh.

Never reuse lexicographically sorted weld indices after editing the neutral
pose. The stable coordinate system here is the raw, split GLB vertex stream.
"""
from studio import *
import argparse,shutil
from fit import pathof

def mapping(a,b):
    assert a.names==b.names and a.joints==b.joints
    assert a.P.shape==b.P.shape and np.array_equal(a.F,b.F)
    assert np.array_equal(a.J,b.J)
    weight_err=np.abs(a.W-b.W).max()
    print(a.who,'weight precision',weight_err,flush=True)
    assert weight_err<1.e-6
    keys=b.welded[a.first]
    assert len(keys)==len(b.first)
    assert np.array_equal(np.sort(keys),np.arange(len(keys)))
    assert np.array_equal(keys[a.welded],b.welded)
    change=np.linalg.norm(b.p[keys]-a.p,axis=1)
    assert np.max(change)<.025
    print(a.who,'reindexed',int((keys!=np.arange(len(keys))).sum()),'welded sites. Neutral change mm',round(float(change.max()*1000),4),flush=True)
    return keys

def transfer(a,b,src,dst,globs):
    source=pathof(src,a)
    dest=pathof(dst,b);dest.mkdir(parents=True,exist_ok=True)
    assert (source/'base.txt').read_text().strip()==a.tag
    if (dest/'base.txt').is_file():assert (dest/'base.txt').read_text().strip()==b.tag
    else:(dest/'base.txt').write_text(b.tag)
    remap=mapping(a,b)
    for pat in globs:
        for path in sorted(source.glob(pat+'.npz')):
            data=dict(np.load(path))
            assert 'baseP' not in data,'Transfer rest-pose edits separately'
            x=data['ix']
            if 'rawIndex' in data:assert np.array_equal(a.first[x],data['rawIndex'])
            data['ix']=remap[x]
            data['rawIndex']=b.first[remap[x]]
            assert np.array_equal(data['rawIndex'],a.first[x])
            np.savez(dest/path.name,**data)
            print(path.name,len(x),flush=True)
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('src')
    arg.add_argument('dst')
    arg.add_argument('patterns',nargs='+')
    arg.add_argument('--base',default='dress1')
    opt=arg.parse_args()
    for who in PAIR:
        a=Model(who,(W/'work'/opt.src/who/'base.txt').read_text().strip())
        b=Model(who,opt.base)
        transfer(a,b,opt.src,opt.dst,opt.patterns)
        del a,b
