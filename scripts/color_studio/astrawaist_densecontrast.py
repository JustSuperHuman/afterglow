"""Compare row membership, not just totals, for a paired motion audit."""
from astrawaist_denseclock import *

torch.set_num_threads(2)
set_num_threads(2)

def contrasts(tag,kind,who):
    def compact(d):
        out={}
        if 'rows' in d:
            use=(d['bound']<=75.)&(d['spread']<10.)
            for key in np.unique(d['rows'][use]):
                hit=use&(d['rows']==key)
                out[int(key)]=(int(hit.sum()),round(float(d['bound'][hit].max()),2),
                               int(np.any(d['clipped'][hit])))
        return out
    def summary(d):
        return dict(contacts=compact(d),severity=d['stats'][:,:5].astype(int).sum(0).tolist(),
                    peak=round(float(d['motion'][:,0].max()) if len(d['motion']) else 0.,6))
    before=archive(path(who,tag,kind+'-old.npz'))
    after=archive(path(who,tag,kind+'-new.npz'))
    assert np.array_equal(before['which'],after['which'])
    print(tag,kind,'old',summary(before),flush=True)
    print(tag,kind,'new',summary(after),flush=True)
    for i,label in enumerate(['stretch','short','flip','flat','collapsed']):
        left=before['stats'][:,i]
        right=after['stats'][:,i]
        add=after['which'][(right>0.)&(left==0.)]
        gone=after['which'][(left>0.)&(right==0.)]
        print(label,len(add),'new',len(gone),'resolved','eg',add[:7].tolist(),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--who',default='ms-color')
    ap.add_argument('--kinds',nargs='+',default=['library'])
    o=ap.parse_args()
    for kind in o.kinds:contrasts(o.tag,kind,o.who)
