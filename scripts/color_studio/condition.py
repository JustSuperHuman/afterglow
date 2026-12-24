"""Prepare captured poses for surface verification with a new hand response."""
from opposition import *
from palms import clusters
from hands import sheet

def run(opt):
    set_num_threads(6);torch.set_num_threads(3)
    path=W/'perform'/'battery'/opt.output
    path.mkdir(parents=True,exist_ok=True)
    for who in opt.who:
        a=ready(who,opt.tag)
        m,w,l=bank(a,opt.src)
        dst=path/(who+'-long.npz')
        if dst.exists():raise ValueError('choose a new pose bank')
        B=np.load(W/'work'/opt.rule/(who+'-thumb.npy'))
        selected=[]
        for held,stem in [(True,'test/holdout/'),(False,'secondary/capture/')]:
            rows=np.flatnonzero([s.startswith(stem)for s in l])
            raw,_=a.load_capture(held)
            assert len(raw)==len(rows)
            prev=m[rows].astype(float)
            updated=prev.copy()
            for side in SIDES:
                v=inputs(a,raw,side)
                direct=adjusted(v,B,a.profile['Grip'][0])
                articulate(a,updated,side,direct)
                ids=joint_ids(a,side)
                old=inputs(a,prev,side)
                assert abs(old[:,:4]-direct[:,:4]).max()<.0003
                d=np.linalg.norm(position(prev[:,ids],a.jp[ids])-position(updated[:,ids],a.jp[ids]),axis=-1)*1000
                print(who,side,held,'joint shift mm',np.percentile(d[:,4].max(1),[50,95,100]).round(3),flush=True)
                if opt.views and held:
                    sel=np.array([3127,2991,3214,3155])-rows[0]
                    sheet(a,[('input',prev[sel]),('adjusted',updated[sel])],opt.output+'-'+side,side)
            selected.extend(rows)
            m[rows]=updated.astype('f')
            w[rows]=coefficients(a,updated,7).astype('f')
        np.savez(dst,joints=a.joints,keys=a.names,labels=l,mat=m,w=w)
        if opt.audit:
            for side in SIDES:
                tab=clusters(a,side,m,w,l,np.array(selected))
                (W/'metrics'/f'{who}-{opt.output}-{side}-palms.json').write_text(json.dumps(tab))
        del a

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('rule');p.add_argument('output')
    p.add_argument('--src',default='palm2')
    p.add_argument('--who',nargs='+',default=PAIR)
    p.add_argument('--views',action='store_true')
    p.add_argument('--audit',action='store_true')
    run(p.parse_args())

