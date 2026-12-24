"""Pinch verification against the complete hand and wrist surface."""
from opposition import *
from finger_contact import pads,fit_pads
from palms import clusters
from hands import sheet

def check(opt):
    torch.set_num_threads(3);set_num_threads(6)
    folder=W/'work'/opt.label;folder.mkdir(parents=True,exist_ok=True)
    for who in opt.who:
        a=ready(who,opt.tag)
        m,w,raw,rows=training(a)
        _,_,labels=bank(a,'palm2')
        report={}
        for side in SIDES:
            profile=fit_pads(a,side)
            result=inputs(a,m,side)
            tab=json.loads((W/'metrics'/f'{who}-{opt.tag}-{side}-palms.json').read_text())
            known=np.flatnonzero(np.isin(rows,[int(i)for i,t in tab.items()if 'Index-Thumb'in t['groups']]))
            report[side+'Pad']=profile
            for slack in opt.margins:
                adjusted,original,final=pads(result,profile,slack=slack,stretch=opt.aspect)
                diff=np.linalg.norm(adjusted-result,axis=-1).max((1,2))*114.591
                use=np.unique(np.r_[known,np.flatnonzero(diff>.001)])
                updated=articulate(a,m[use].copy(),side,adjusted[use])
                weights=coefficients(a,updated)
                print(who,side,slack,'prior',len(known),'active',int(sum(diff>.001)),'unseen',len(np.setdiff1d(known,use[diff[use]>.001])),
                     'estimated',np.percentile(original[known],[0,50,100]).round(2),
                     'degrees',np.percentile(diff[use],[50,95,100]).round(2),flush=True)
                check=clusters(a,side,updated,weights,[labels[i]for i in rows[use]],np.arange(len(use)))
                contacts={int(rows[use[i]]):v for i,v in check.items()}
                (W/'metrics'/f'{who}-{opt.label}-{side}-{slack:.2f}-pads.json').write_text(json.dumps(contacts))
                groups={int(rows[use[i]]):v['groups']['Index-Thumb']for i,v in check.items()if 'Index-Thumb' in v['groups']}
                print('index-thumb misses',groups,flush=True)
                if opt.views and side=='Right':
                    sample=[3127,2991,3214,3155]
                    ok=np.array([np.argmax(rows[use]==s) for s in sample])
                    sheet(a,[(str(slack),updated[ok])],f'{opt.label}-{slack:.2f}',side)
        (folder/f'{who}-pads.json').write_text(json.dumps(report))
        del a
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('label')
    p.add_argument('--margins',nargs='+',type=float,default=[.55])
    p.add_argument('--aspect',type=float,default=.77)
    p.add_argument('--who',nargs='+',default=PAIR)
    p.add_argument('--views',action='store_true')
    check(p.parse_args())
