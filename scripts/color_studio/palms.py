"""Localize unresolved finger, wrist and palm contacts by dominant joint."""
from pressure import *
from hands import inputs,adjusted,articulate,sheet
from collections import Counter
from batched_response import coefficients
import re

def clusters(a,side,m,w,labels,selection,show=False):
    ids,f=whole(a,'Wrist',side)
    surf=Surface(a.p[ids],f)
    s=Skin(a,ids,normals=False)
    v=to_np(s.evaluate(m[:1],w[:1],False)[0])
    raw=a.first[ids]
    dominant=a.J[raw][np.arange(len(raw)),a.W[raw].argmax(1)]
    names=[j.replace(side+'Hand','').replace(side,'').replace('CC_Base_'+side[0]+'_','')or'Palm' for j in a.joints]
    cat=[re.sub(r'[0-9]','',n)for n in names]
    stored={};peaks={};units=Counter()
    for i in range(0,len(selection),20):
        z=selection[i:i+20]
        q=to_np(s.evaluate(m[z],w[z],False)[0])*1000.
        row,index=scan(q,surf,np.arange(len(z)))
        for k in np.unique(row):
            order=z[k];v=index[row==k]
            pairs=dominant[v[:,[0,2]]].astype(int)
            count=Counter('-'.join(sorted((cat[l],cat[r])))for l,r in pairs)
            stored[int(order)]=dict(label=labels[order],groups=dict(count))
            for key,n in count.items():
                units[key]+=1
                if key not in peaks or peaks[key][0]<n:peaks[key]=(n,int(order))
    summary=[(k,n,peaks[k][0],peaks[k][1])for k,n in units.most_common()]
    print(a.who,side,len(stored),'out of',len(selection),summary[:14],flush=True)
    if show and len(peaks):
        use=list(dict.fromkeys([peaks[k][1]for k,num in units.most_common()]))[:5]
        sheet(a,[('current',m[use])],'strain_'+side,side)
    return stored

def run(opt):
    torch.set_num_threads(3);set_num_threads(6)
    for who in opt.who:
        a=ready(who,opt.tag)
        m,w,labels=bank(a,opt.cap)
        for side in SIDES:
            if opt.live:
                rows=np.flatnonzero([s.startswith(('test/holdout/','secondary/capture/'))for s in labels])
            elif opt.full:
                rows=np.flatnonzero([s.startswith(('palm2/','test/holdout/','secondary/capture/'))for s in labels])
            else:
                V=json.loads((W/'metrics'/f'{who}-{opt.study or opt.tag}-palm2-{side}Wrist-depth5.json').read_text())
                rows=np.array([int(k)for k,v in V.items() if not v['label'].startswith('show120/')])
            table=clusters(a,side,m,w,labels,rows,opt.views)
            (W/'metrics'/f'{who}-{opt.output or opt.tag}-{side}-palms.json').write_text(json.dumps(table))
        del a

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--live',action='store_true')
    ap.add_argument('--cap',default='palm2')
    ap.add_argument('--output')
    ap.add_argument('tag')
    ap.add_argument('--who',nargs='+',choices=PAIR,default=PAIR)
    ap.add_argument('--views',action='store_true')
    ap.add_argument('--full',action='store_true')
    ap.add_argument('--study')
    run(ap.parse_args())
