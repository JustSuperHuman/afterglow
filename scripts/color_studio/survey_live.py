"""Attribute actual intersections to local folds and between-limb contacts.
This feeds the pose selection for material-space sculpting and motion retargeting.
"""
from studio import W,PAIR
import argparse,json,numpy as np

def groups(data):
    labels=data['parts']
    group=labels[data['pair']]
    x,y=group.T
    names=np.unique(labels)
    part=lambda k:np.asarray([s[1:]if s[0] in 'LR' else s for s in k])
    a,b=part(x),part(y)
    same=np.array([s[0]==t[0] for s,t in group])
    has=lambda keys:np.isin(a,keys.split())|np.isin(b,keys.split())
    both=lambda keys:np.isin(a,keys.split())&np.isin(b,keys.split())
    top='shoulder upper elbow forearm hand'
    leg='hip thigh knee shin ankle toes'
    shoe='ankle toes'
    classes=np.full(len(x),'trunk',dtype='U22')
    classes[has(leg)]='leg / trunk'
    classes[both(leg)&~same]='leg / other leg'
    classes[both(leg)&same]='leg fold'
    classes[both(shoe)&same]='toes / foot'
    classes[both(shoe)&~same]='feet together'
    classes[has(top)]='arm / trunk'
    classes[has(top)&has(leg)]='arm / leg'
    classes[both(top)&~same]='opposing arms'
    classes[both(top)&same]='arm fold'
    classes[both(top)&same&has('hand forearm')&has('upper shoulder')]='hand / upper arm'
    classes[has('hand')&~has('upper shoulder elbow forearm')&~both('hand')]='hand / trunk'
    classes[has('hand')&has(leg)]='hand / leg'
    classes[both('hand')&same]='fingers'
    classes[has('head')]='head / upper'
    classes[has('head')&has('hand forearm')]='head / distal'
    return classes
def select(data,names,nearby=0):
    r=data['rows']
    names=[k.replace('_',' ') for k in names]
    keep=np.isin(groups(data),names)
    selected=np.unique(r[keep])
    if nearby:
        selected=np.unique((selected[:,None]+np.arange(-nearby,nearby+1)[None,:]).clip(0,len(data['labels'])-1))
    return selected
def describe(who,report):
    d=np.load(W/'metrics'/f'{who}-{report}.npz')
    rows,ix,labels=d['rows'],d['indices'],d['labels']
    cls=groups(d)
    spans=d['span']
    print(who,len(ix),'motion frames',len(np.unique(rows)),'flagged',len(rows),'pairs',flush=True)
    stats={}
    for name in sorted(set(cls)):
        use=cls==name
        r=rows[use];s=spans[use]
        ix,c=np.unique(r,return_counts=True)
        top=ix[c.argmax()]
        stats[str(name)]=dict(poses=len(ix),hits=len(r),peak=int(top),peak_hits=int(c.max()),motion=labels[top],
              span=np.percentile(s,[10,50,90]).round(1).tolist())
        print(f'{name:<20} {len(ix):4} {len(r):6} {top:6} {c.max():4}',stats[str(name)]['span'],labels[top],flush=True)
    (W/'metrics'/f'{who}-{report}-survey.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--who',choices=PAIR,nargs='+',default=PAIR)
    o=p.parse_args()
    for who in o.who:describe(who,o.tag)
