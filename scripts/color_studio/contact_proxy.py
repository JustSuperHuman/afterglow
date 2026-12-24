"""Calibrate proximity and bias against real triangle intersections."""
from body_proxies import *
from stance import live
import argparse,time,torch
def groups(a):
    sta=stationary(a)
    arms=[reach(a,s)for s in SIDES]
    return sta,arms
def classes(a):
    return dict(torso=['pelvis','abdomen','ribs','neck'],face=['head'],leg=['Lthigh','Lknee','Lshin','Rthigh','Rknee','Rshin'])
def minimum(w,x,v,y):
    result=[]
    for i in range(0,len(x),128):
        d=x[i:i+128,:,None,:]-y[i:i+128,None,:,:]
        r=size(d)-w[None,:,None]-v[None,None,:]
        result.append(np.min(r,axis=(1,2)))
    return np.concatenate(result)
def measurements(a,m):
    sta,p=groups(a)
    Y=sta.xyz(m);Q=[g.xyz(m)for g in p]
    for j,s in enumerate(SIDES):
        d=p[j];post=d.names=='fore';hands=(d.names=='palm')|(d.names=='digit')
        for section,sel in [('hand',hands),('forearm',post)]:
            u=Q[j][:,sel]
            for name,labels in classes(a).items():
                dest=np.isin(sta.names,labels)
                yield s[0]+section,name,minimum(d.r[sel],u,sta.r[dest],Y[:,dest])
            for k in range(2):
                i=p[k]
                if k!=j:
                    dest=np.isin(i.names,['fore','palm','digit'])
                    yield s[0]+section,'other',minimum(d.r[sel],u,i.r[dest],Q[k][:,dest])
                dest=np.isin(i.names,['deltoid','upper'])
                if section=='forearm' and k==j:dest[3:]=False
                yield s[0]+section,('opposite'if k!=j else 'own'),minimum(d.r[sel],u,i.r[dest],Q[k][:,dest])

def assess(a,o):
    m,w,rows=live(o.cap,a.who)
    p=W/'metrics'/f'{a.who}-{o.reference}.npz'
    d=np.load(p)
    ids=d['rows'];g=d['pair'];parts=d['parts']
    ref=parts[g]
    where=rows<=max(d['indices'])
    report={}
    for body,name,v in measurements(a,m):
        side=body[0];other='R'if side=='L'else 'L'
        basis=dict(torso=['trunk','Lhip','Rhip'],leg=[x+y for x in 'LR'for y in ['thigh','knee','shin']],face=['head'],
            own=[side+'shoulder',side+'upper'],opposite=[other+'shoulder',other+'upper'],other=[other+'hand',other+'forearm'])
        select=(ref==body).any(1)&np.isin(ref,basis[name]).any(1)
        hit=np.isin(rows,ids[select])&where
        report[body+'-'+name]=np.stack([rows,v,hit],1)
        if hit.any():
            fp=[int(((v<t)&~hit&where).sum())for t in (-14,-5,3)]
            miss=[int(((v>=t)&hit).sum())for t in (0,7,16)]
            print(body,name,hit.sum(),np.rint(np.percentile(v[hit],[0,50,90,100])).astype(int),'extra',fp,'miss',miss,flush=True)
    np.savez(W/'metrics'/f'{a.who}-{o.dest}-distances.npz',**report)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest');p.add_argument('--who',choices=PAIR,nargs='+',default=PAIR)
    p.add_argument('--cap',default='guard52');p.add_argument('--tag',default='trial52')
    p.add_argument('--reference',default='trial52-guard52-risk52')
    o=p.parse_args()
    for who in o.who:
        print(who,flush=True)
        assess(Model(who,o.tag,weld=False),o)
