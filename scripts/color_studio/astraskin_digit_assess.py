"""Combine local fits and audit pose-wise response over the entire source."""
from astraskin_digit_fit import *

def readfit(p,label,idx):
    with np.load(OUT/f'{p.name}-{label}-{idx}.npz')as x:return x['ids'],x['d']
def merge(p,label,labels=None):
    if labels is None:labels={}
    total=np.zeros((len(p.names),len(p.b),3))
    for i in range(len(clusters(p))):
        ids,d=readfit(p,labels.get(str(i),label),i)
        total[:,ids]+=d
    use=np.flatnonzero(np.max(np.abs(total),axis=(0,2))>1.e-8)
    return SimpleNamespace(ids=use,d=total[:,use],dn=np.zeros_like(total[:,use]))
def travel(p,d):
    keep=length(d).max(0)>1.e-7
    x=d[:,keep].reshape(len(d),-1)
    F=p.F
    result=np.empty(len(F))
    for i in range(0,len(F),520):
        sl=slice(i,i+520)
        v=(F[sl]@x).reshape(len(F[sl]),-1,3)
        result[sl]=np.sqrt(dot(v,v).max(1))
    return result
def tracks(p,label):
    stack=[]
    for i in range(len(clusters(p))):
        ids,d=readfit(p,label,i)
        u=travel(p,d)
        print(p.name,i,'spatial',np.percentile(u[:p.dense],[50,99,99.9,100]).round(4),'peak',int(u.argmax()),
              'film',round(float(u[p.dense:].max()),5),'driver max',round(float(length(d).max()),3),flush=True)
        stack.append(u)
    np.savez(OUT/f'{p.name}-{label}-travel.npz',travel=np.stack(stack,1))
def evaluate(p,label,quick=False):
    tracks(p,label)
    edit=merge(p,label)
    if quick:return
    z=sweep(p,label,edit)
    np.savez(OUT/f'{p.name}-{label}-all.npz',**vars(edit))
    for i,h in enumerate(clusters(p)):
        neg=np.flatnonzero(z[:,i,0]<.04)
        if not len(neg):continue
        t=np.argmin(z[:,i,0])
        print('new low',i,'poses',len(neg),'worst',int(t),float(z[t,i,0]),flush=True)
if __name__=='__main__':
    u=select_arguments()
    u.add_argument('label')
    u.add_argument('--quick',action='store_true')
    cfg=u.parse_args()
    for actor in cfg.who:
        for side in cfg.sides:
            p=read(actor,side)
            evaluate(p,cfg.label,cfg.quick)
            del p
            gc.collect()
