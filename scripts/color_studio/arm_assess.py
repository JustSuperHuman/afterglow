"""Match the same poses before and after adapting the arm paths."""
from arm_field import *
from arm_costs import proximal
from batched_response import coefficients
from motion import helper_rotations
from shoulder_path import conditioned
from stance import live
from cycle_eval import Reader
import time,argparse,torch

def restore(a,m,y,extra):
    if extra:y=conditioned(a,y,a.profile)
    else:y=helper_rotations(a,y,{k:v for k,v in a.profile.items()if k!='Thumb'},copy=False)
    return y
def compare(a,o):
    from touch_samples import Samples
    m,w,rows=live(o.cap,a.who)
    g=Samples(a,o.density)
    c=controls(a,m)
    root=W/'perform'/'battery'
    header=dict(np.load(root/o.cap/(a.who+'-long.npz')))
    ix=np.where(rows<4026,(rows-2538)//24,(rows-4185)//13)
    valid=ix%7==3
    tagged=[]
    for field in ['base']+o.fields:
        if field=='base':
            y=m;z=w
        else:
            u=response(*c[:2],read(a,field))
            y=restore(a,m,place(a,m,u,c),o.second)
            z=coefficients(a,y,10)
            if o.save:
                path=root/(field+o.suffix)
                path.mkdir(exist_ok=True,parents=True)
                header['mat'][rows]=y;header['w'][rows]=z
                f=path/(a.who+'-long.npz')
                assert not f.exists()
                np.savez(f,**header)
        pairs,gaps=g.report(y,z)
        d=controls(a,y);tagged.append(gaps)
        move=size(d[5]-c[5])
        sleeve=proximal(a,y)[:,:,0]
        print(a.who,field,'margin +/-4/0',[(int((gaps.min(1)<b).sum()),int((gaps.min(1)[valid]<b).sum()))for b in (-4,0,4)],'upper under goal',int((sleeve<.02).sum()),'move',np.percentile(move,[50,85,95,100]).round(2),flush=True)
        print('improve/worse',int(((tagged[0].min(1)<-2)&(gaps.min(1)>=-2)).sum()),int(((tagged[0].min(1)>=-2)&(gaps.min(1)<-2)).sum()),'clear >6 to hit',int(((tagged[0].min(1)>6)&(gaps.min(1)<-1.)).sum()),flush=True)
        np.savez(W/'metrics'/f'{a.who}-{o.dest}-arms.npz',rows=rows,valid=valid,gaps=np.stack(tagged,0),pairs=pairs)
def movement(a,o):
    reader=Reader(a,o.source)
    for name in o.fields:
        p=read(a,name);val=[]
        for i in range(0,len(reader.store),1500):
            m=reader.matrices(slice(i,i+1500));c=controls(a,m)
            u=response(*c[:2],p)
            y=place(a,m,u,c)
            if o.second:y=conditioned(a,y,a.profile)
            d=controls(a,y)
            val.append((np.stack([b-a for a,b in zip(c[3:6],d[3:6])],2),u))
        D,U=map(np.concatenate,zip(*val))
        prev=reader.adjacent();diff=D-D[prev];acc=diff-diff[prev]
        h=lambda q:np.percentile(size(q),[95,99,99.95,100]).round(1)
        j=np.argmax(size(diff).max((1,2)))
        print(a.who,name,'delta',h(D),'step',h(diff),'acc',h(acc),'angle',np.percentile(abs(U)*57.296,[99,100]).round(2),'top',j,reader.name(j),flush=True)
        np.savez(W/'metrics'/f'{a.who}-{name}{o.suffix}-armtrace.npz',D=D.astype('f'),U=U.astype('f'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dest');p.add_argument('fields',nargs='+')
    p.add_argument('--tag',default='trial52');p.add_argument('--cap',default='motion59');p.add_argument('--source',default='motion59')
    p.add_argument('--save',action='store_true');p.add_argument('--suffix',default='');p.add_argument('--second',action='store_true')
    p.add_argument('--who',nargs='+',default=PAIR);p.add_argument('--density',type=float,default=1.28)
    p.add_argument('--only',choices=['sparse','dense','both'],default='both')
    o=p.parse_args();torch.set_num_threads(3)
    for who in o.who:
        a=Model(who,o.tag,weld=o.only!='dense')
        if o.only!='dense':compare(a,o)
        if o.only!='sparse':movement(a,o)
