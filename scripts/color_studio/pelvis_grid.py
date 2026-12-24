"""Measure the effect of a distribution of pelvic and spinal adjustments.
Use a global mesh intersection test; preserve all hip anchors.
"""
from posture_check import *
from posture import angle,balance

def sweep(who,o):
    a=ready(who,o.tag)
    M,_,f=live('guard52',who)
    D=np.load(W/'metrics'/f'{who}-trunk53-fold.npz')
    v=D['hits'][:,:,[0,1,2,4]].sum((0,2))
    rows=D['rows'][v>0]
    m=M[np.searchsorted(f,rows)]
    inspect=Inspect(a)
    prefs=json.loads((W/'test'/'trunk53.json').read_text())[2]
    angle0=np.stack(balance(a,m,**prefs),1)
    print(who,len(rows),'cases',flush=True)
    unit=np.array([0,-7,-14,-21,-28,-35,-42,-49,-56,-63,7,14,21])
    base=-angle0[:,3]
    # Fold nearer to the natural motion, and also try further back.
    chest=np.maximum(base[:,None]+[-13.,0.,10.],0.)
    raw=angle(relative(m,a.idx['Spine'],a.idx['Hips'])[:,:,1])
    links=np.array([(i,off,k)for i in range(len(m))for k in range(chest.shape[1])for off in unit if (k!=0 or chest[i,1]>3.)])
    i,hip,j=links.T
    thorax=-chest[i,j]
    local=raw[i]+thorax-hip
    s1=thorax+np.clip(np.clip(local,-8.,21.)-local,-24.,24.)
    theta=np.c_[hip,s1,.50*(s1+thorax),thorax]
    count=[]
    start=time.monotonic()
    for off in range(0,len(i),160):
        k=slice(off,off+160)
        T=chain(a,m[i[k]],theta[k].T)
        y=helper_rotations(a,T,{k:v for k,v in a.profile.items()if k!='Thumb'},copy=False)
        co=coefficients(a,y,10)
        hits=inspect.run(y,co)
        count.append(hits)
        actual=np.concatenate(count,0)
        print('grid',len(actual),len(i),'t',round(time.monotonic()-start,1),flush=True)
        np.savez(W/'metrics'/f'{who}-{o.dest}-grid.npz',rows=rows,links=links,theta=theta,base=angle0,hits=actual)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest')
    p.add_argument('--tag',default='studio47')
    p.add_argument('--who',choices=PAIR,nargs='+',default=PAIR[::-1])
    o=p.parse_args()
    torch.set_num_threads(4);set_num_threads(5)
    for who in o.who:sweep(who,o)
