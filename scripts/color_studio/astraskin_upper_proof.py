"""Matched real arm, shoulder context and local high-flexion sequence."""
from astraskin_upper_reopen import *
from astraskin_upper_view import show
from clay import render
def blackbar(pic,key):
    cv2.rectangle(pic,(0,0),(pic.shape[1],22),(21,21,19),-1)
    cv2.putText(pic,key,(7,15),cv2.FONT_HERSHEY_SIMPLEX,.41,(235,227,211),1,cv2.LINE_AA)
    return pic
def hinge(p,label,edit,px=218):
    r=p.hinge+np.array([140,147,150,153,156,158])
    t=SimpleNamespace(ids=np.arange(p.n),index=np.arange(p.n))
    columns=[]
    mid=p.pivot+np.array([63.*p.sign,-78.,31.])
    for name,data in [('source',None),('revised',edit)]:
        Q,N,_=posed_block(p,t,data).transform(r,fast=True)
        panels=[]
        for i,m in enumerate(r):
            direction=np.array([.34*p.sign,-.49,1.])
            v=render(Q[i],N[i],p.f,np.zeros(len(p.f)),mid,direction,np.array([0.,1.,0.]),190.,px,aa=2)
            panels.append(blackbar(v,name+'  '+str(m-p.hinge)+' deg'))
        columns.append(np.hstack(panels))
    return np.vstack(columns)
def character(a,p,d,lib,rows,label,px=249):
    active=(a.p[:,0]*p.sign>.006)&(a.p[:,1]>1.18)&(a.p[:,1]<1.598)&(a.first<a.offsets[4])
    ids=np.flatnonzero(active)
    lut=np.full(len(active),-1,int);lut[ids]=np.arange(len(ids))
    f=lut[a.f[active[a.f].all(1)]]
    field=Skin(a,ids,device='cpu')
    apply_patch(a,d.source)
    revised=Skin(a,ids,device='cpu')
    dense=rows[rows<p.dense]
    film=rows[rows>=p.dense]
    m=lib.clock.matrices(dense)
    w=complete_weights(a,m,lib.clock.coefs(dense),lib.clock.spec['shapes'])
    M=np.concatenate([m,lib.m[film-p.dense]])
    W0=np.concatenate([w,lib.w[film-p.dense]])
    mat=np.linalg.inv(M[:,a.idx['Spine2'],None])@M
    image=[]
    Q,N=map(to_np,field.evaluate(mat,W0))
    X,G=map(to_np,revised.evaluate(mat,W0))
    for j,idx in enumerate(np.r_[dense,film]):
        v=1000.*Q[j]
        b=N[j]
        other=X[j]*1000.
        shift=length(other-v)
        k=shift.argmax()
        site=v[k]
        pose=(str(idx)if idx<p.dense else source_name(p,idx).split('/',1)[1])
        center=p.pt[idx]*.27+site*.73
        axes=[(.64,-.04,1.),(-.35,-.36,1.)]
        row=[]
        for l,axis in enumerate(axes):
            camera=np.asarray(axis)*[p.sign,1.,1.]
            if l==1 and site[2]<-40.:camera[2]=-1.
            width=488. if l==0 else 249.
            for text,pt,h in [('source',v,b),('revised',other,G[j])]:
                pic=render(pt,h,f,np.zeros(len(f)),center,camera,np.array([0.,1.,0.]),width,px,aa=2)
                row.append(blackbar(pic,pose+'   '+text))
        print('proof',p.side,pose,round(float(shift[k]),4),flush=True)
        image.append(np.hstack(row))
    cv2.imwrite(str(OUT/f'{p.name}-{label}-context.png'),np.vstack(image))
if __name__=='__main__':
    cli=select_arguments();cli.add_argument('label')
    cli.add_argument('--quick',action='store_true')
    cli.add_argument('--bank',default='set181')
    args=cli.parse_args()
    if not args.quick:
        a=combined(args.bank);lib=library(a,args.bank)
    tape=[]
    for side in args.sides:
        p=upper(side,args.bank,keys='all');d=result(p,args.label)
        show(p,args.label,d,px=235)
        tape.append(hinge(p,args.label,d))
        if not args.quick:
            stats=np.load(OUT/f'{p.name}-{args.label}-staged34-reopen.npz')
            frame=stats['rows'];dis=stats['shift']
            group=[]
            for slug in ['row','press','deadlift','wide']:
                active=np.flatnonzero(np.char.startswith(p.labels[:p.staged],'staged34/'+slug+'/'))
                if len(active):group.append(frame[active[dis[active].argmax()]])
            dense=([17757,36290,53618]if side=='Left'else [15637,48792,54032])
            character(a,p,d,lib,np.array(dense+group),args.label)
        del p,d
        gc.collect()
    cv2.imwrite(str(OUT/f'{args.label}-flexion.png'),np.vstack(tape))
