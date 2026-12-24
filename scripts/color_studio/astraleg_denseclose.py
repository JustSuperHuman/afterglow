"""Contact sheets centered on the most exposed compression and face flips."""
from astraleg_densevisibility import *
from clay import render,vertex_normals


def choose(table,severe,used):
    rows=table['rows']
    V=table['visibility']
    scale=table['amount']
    candidates=np.unique(rows[severe])
    scores=[]
    for i in candidates:
        ix=(rows==i)&severe
        if any(abs(int(i)-j)<4 for j in used):continue
        exposure=V[ix].sum(0)
        scores.append((float(exposure.max()+np.sum(scale[ix])*.001),int(i)))
    return max(scores)[1] if scores else None


def tile(a,r,side,table,f,body,row,focus,opt):
    m,w=motion(a,r,[row])
    pos,n=local(a,m,*body.pose(m,w),side)
    x,N=pos[0],n[0]
    active=table['rows']==row
    pick=focus[active]
    ix=table['iv'][active]
    kind=table['kind'][active]
    V=table['visibility'][active]
    axes=table['dirs']
    leg=m[0,a.idx[side+'Foot'],:3,:3].T@m[0,a.idx[side+'Leg'],:3,1]
    score=V[pick].sum(0)
    if not score.max():score=V.sum(0)
    if not score.max():score=axes@norm(N[np.unique(ix[pick])].mean(0))
    score[axes@leg>.77]=-np.inf
    j=int(np.argmax(score))
    axis=axes[j]
    up=np.array([0.,1.,0.])if abs(axis[1])<.75 else np.array([0.,0.,1.])
    centers=(x[ix].mean(1))
    centers[kind==0]=x[ix[kind==0,:2]].mean(1)
    centers[kind==3]=x[ix[kind==3,:2]].mean(1)
    weight=V[:,j]*pick
    if not np.max(weight):weight=pick.astype(float)
    dif=centers[:,None]-centers[None]
    near=np.sum(dif**2,axis=-1)<16.**2
    anchor=np.argmax(near@weight)
    mid=np.average(centers[near[anchor]],axis=0,weights=weight[near[anchor]])
    neutral=np.zeros(len(f),'f')
    shade=neutral.copy()
    for vertices,code in zip(ix,kind):
        if code==3:continue
        if code==0:
            flags=np.isin(f,vertices[:2]).sum(1)==2
            shade[flags&(shade==0.)]=-.82
        else:
            flags=np.isin(f,vertices).all(1)
            shade[flags]=1. if code==1 else .52
    geometric=vertex_normals(x,f)
    natural=opt.close
    ctx=np.average(np.r_[mid[None],x[np.abs(x[:,2]-mid[2])<74.]],axis=0)
    ctx=.4*ctx+.6*mid
    imgs=[render(x,base,f,col,c,axis,up,scale,opt.px,aa=opt.aa)for base,col,c,scale in [
          (N,neutral,ctx,175.),(N,neutral,mid,natural),(geometric,neutral,mid,natural),(N,shade,mid,natural)]]
    label=f"{side}   /   {int(row)}   {r.name(int(row))}   /   {np.count_nonzero(kind==1)} reversed   {np.count_nonzero(kind==0)} short"
    head=np.full((38,4*opt.px,3),(31,25,20),'B')
    cv2.putText(head,label,(10,26),cv2.FONT_HERSHEY_DUPLEX,.52,(240,233,224),1,cv2.LINE_AA)
    return np.vstack([head,np.hstack(imgs)])


def pages(a,r,side,opt):
    table=dict(np.load(folder(opt.scan,a.who)/f'legAstraDense{side}Visibility.npz'))
    ids,lut,f=setup(a,side)
    assert np.array_equal(ids,table['ids'])
    body=Live(a,ids,True)
    reverse=table['reverse']
    short=table['kind']==0
    categories=[reverse,short,table['collapse'],short]
    used=[]
    chosen=[]
    if opt.rows:
        for row in opt.rows:
            here=table['rows']==row
            if not here.any():continue
            focus=reverse if np.any(reverse&here)else short if np.any(short&here)else here
            chosen.append((row,focus))
    else:
        for focus in categories:
            k=choose(table,focus,used)
            if k is not None:
                used.append(k)
                chosen.append((k,focus))
    if not chosen:return
    print(a.who,side,[int(z)for z,_ in chosen],flush=True)
    top=np.full((42,4*opt.px,3),(26,20,17),'B')
    for j,label in enumerate([a.who+'  /  context','Authored normals','Mesh normals','Flagged faces']):
        cv2.putText(top,label,(j*opt.px+11,28),cv2.FONT_HERSHEY_DUPLEX,.54,(240,233,224),1,cv2.LINE_AA)
    strips=[top,*[tile(a,r,side,table,f,body,row,focus,opt)for row,focus in chosen]]
    path=folder(opt.out,a.who)/f'legAstraDense{side}Close.png'
    assert cv2.imwrite(str(path),np.vstack(strips))


if __name__=='__main__':
    parser=parse()
    parser.add_argument('--tag',default='Final')
    parser.add_argument('--scan',default='Visible')
    parser.add_argument('--out',default='Visible')
    parser.add_argument('--add')
    parser.add_argument('--px',type=int,default=272)
    parser.add_argument('--aa',type=int,default=2)
    parser.add_argument('--close',type=float,default=41.)
    parser.add_argument('--rows',type=int,nargs='+')
    opt=parser.parse_args()
    for who in opt.who:
        a,r=asset(who)
        for tag in [opt.tag,opt.add]:
            if not tag:continue
            for file in sorted(folder(tag,who).glob('*.npz')):apply_patch(a,file)
        for side in opt.side:pages(a,r,side,opt)
        del a,r
        gc.collect()
