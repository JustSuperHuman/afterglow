from critical import *
def review(a,p,M,w,L):
    S=region_values(p)
    _,_,i,j,k,le,ar,me,mf=S
    use=(ar>.421)&(mf>.019)
    under=(le>.68)&(me>.019)
    skin=Skin(a,p.ix)
    hot=[];worst=[]
    for j in range(0,len(w),45):
        s=slice(j,j+45)
        q,N=skin.evaluate(M[s],w[s])
        e,b,c,v=measure(1000.*q,N,S)
        row,z=torch.where((b<0)&use)
        hot.append(np.stack([to_np(row)+j,to_np(z),to_np(b[row,z]),to_np(c[row,z])],1))
        row,z=torch.where((e>2.)&under)
        worst.append(np.stack([to_np(row)+j,to_np(z),to_np(e[row,z])],1))
    for kind,points,samples in [('area',p.faces,hot),('edge',p.edges,worst)]:
        s=np.concatenate(samples)
        if not len(s):continue
        rows,ix=s[:,:2].astype(int).T
        c=Counter([L[k].rsplit('/',1)[0]for k in rows])
        center=p.p[points[ix]].mean(1)
        print(a.who,p.id,kind,len(s),'sites',len(np.unique(ix)),c.most_common(5),flush=True)
        value=s[:,2]
        order=np.argsort(value if kind=='area'else -value)
        keep=[]
        for i in order:
            if not keep or np.linalg.norm(center[i]-center[keep],axis=1).min()>22.:
                keep.append(i)
                if len(keep)>=6:break
        for i in keep:
            print(L[rows[i]],'x',int((ix==ix[i]).sum()),'raw',p.vertices[points[ix[i]]],'mm',center[i].round().astype(int),s[i,2:].round(3),flush=True)

if __name__=='__main__':
    from collections import Counter
    torch.set_num_threads(4)
    for tag in sys.argv[2:]:
        who=sys.argv[1];a=ready(who,tag)
        print(tag,flush=True)
        m,w,lib=bank(a,'pathTrialJ')
        labels,film,coeff=motions(a,['stage120'])
        for side in SIDES:
            review(a,Patch(a,'Shoulder',side),np.concatenate([film,m]),np.concatenate([coeff,w]),labels+list(lib))
        del a

