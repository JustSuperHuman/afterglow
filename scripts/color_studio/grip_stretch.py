from motion_polish import *
from collections import Counter

torch.set_num_threads(2)
set_num_threads(2)
def test(who,tag):
    a=ready(who,tag)
    m,w,L=take_data(a,'staged34')
    X=complete_weights(a,m,w)
    M=a.canonical(m.astype(float),'Hips').astype('f')
    for side in SIDES:
        p=region(a,'Digits',side)
        S=region_values(p);skin=Skin(a,p.ix)
        raw=p.vertices;dom=a.J[raw,a.W[raw].argmax(1)].astype(int)
        for sl in range(0,len(M),120):
            output=[]
            for off in range(sl,sl+120,30):
                v,N=skin.evaluate(M[off:off+30],X[off:off+30])
                output.append(measure(v*1000.,N,S))
            e,b,c,V=[to_np(torch.cat(k)) for k in zip(*output)]
            l,r,i,j,k,le,ar,me,mf=[to_np(q)for q in S]
            edges=(le>=.21)&(me>.017)
            faces=(ar>.056)&(mf>.017)
            idx=np.where((((e>2)|(e<.35))&edges).any(0))[0]
            tri=np.where((((c<0.)|(b<.1)|(V<.1))&faces).any(0))[0]
            if not len(idx)+len(tri):continue
            stat=lambda x:np.percentile(x,[0,50,100]).round(3).tolist() if len(x)else []
            print(who,side,L[sl],len(idx),len(tri),stat(le[idx]),stat(ar[tri]),flush=True)
            if len(idx):
                print('edge',Counter(a.joints[g].split('Hand')[-1]for g in dom[l[idx]]),'peak',round(float(e[:,idx].max()),2),'vertex',raw[l[idx[e[:,idx].max(0).argmax()]]],flush=True)
            if len(tri):
                print('face',Counter(a.joints[g].split('Hand')[-1]for g in dom[i[tri]]),'lowest',round(float(c[:,tri].min()),2),flush=True)
if __name__=='__main__':
    import sys
    for who,tag in zip(PAIR,sys.argv[1:]):test(who,tag)
