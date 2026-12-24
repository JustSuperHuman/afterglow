from volume import *
from hands import *

def extra(a,strength):
    for side in SIDES:
        mid,end=side+'Arm',side+'ForeArm'
        z=a.head(end)-a.head(mid)
        d=a.P-a.head(mid)
        t=(d@z)/(z@z)
        r=np.linalg.norm(d-t[:,None]*z,axis=1)
        a.D=np.maximum(a.D,strength*step((t-.19)/.28)*step((.977-t)/.19)*step((.128-r)/.049))

if __name__=='__main__':
 for who in PAIR[::-1]:
    a=Model(who,'body_c').load(extras=False).set_weights()
    for side in SIDES:
        for part,c,i,j,l,index in stations(a,side,dense=False):
            if part==0 and c==.7:print(side,'DQ',np.percentile(a.D[a.first[index]],[0,10,50,90,100]))
    for strength in (0.,.8,.99):
        extra(a,strength)
        print(who,strength,flush=True)
        for side in SIDES:test(a,side)
    del a
