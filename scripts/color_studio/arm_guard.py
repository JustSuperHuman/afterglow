"""Prevent a hand correction from steering the upper arm into the ribs."""
import numpy as np
from arm_field import W
from arm_costs import left_jacobian
from shoulder_path import calibrated,frames

def overlay(a,wall,o):
    # Use one shared separating direction for both hands of a clasp.
    if o.hull:
        file=W/'work'/o.hull/(a.who+'-envelope.npz')
        with np.load(file)as data:
            hit=(wall['role']=='Rhand/Lhand')&np.isin(wall['rows'],data['rows'])
            count=len(data['rows'])
            for key,v in wall.items():
                if key=='order':added=np.zeros(count,int)
                elif key=='wt':added=data['wt']*o.hull_weight
                elif key=='depth':added=data['depth']-o.edge+o.hull_edge
                else:added=data[key]
                wall[key]=np.concatenate([v[~hit],added])
        print('clasp planes',int(hit.sum()),'->',count,flush=True)
    return wall

def axilla(a,bank,active,Y,o):
    p=a.profile
    smooth,bound,goal,*_=p['ShoulderSettings'][0]
    params=dict(smooth=smooth,bound=bound,rows=p['ShoulderField'],network=p['ShoulderDetail'])
    count=0;ids=[];J=[];diff=[]
    for i in range(0,len(active),1400):
        rows=active[i:i+1400]
        m=bank.matrices(rows)
        for side,s in enumerate(['Left','Right']):
            d=frames(a,s,m)
            gap,_,grad=calibrated(d,params,1.-2.*side,1.)
            # For already-compressed skin, allow the original contact.
            # Maintain the air gap under an arm that is not touching.
            margin=np.maximum(gap-o.cushion,0.)
            take=np.flatnonzero(margin<o.wall_range)
            if not len(take):continue
            pick=rows[take]
            jac=left_jacobian(Y[pick,side,:3])
            k=np.zeros((len(take),2,4))
            k[:,side,:3]=np.einsum('ni,nij->nj',grad[take],jac)
            ids.append(pick);J.append(k);diff.append(-margin[take]-o.give)
            count+=len(pick)
    print('armpit constraints',count,flush=True)
    return np.concatenate(ids),np.concatenate(J),np.concatenate(diff)

def add(p):
    p.add_argument('--hull')
    for key,v in dict(hull_weight=1.,hull_edge=1.7,cushion=1.25,guard=0.,give=.48,wall_range=23.).items():
        p.add_argument('--'+key.replace('_','-'),type=float,default=v)

