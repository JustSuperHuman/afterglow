"""Paint smooth hints for ordering observed crossing steps in the fitting reel.

These anchors resolve geometric ambiguity where the source shins pass
through one another. Fitting only. No frame indices are in the player.
"""
import numpy as np

def cues(rows,B):
    target=np.zeros((len(rows),2,3))
    planted=np.zeros((len(rows),2))
    effort=np.zeros_like(planted)
    def bell(a,b,c,d):
        def ramp(q):
            q=np.clip(q,0.,1.)
            return q*q*q*(10.+q*(6.*q-15.))
        return ramp((rows-a)/(b-a))*ramp((d-rows)/(d-c))
    def place(s,span,p,k=1.):
        m=bell(*span)
        axis=B[:,:,0]*p[0]+B[:,:,2]*p[2]
        axis[:,1]=p[1]
        target[:,s]+=axis*m[:,None]
        effort[:,s]=np.maximum(effort[:,s],k*np.sqrt(m))
    def anchor(s,span):
        planted[:,s]=np.maximum(planted[:,s],bell(*span))
    # A fast exchange. Keep the right leg in front until the left withdraws.
    anchor(0,(42294,42300,42304,42310))
    place(1,(42297,42307,42308,42318),(-16.,0.,151.))
    place(1,(42299,42305,42306,42311),(0.,49.,0.))
    place(0,(42303,42309,42310,42318),(35.,0.,-57.))
    # The shins cross while the feet themselves are wide apart.
    anchor(0,(42533,42537,42543,42549))
    place(1,(42534,42542,42544,42551),(-18.,0.,106.))
    place(1,(42535,42539,42541,42545),(0.,22.,0.))
    place(0,(42540,42544,42544.5,42550),(0.,0.,-16.),.48)
    # Left foot drops behind the loaded right heel.
    anchor(1,(42573,42578,42584,42588))
    place(0,(42574,42580,42582,42589),(22.,0.,-119.))
    place(0,(42576,42581,42582,42586),(0.,84.,0.))
    # The right foot draws back in the following shuffle.
    anchor(0,(50732,50735,50740,50746))
    place(1,(50731,50737,50738,50745),(-28.,54.,-119.))
    return target,planted,effort
def start(K,actors,target,aw,pressure,limit):
    from scipy.sparse.linalg import lsmr
    M=actors.B.cpu().numpy()
    raw=target@M
    raw[:,1,0]*=-1.
    raw[:,:,1]=target[:,:,1]
    clipped=np.arctanh(np.clip(raw/limit[:3],-.94,.94))
    weights=np.sqrt((.16+pressure+2.*aw).ravel())
    sm=K.multiply(weights[:,None]).tocsr()
    val=np.zeros((K.shape[1],5))
    for j in range(3):
        val[:,j]=lsmr(sm,weights*clipped[:,:,j].ravel(),damp=.133,atol=1.e-6,btol=1.e-6,maxiter=230)[0]
    return val

