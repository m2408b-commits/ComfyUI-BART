"""Research-only shared-probe trust-region solver.
Each column is a jointly measured physical response to the combined latent
direction. No assumption of block-diagonal/noninteracting VAE response.
Shared coefficients guarantee all measured columns describe the same
proposed latent direction. Every location still requires a full actual
native output guard before any deployment.
"""
import numpy as np
from scipy.optimize import minimize

def rms(x):return float(np.sqrt(np.mean(np.asarray(x,dtype='d')**2)))

def gains(J,E,q):
    # J: (sites,features,directions), E: (sites,2 independent targets,features)
    den=np.linalg.norm(E,axis=-1)
    return 1-np.linalg.norm(E-np.einsum('sfd,d->sf',J,q)[:,None,:],axis=-1)/den

def optimize(J,E,local_gram,global_gram,*,local_limit=.30,global_limit=.035):
    J=np.asarray(J,'d');E=np.asarray(E,'d');G=np.asarray(local_gram,'d');Gg=np.asarray(global_gram,'d')
    S,F,D=J.shape
    if E.shape!=(S,2,F) or G.shape!=(S,D,D) or Gg.shape!=(D,D) or not all(np.isfinite(v).all() for v in (J,E,G,Gg)):
        return None,dict(status='INVALID_INPUT')
    norm=np.linalg.norm(E,axis=-1)
    if np.min(norm)<1e-6 or np.linalg.norm(J)<1e-7:return None,dict(status='NO_CAUSAL_RESPONSE')
    # q=.30*p: rescale variables for SLSQP. t bounds normalised errors.
    # Convex norm constraints, q=0,t=1 always feasible.
    def cons(v):
        q=local_limit*v[:-1];t=v[-1]
        loss=1-gains(J,E,q)
        ln=np.sqrt(np.clip(np.einsum('i,sij,j->s',q,G,q),0,None))/local_limit
        gn=np.sqrt(max(0,float(q@Gg@q)))/global_limit
        return np.r_[t-loss.ravel(),1-ln,1-gn]
    def objective(v):return float(v[-1]+1e-7*np.dot(v[:-1],v[:-1]))
    # Always retain a feasible, independently checked regularized baseline.
    # An optimizer convergence flag must not discard an otherwise valid
    # estimate or authorize a dose by itself.
    if S==1:
        seed=old_single(J,E,G,Gg,local_limit,global_limit)
    else:
        target=(E[:,0]*norm[:,1,None]+E[:,1]*norm[:,0,None])/(norm[:,0,None]+norm[:,1,None])
        weight=np.maximum(norm.mean(axis=1),1e-8)
        j=(J/weight[:,None,None]).reshape(-1,D);v=(target/weight[:,None]).ravel()
        gram=j.T@j;diag=np.maximum(np.diag(gram),1e-10)
        seed=np.linalg.solve(gram+np.diag(.012*diag+.002*diag.mean()),j.T@v)
        lr=np.sqrt(np.clip(np.einsum('i,sij,j->s',seed,G,seed),0,None));gr=np.sqrt(max(0,seed@Gg@seed))
        seed*=min(1.,local_limit/max(np.max(lr),1e-8),global_limit/max(gr,1e-8))
    def check(q):
        if not np.isfinite(q).all():return None
        local=np.sqrt(np.clip(np.einsum('i,sij,j->s',q,G,q),0,None));global_=np.sqrt(max(0,q@Gg@q))
        if max(local)>local_limit+1e-9 or global_>global_limit+1e-9:return None
        actual=gains(J,E,q)
        if not np.isfinite(actual).all():return None
        return float(np.min(actual)),actual,local,global_
    best=None
    def consider(q,kind):
        nonlocal best
        values=check(q)
        if values is not None and (best is None or values[0]>best[0]):
            best=(values[0],q.copy(),values,kind)
    consider(np.zeros(D),'zero');consider(seed,'regularized_seed')
    init=np.r_[seed/local_limit,1-float(np.min(gains(J,E,seed)))]
    for start in (init,np.r_[np.zeros(D),1.]):
        opt=minimize(objective,start,method='SLSQP',bounds=[(-3.,3.)]*D+[(0.,1.001)],constraints=[{'type':'ineq','fun':cons}],options=dict(maxiter=120,ftol=1e-9))
        # Verify coefficients rather than relying on status or reported slack.
        consider(local_limit*opt.x[:-1],'minimax')
    if best is None:return None,dict(status='NUMERIC_REJECT')
    _,q,values,kind=best;min_gain,actual,local,global_=values
    return q,dict(status='PREDICTED_ONLY',gains=actual.tolist(),min_gain=min_gain,local_rms=local.tolist(),global_rms=float(global_),method=kind)

def old_single(J,E,G,Gg,local_limit=.30,global_limit=.035):
    J=J[0];E=E[0];n=np.linalg.norm(E,axis=1);gram=J.T@J;diag=np.maximum(np.diag(gram),1e-10)
    q=np.linalg.solve(gram+np.diag(.012*diag+.002*diag.mean()),J.T@((E[0]*n[1]+E[1]*n[0])/(n[0]+n[1])))
    factor=min(1.,local_limit/max(np.sqrt(max(0,q@G[0]@q)),1e-8),global_limit/max(np.sqrt(max(0,q@Gg@q)),1e-8))
    return q*factor
