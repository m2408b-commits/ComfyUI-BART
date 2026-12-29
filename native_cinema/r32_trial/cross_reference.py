"""Cross-channel clean-history prediction, trained on outside critical region only."""
import numpy as np
from scipy.ndimage import gaussian_filter
def predict(history,current,priority,local=False):
    a,b,d=history[-1],history[-2],history[-3]
    C,T,H,W=current.shape
    outside=priority<3
    if outside.sum()<500:return None
    ids=np.flatnonzero(outside.ravel())
    ids=ids[::max(1,len(ids)//26000)]
    X=np.concatenate([a,a-b,b-d],axis=0).reshape(3*C,-1).T
    # standardize each predictor and ridge toward latest prediction identity
    xx=X[ids].astype('d')
    mu=xx.mean(0);sd=np.maximum(xx.std(0),.02)
    xx=(xx-mu)/sd
    yy=current.reshape(C,-1).T[ids].astype('d')
    my=yy.mean(0);yy-=my
    P=np.zeros((3*C,C))
    P[:C]=np.diag(sd[:C])
    reg=np.diag(np.r_[np.full(C,.018),np.full(2*C,.035)])*len(ids)
    co=np.linalg.solve(xx.T@xx+reg,xx.T@yy+reg@P)
    ans=(((X-mu)/sd)@co+my).T.reshape(C,T,H,W).astype('f')
    return ans
