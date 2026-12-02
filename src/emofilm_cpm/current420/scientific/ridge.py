"""Scientific definitions from src/analysis420/vendor/derivation/readouts.py; see provenance/submission420.json."""
import numpy as np

def fit_path(x,y,alphas,method,blocks):
    x,y=np.asarray(x,float),np.asarray(y,float)
    xm,xs,ym=x.mean(0),x.std(0),y.mean(0)
    xs[xs<1e-12]=1.
    z=(x-xm)/xs
    if method=='full':
        projection=np.eye(x.shape[1])
    elif method=='pca2':
        _,vectors=np.linalg.eigh(z.T@z)
        projection=vectors[:,-2:]
    elif method=='block_pca1':
        projection=np.zeros((x.shape[1],4))
        assert len(blocks)==4
        for i,block in enumerate(blocks):
            _,vectors=np.linalg.eigh(z[:,block].T@z[:,block])
            projection[block,i]=vectors[:,-1]
    else:
        raise ValueError(method)
    transformed=z@projection
    mean,scale=transformed.mean(0),transformed.std(0)
    scale[scale<1e-12]=1.
    t=(transformed-mean)/scale
    ev,u=np.linalg.eigh(t.T@t)
    rhs=u.T@(t.T@(y-ym))
    weights,biases=[],[]
    for alpha in alphas:
        beta=u@(rhs/(np.maximum(ev,0)+alpha)[:,None])
        w=(projection@(beta/scale[:,None]))/xs[:,None]
        b=ym-mean@(beta/scale[:,None])-xm@w
        weights.append(w);biases.append(b)
    return np.asarray(weights),np.asarray(biases)
