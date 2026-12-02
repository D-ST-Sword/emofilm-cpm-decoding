"""Scientific definitions from src/analysis420/vendor/main/component_reliance.py; see provenance/submission420.json."""
import numpy as np

def corr(p,y):
    p=p.reshape(-1,p.shape[-1]).astype(float)
    y=y.reshape(-1,y.shape[-1]).astype(float)
    p-=p.mean(0); y-=y.mean(0)
    r=(p*y).sum(0)/np.sqrt((p*p).sum(0)*(y*y).sum(0))
    assert np.isfinite(r).all()
    return r
