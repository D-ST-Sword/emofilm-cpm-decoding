"""Definitions extracted without changing their bodies; see provenance/sources.json."""
import numpy as np
from torch import nn

def replace_activations(model, slope):
    names=[]
    def visit(parent, prefix=''):
        for name, child in list(parent.named_children()):
            key=prefix+name
            if type(child) is nn.ReLU:
                setattr(parent,name,nn.LeakyReLU(negative_slope=slope,inplace=child.inplace))
                names.append(key)
            else:
                visit(child,key+'.')
    visit(model)
    return names


def metrics_from_arrays(p,y,ids,run_index,start_tr):
    pf,yf=p.reshape(-1,p.shape[-1]).astype(float),y.reshape(-1,y.shape[-1]).astype(float)
    def score(a,b):
        finite=np.isfinite(a).all(0)&np.isfinite(b).all(0)
        constant=(np.ptp(a,axis=0)==0)|(np.ptp(b,axis=0)==0)
        good=finite&~constant
        r=[None]*a.shape[1]
        if good.any():
            ac=a[:,good]-a[:,good].mean(0);bc=b[:,good]-b[:,good].mean(0)
            values=np.clip((ac*bc).sum(0)/np.sqrt((ac*ac).sum(0)*(bc*bc).sum(0)),-1,1)
            for j,v in zip(np.flatnonzero(good),values):r[int(j)]=float(v)
        return r,float(np.mean(r)) if good.all() else None
    r,mean=score(pf,yf)
    keys=np.stack([np.repeat(run_index[ids],p.shape[1]),
                   (start_tr[ids,None]+np.arange(p.shape[1])).ravel()],axis=1)
    unique,inverse,counts=np.unique(keys,axis=0,return_inverse=True,return_counts=True)
    pu=np.zeros((len(unique),p.shape[-1]),dtype=float);yu=np.zeros_like(pu)
    np.add.at(pu,inverse,pf);np.add.at(yu,inverse,yf)
    pu/=counts[:,None];yu/=counts[:,None]
    if np.isfinite(yf).all():assert np.allclose(yu[inverse],yf,atol=1e-6)
    ru,umean=score(pu,yu)
    return {'mean_r':mean,'per_dimension_r':r,'n_windows':len(ids),
            'unique_timepoint_mean_r':umean,'unique_timepoint_per_dimension_r':ru,
            'n_unique_timepoints':len(unique)}
