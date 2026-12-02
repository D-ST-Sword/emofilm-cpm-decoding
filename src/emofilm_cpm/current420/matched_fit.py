"""Scientific definitions from src/analysis420/vendor/matched/worker.py; see provenance/submission420.json."""
import numpy as np
import torch
from .scientific.matched import seed_all, standardize_fit, TemporalReadout, deduplicate

def predict(model,x,device,guard,batch_size=128):
    model.eval()
    values=[]
    with torch.inference_mode():
        for offset in range(0,len(x),batch_size):
            guard.wait()
            values.append(model(x[offset:offset+batch_size].to(device)).cpu().numpy())
    return np.concatenate(values)

def selection_loss(pred,y,ids,run_index,start_tr):
    keys,p,t=deduplicate(pred,y,ids,run_index,start_tr)
    return float(np.mean([np.mean((p[keys[:,0]==rid]-t[keys[:,0]==rid])**2) for rid in np.unique(keys[:,0])]))

def fit_once(x,y,ids,train_mask,val_mask,run_index,start_tr,cfg,seed,arm,device,guard,epochs=None):
    seed_all(seed)
    mean,scale=standardize_fit(x[train_mask])
    xt=torch.from_numpy(((x[train_mask]-mean)/scale).astype(np.float32)).to(device)
    yt=torch.from_numpy(y[train_mask]).to(device)
    xv=torch.from_numpy(((x[val_mask]-mean)/scale).astype(np.float32)) if val_mask is not None else None
    model=TemporalReadout(x.shape[-1],cfg,seed,arm).to(device)
    seed_all(seed)
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    generator=torch.Generator().manual_seed(seed)
    history=[]
    best,best_epoch=float('inf'),0
    for epoch in range(1,(epochs or cfg['max_epochs'])+1):
        guard.wait(force=True)
        model.train()
        order=torch.randperm(len(xt),generator=generator).to(device)
        total=0.0
        for offset in range(0,len(xt),cfg['batch_size']):
            batch=order[offset:offset+cfg['batch_size']]
            optimizer.zero_grad(set_to_none=True)
            loss=torch.mean((model(xt[batch])-yt[batch])**2)
            assert torch.isfinite(loss), 'Non-finite loss'
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['clip_grad_norm'])
            optimizer.step()
            total+=float(loss.detach())*len(batch)
        entry={'epoch':epoch,'train_mse':total/len(xt)}
        if xv is not None:
            pred=predict(model,xv,device,guard,cfg['batch_size'])
            value=selection_loss(pred,y[val_mask],ids[val_mask],run_index,start_tr)
            entry['validation_equal_film_unique_mse']=value
            if value<best:
                best,best_epoch=value,epoch
            history.append(entry)
            if epoch-best_epoch>=cfg['patience']:
                break
        else:
            history.append(entry)
    return model,mean,scale,history,best_epoch
