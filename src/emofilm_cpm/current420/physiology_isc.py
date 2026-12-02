"""Scientific definitions from physiology_isc_validation_20261109/analyze.py; see provenance/submission420.json."""
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path
import time
from .atomic import sha256 as sha
from .atomic import write_json
ROOT=None
tracked={}
NBOOT, NSHIFT, SEED, TR = 10000, 9999, 20261109, 1.3

def out_csv(name,rows):
    pd.DataFrame(rows).to_csv(ROOT/name,index=False)

def save_json(name,value):
    write_json(ROOT/name,value)


FEATURES = ['hr', 'hrv_rmssd', 'hrv_sdnn', 'breathing_rate']

TARGETS = ['Muscle', 'Heartrate', 'Throat', 'Stomach', 'Warm']

WINDOWS = [10, 30, 60]

LAGS = [-10., -7.5, -5., -2.5, 0., 2.5, 5., 7.5, 10.]

def z(r):
    return np.arctanh(np.clip(r, -1 + 1e-12, 1 - 1e-12))

def interp(t, x, q):
    """Linear interpolation only between adjacent finite samples."""
    t, x, q = np.asarray(t), np.asarray(x), np.asarray(q)
    assert np.all(np.diff(t) > 0)
    if x.ndim == 1:
        return np.interp(q, t, x, left=np.nan, right=np.nan)
    return np.column_stack([interp(t, x[:, j], q) for j in range(x.shape[1])])

def corr(x, y, min_n=60, coverage=.8):
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < min_n or n < coverage * len(x):
        return np.nan, n
    a, b = x[m] - x[m].mean(), y[m] - y[m].mean()
    den = np.sqrt(a @ a * (b @ b))
    return (float(np.clip(a @ b / den, -1, 1)) if den > 1e-20 else np.nan), n

def circular_corr(x, y):
    """All r(x[t], y[(t+k) mod N]), recomputing means on valid support."""
    assert np.isfinite(y).all()
    mask = np.isfinite(x).astype(float)
    n = mask.sum()
    if n < 60 or n < .8 * len(x):
        return np.full(len(x), np.nan)
    a = np.nan_to_num(x)
    cc = lambda u, v: np.fft.irfft(np.conj(np.fft.rfft(u)) * np.fft.rfft(v), n=len(x))
    sx, sxx = a.sum(), (a * a).sum()
    sy, syy, sxy = cc(mask, y), cc(mask, y*y), cc(a, y)
    den = np.sqrt(np.maximum(0, (sxx - sx*sx/n) * (syy - sy*sy/n)))
    return np.clip(np.divide(sxy-sx*sy/n, den, out=np.full(len(x), np.nan), where=den>1e-20), -1, 1)

def bootstrap_summary(subject_z, counts):
    good=np.isfinite(subject_z)
    boots=(counts@np.nan_to_num(subject_z))/(counts@good)
    obs=np.tanh(np.nanmean(subject_z,axis=0))
    lo,hi=np.quantile(np.tanh(boots),[.025,.975],axis=0)
    return obs,lo,hi

def analyze(stored,annotations,subjects,films):
    rng=np.random.default_rng(SEED)
    draws=rng.integers(0,30,(NBOOT,30)); counts=np.array([np.bincount(d,minlength=30) for d in draws])
    np.save(ROOT/'bootstrap_subject_ids.npy',draws)
    sid={s:i for i,s in enumerate(subjects)}; fi={f:i for i,f in enumerate(films)}
    pairs_i,pairs_j=np.triu_indices(30,1)
    pair_weights=counts[:,pairs_i]*counts[:,pairs_j]
    direct=np.full((14,30,20),np.nan)
    sensitivity=np.full((3,9,14,30,20),np.nan)
    isc=np.full((4,14,4,435),np.nan)
    isc_rows=[]; direct_rows=[]; sens_rows=[]; coverage_rows=[]; shifts_by_film=[]
    null_total=np.zeros((NSHIFT,30,20)); null_n=np.zeros_like(null_total)
    for f,film in enumerate(films):
        rs=[r for r in stored.values() if r['film']==film]
        at, av=annotations[film]
        end=min(min(r['duration'] for r in rs),float(at[-1]))
        grid=np.arange(0,end+1e-8,TR); grid=grid[(grid>=5)&(grid<=end-5)]
        common=grid[(grid>=40)&(grid<=end-40)]
        y=interp(at,av,grid); yc=interp(at,av,common)
        assert np.isfinite(y).all() and np.isfinite(yc).all()
        x=np.full((30,len(grid),4),np.nan)
        xs=np.full((3,9,30,len(common),4),np.nan)
        for r in rs:
            s=sid[r['subject']]
            x[s]=interp(r['time'],r['values'][10],grid)
            for widx,w in enumerate(WINDOWS):
                for lidx,lag in enumerate(LAGS): xs[widx,lidx,s]=interp(r['time'],r['values'][w],common+lag)
        common_mask=np.isfinite(xs).all(axis=(0,1))
        xs=np.where(common_mask[None,None,:,:,:],xs,np.nan)
        minshift=int(np.ceil(60/TR)); eligible=np.arange(minshift,len(grid)-minshift+1)
        assert len(eligible)>0
        shifts=rng.choice(eligible,size=NSHIFT); shifts_by_film.append(shifts)
        for s,subject in enumerate(subjects):
            for j,feature in enumerate(FEATURES):
                coverage_rows.append(dict(film=film,subject=subject,feature=feature,
                    included_run=any(r['subject']==subject for r in rs),primary_grid_n=len(grid),
                    primary_finite_n=int(np.isfinite(x[s,:,j]).sum()),common_grid_n=len(common),
                    common_finite_n=int(common_mask[s,:,j].sum()),primary_start_s=float(grid[0]),
                    primary_end_s=float(grid[-1]),common_start_s=float(common[0]),common_end_s=float(common[-1])))
                for t,target in enumerate(TARGETS):
                    col=j*5+t
                    r,n=corr(x[s,:,j],y[:,t]); direct[f,s,col]=z(r)
                    direct_rows.append(dict(film=film,subject=subject,feature=feature,target=target,r=r,n=n))
                    if np.isfinite(r):
                        all_r=circular_corr(x[s,:,j],y[:,t])
                        assert abs(all_r[0]-r)<2e-10
                        nz=z(all_r[shifts]); good=np.isfinite(nz)
                        null_total[:,s,col]+=np.nan_to_num(nz);null_n[:,s,col]+=good
                    for wi,w in enumerate(WINDOWS):
                        for li,lag in enumerate(LAGS):
                            sr,sn=corr(xs[wi,li,s,:,j],yc[:,t]); sensitivity[wi,li,f,s,col]=z(sr)
                            sens_rows.append(dict(window_s=w,lag_s=lag,film=film,subject=subject,
                                feature=feature,target=target,r=sr,n=sn))
        for scope,arr in enumerate([x,*[xs[wi,4] for wi in range(3)]]):
            for j,feature in enumerate(FEATURES):
                for p,(a,b) in enumerate(zip(pairs_i,pairs_j)):
                    r,n=corr(arr[a,:,j],arr[b,:,j]);isc[scope,f,j,p]=z(r)
                    isc_rows.append(dict(scope=['primary10','common10','common30','common60'][scope],
                        film=film,feature=feature,subject1=subjects[a],subject2=subjects[b],r=r,n=n))
        print(f'CORRELATED {film}: {len(rs)} runs, primary {len(grid)}, common {len(common)} points',flush=True)
    np.savez_compressed(ROOT/'analysis_arrays.npz',primary_direct_z=direct,sensitivity_z=sensitivity,isc_z=isc)
    np.save(ROOT/'circular_shift_indices.npy',np.stack(shifts_by_film,axis=1))
    out_csv('coverage.csv',coverage_rows);out_csv('isc_pairs.csv',isc_rows)
    out_csv('direct_participant_film.csv',direct_rows);out_csv('sensitivity_participant_film.csv',sens_rows)
    isc_summary=[];isc_film=[]
    for sc,scope in enumerate(['primary10','common10','common30','common60']):
        for j,feature in enumerate(FEATURES):
            zz=isc[sc,:,j,:];good=np.isfinite(zz)
            boot=(pair_weights@np.nan_to_num(zz).T)/(pair_weights@good.T)
            for f,film in enumerate(films):
                lo,hi=np.quantile(np.tanh(boot[:,f]),[.025,.975])
                isc_film.append(dict(scope=scope,film=film,feature=feature,r=np.tanh(np.nanmean(zz[f])),
                    ci_low=lo,ci_high=hi,n_pairs=int(good[f].sum()),n_subjects=len(set(np.r_[pairs_i[good[f]],pairs_j[good[f]]]))))
            br=np.tanh(np.nanmean(boot,axis=1));lo,hi=np.quantile(br,[.025,.975])
            isc_summary.append(dict(scope=scope,feature=feature,r=np.tanh(np.nanmean(np.nanmean(zz,axis=1))),
                ci_low=lo,ci_high=hi,n_films=int(np.isfinite(zz).any(axis=1).sum()),n_subjects=30))
    out_csv('isc_summary.csv',isc_summary);out_csv('isc_by_film.csv',isc_film)
    primary_subject=np.nanmean(direct,axis=0)
    obs,lo,hi=bootstrap_summary(primary_subject,counts)
    null_subject=np.divide(null_total,null_n,out=np.full_like(null_total,np.nan),where=null_n>0)
    null_r=np.tanh(np.nanmean(null_subject,axis=1));np.save(ROOT/'primary_annotation_null_r.npy',null_r)
    rawp=(1+(np.abs(null_r)>=np.abs(obs)).sum(axis=0))/(NSHIFT+1)
    order=np.argsort(rawp);holm=np.empty(20);holm[order]=np.minimum(1,np.maximum.accumulate(rawp[order]*np.arange(20,0,-1)))
    direct_summary=[];subject_rows=[];film_rows=[];loo=[];sens_summary=[]
    for col in range(20):
        j,t=divmod(col,5);base=dict(feature=FEATURES[j],target=TARGETS[t])
        direct_summary.append(dict(**base,r=obs[col],ci_low=lo[col],ci_high=hi[col],
            temporal_shift_p=rawp[col],temporal_shift_p_holm20=holm[col],
            n_subjects=int(np.isfinite(primary_subject[:,col]).sum()),n_runs=int(np.isfinite(direct[:,:,col]).sum())))
        for s,sub in enumerate(subjects):subject_rows.append(dict(**base,subject=sub,r=np.tanh(primary_subject[s,col]),n_films=int(np.isfinite(direct[:,s,col]).sum())))
        for f,film in enumerate(films):
            film_rows.append(dict(**base,film=film,r=np.tanh(np.nanmean(direct[f,:,col])),n_subjects=int(np.isfinite(direct[f,:,col]).sum())))
            zz=np.nanmean(np.delete(direct[:,:,col],f,axis=0),axis=0)
            loo.append(dict(**base,omitted_film=film,r=np.tanh(np.nanmean(zz))))
    for wi,w in enumerate(WINDOWS):
        for li,lag in enumerate(LAGS):
            sz=np.nanmean(sensitivity[wi,li],axis=0);ob,low,high=bootstrap_summary(sz,counts)
            for col in range(20):
                j,t=divmod(col,5)
                sens_summary.append(dict(window_s=w,lag_s=lag,feature=FEATURES[j],target=TARGETS[t],
                    r=ob[col],ci_low=low[col],ci_high=high[col],n_subjects=int(np.isfinite(sz[:,col]).sum()),
                    n_runs=int(np.isfinite(sensitivity[wi,li,:,:,col]).sum())))
    out_csv('direct_summary.csv',direct_summary);out_csv('direct_by_subject.csv',subject_rows)
    out_csv('direct_by_film.csv',film_rows);out_csv('direct_leave_one_film_out.csv',loo)
    out_csv('sensitivity_summary.csv',sens_summary)
    looisc=[]
    for j,ftr in enumerate(FEATURES):
        for f,film in enumerate(films):
            looisc.append(dict(feature=ftr,omitted_film=film,r=np.tanh(np.nanmean(np.nanmean(np.delete(isc[0,:,j,:],f,axis=0),axis=1)))))
    out_csv('isc_leave_one_film_out.csv',looisc)
    for path,rec in tracked.items():
        st=Path(path).stat();assert (st.st_size,st.st_mtime_ns)==(rec['size_bytes'],rec['mtime_ns'])
    out_csv('consumed_inputs.csv',list(tracked.values()))
    save_json('completion.json',dict(status='COMPUTED_PARENT_CHECKS_PASSED',finished_epoch=time.time(),
        verified_runs=402,subjects=30,films=14,primary_annotation_tests=20,bootstrap_draws=NBOOT,
        circular_shift_draws=NSHIFT,independent_review='PENDING',shared_document_modified=False,
        outputs={p.name:sha(p) for p in ROOT.iterdir() if p.is_file() and p.name not in ('completion.json','run.log')},
        warnings=['Intervals are pointwise and conditional on the 14 films.',
            'Circular shifts assume approximate stationarity; no mechanism/equivalence claim.',
            'Participant ISC is not a test-retest reliability coefficient or a noise ceiling.']))
