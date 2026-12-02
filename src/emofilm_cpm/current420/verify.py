"""Validate the current saved results without training or bootstrap refitting."""
import argparse
import ast
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import SEEDS, SUBJECTS
from .policy import MAIN400, MAIN421


def require(value, message):
    if not value:
        raise ValueError(message)


def read_csv(path):
    return pd.read_csv(path, float_precision='round_trip')


def close(actual, expected, message):
    require(np.allclose(actual, expected, atol=2e-12, rtol=1e-10, equal_nan=False), message)


def grid(frame, columns, expected, name):
    require(not frame.duplicated(columns).any(), name + ': duplicate identities')
    require(set(frame[columns].itertuples(index=False, name=None)) == set(expected),
            name + ': incomplete or unexpected identities')


def check_means(root, name, conditions):
    folder = root / name
    folds = read_csv(folder / 'fold_metrics.csv')
    grid(folds, ['n_rois', 'condition', 'seed', 'subject'],
         ((r, c, s, p) for (r, c), s, p in product(conditions, SEEDS, SUBJECTS)), name)
    metrics = ['mean_r', 'unique_r']
    require(np.isfinite(folds[metrics]).all().all(), name + ': nonfinite scores')
    require((folds[metrics].abs() <= 1).all().all(), name + ': invalid correlations')
    participant = folds.groupby(['n_rois', 'condition', 'subject'])[metrics].mean().sort_index()
    saved = read_csv(folder / 'subject_metrics.csv').set_index(participant.index.names).sort_index()
    require(saved.index.equals(participant.index), name + ': participant identities')
    close(participant, saved[metrics], name + ': participant means')
    seeds = folds.groupby(['n_rois', 'condition', 'seed'])[metrics].mean().sort_index()
    saved = read_csv(folder / 'seed_metrics.csv').set_index(seeds.index.names).sort_index()
    require(saved.index.equals(seeds.index), name + ': seed identities')
    close(seeds, saved[metrics], name + ': seed means')
    summary = read_csv(folder / 'condition_summary.csv')
    grid(summary, ['n_rois', 'condition', 'metric'],
         [(r,c,m) for r,c in conditions for m in metrics], name + ' summary')
    for row in summary.itertuples():
        values = participant.loc[(row.n_rois, row.condition), row.metric]
        seed_values = seeds.loc[(row.n_rois, row.condition), row.metric]
        half = stats.sem(values) * stats.t.ppf(.975, 29)
        require(row.n_subjects == 30 and row.n_seeds == 10, name + ': sample counts')
        close([row.mean,row.sd_subjects,row.sd_seeds,row.ci_low,row.ci_high],
              [values.mean(),values.std(ddof=1),seed_values.std(ddof=1),values.mean()-half,values.mean()+half],
              name + ': saved summary')
    pairs = read_csv(folder / 'paired_comparisons.csv')
    require(not pairs.duplicated(['label','metric']).any(), name + ': duplicate contrasts')
    for row in pairs.itertuples():
        a, b = ast.literal_eval(row.a), ast.literal_eval(row.b)
        av = participant.loc[a, row.metric].reindex(SUBJECTS).to_numpy()
        bv = participant.loc[b, row.metric].reindex(SUBJECTS).to_numpy()
        delta = av-bv
        result = stats.ttest_rel(av,bv)
        half = stats.sem(delta)*stats.t.ppf(.975,29)
        close([row.delta,row.t,row.p_raw,row.ci_low,row.ci_high,row.dz],
              [delta.mean(),result.statistic,result.pvalue,delta.mean()-half,delta.mean()+half,delta.mean()/delta.std(ddof=1)],
              name + ': saved paired test')
        require(row.df == 29 and row.subjects_positive == int((delta>0).sum()),name+': paired counts')
    if name == 'routes':
        for metric, group in pairs.groupby('metric'):
            require(len(group)==12,name+': incomplete Holm family')
            ix = np.argsort(group.p_raw.to_numpy())
            corrected = np.empty(12)
            corrected[ix] = np.minimum(1,np.maximum.accumulate(group.p_raw.to_numpy()[ix]*np.arange(12,0,-1)))
            close(group.p_holm,corrected,name+': Holm12')
    return len(folds)


def check_matched(root):
    folder=root/'matched'
    folds=read_csv(folder/'seed_subject_scores.csv')
    grid(folds,['seed','subject','arm','definition'],
         product(SEEDS,SUBJECTS,('C','S','CS'),('Feeling4','Feeling7')),'matched')
    metrics=['r','mse','pooled_unique_r','flattened_window_r']
    require(np.isfinite(folds[metrics]).all().all(),'matched: nonfinite metrics')
    participant=folds.groupby(['subject','arm','definition'])[metrics].mean().sort_index()
    saved=read_csv(folder/'participant_seed_averages.csv').set_index(participant.index.names).sort_index()
    require(saved.index.equals(participant.index),'matched: participant identities')
    close(participant,saved[metrics],'matched: participant means')
    for row in read_csv(folder/'summary.csv').to_dict('records'):
        values=participant.xs((row['arm'],row['definition']),level=('arm','definition'))
        require(row['n_seeds']==10 and row['n_subjects']==30,'matched: counts')
        for metric in metrics:
            close([row[metric+'_mean'],row[metric+'_sd']],
                  [values[metric].mean(),values[metric].std(ddof=1)],'matched: summary')
    pairs=read_csv(folder/'paired_contrasts.csv')
    require(set(pairs.definition)=={'Feeling4','Feeling7'} and len(pairs)==2,'matched: Holm2 family')
    p=[]
    for row in pairs.itertuples():
        a=participant.xs(('CS',row.definition),level=('arm','definition')).r.reindex(SUBJECTS)
        b=participant.xs(('C',row.definition),level=('arm','definition')).r.reindex(SUBJECTS)
        t=stats.ttest_rel(a,b)
        close([row.delta_r,row.paired_t,row.paired_p_two_sided],[(a-b).mean(),t.statistic,t.pvalue],
              'matched: paired test')
        p.append(t.pvalue)
    order=np.argsort(p);adjusted=np.empty(2)
    adjusted[order]=np.minimum(1,np.maximum.accumulate(np.array(p)[order]*[2,1]))
    close(pairs.holm_p_two_contrasts,adjusted,'matched: Holm2')
    return len(folds)


def check_remaining(root):
    features=read_csv(root/'feeling_features/fold_feature_scores.csv')
    expected=[]
    for roi,width,route,seed,subject in product((400,421),(4,7),('skip','noskip'),SEEDS,SUBJECTS):
        indices=(25,26,29,30) if width==4 else range(25,32)
        expected.extend((roi,f'feeling{width}_{route}',seed,subject,i) for i in indices)
    grid(features,['n_rois','condition','seed','subject','feature_index'],expected,'Feeling features')
    keys=['n_rois','condition','feature_index','feature','seed']
    seed_features=features.groupby(keys).r.mean().sort_index()
    saved=read_csv(root/'feeling_features/seed_feature_scores.csv').set_index(keys).sort_index()
    require(seed_features.index.equals(saved.index),'Feeling feature identities')
    close(seed_features,saved.mean_r,'Feeling seed means')
    for row in read_csv(root/'feeling_features/feature_summary.csv').itertuples():
        a=seed_features.loc[(row.n_rois,row.condition,row.feature_index,row.feature)]
        require(len(a)==10 and row.n_seeds==10,'Feeling feature seed count')
        close([row.mean_r,row.sd_seeds],[a.mean(),a.std(ddof=1)],'Feeling feature summary')
    mean=read_csv(root/'mean_ablation/reliance_fold_metrics.csv')
    grid(mean,['n_rois','condition','seed','subject','component'],
         product((400,421),('feeling4_noskip','feeling7_noskip'),SEEDS,SUBJECTS,
                 ('Appraisal','Expression','Action','Physiology')),'mean ablation')
    close(mean.intact_r-mean.ablated_r,mean.delta_r,'mean ablation: deltas')
    subjects=mean.groupby(['n_rois','condition','subject','component']).delta_r.mean()
    for row in read_csv(root/'mean_ablation/reliance_summary.csv').itertuples():
        a=subjects.xs((row.n_rois,row.condition,row.component),level=('n_rois','condition','component'))
        close([row.mean_delta,row.sd_subjects],[a.mean(),a.std(ddof=1)],'mean ablation: summary')
    for name in ('reconstruction','component_pool'):
        seeds=read_csv(root/name/'seed_metrics.csv')
        neural=seeds[seeds.source=='neural']
        require(set(neural.seed)==set(SEEDS),name+': seeds')
        require(not neural.duplicated(['target','method','seed']).any(),name+': duplicate seeds')
        require(neural.groupby(['target','method']).seed.nunique().eq(10).all(),name+': incomplete seed grid')
        films=read_csv(root/name/'film_metrics.csv')
        summary=read_csv(root/name/'condition_summary.csv')
        for row in summary.itertuples():
            a=films[(films.source==row.source)&(films.target==row.target)&(films.method==row.method)][row.metric]
            require(len(a)==14,name+': film count')
            if name == 'reconstruction':
                require(row.n_films==14,name+': saved film count')
            half=stats.sem(a)*stats.t.ppf(.975,13)
            close([row.mean,row.ci_low,row.ci_high],[a.mean(),a.mean()-half,a.mean()+half],name+': summary')
    temporal_folds=read_csv(root/'temporal/fold_metrics.csv')
    grid(temporal_folds,['n_rois','condition','seed','subject','k'],
         product((400,421),('full_cpm','feeling4_skip','feeling4_noskip','feeling7_skip','feeling7_noskip'),
                 SEEDS,SUBJECTS,(1,5,10,20,40)),'temporal')
    temp=read_csv(root/'temporal/seed_metrics.csv')
    keys=['n_rois','condition','seed','k']
    expected_means=temporal_folds.groupby(keys).mean_r.mean().sort_index()
    saved=temp.set_index(keys).sort_index()
    require(expected_means.index.equals(saved.index),'Temporal seed identities')
    close(expected_means,saved.mean_r,'Temporal seed means')
    for row in read_csv(root/'temporal/summary.csv').itertuples():
        a=temp[(temp.n_rois==row.n_rois)&(temp.condition==row.condition)&(temp.k==row.k)]
        require(len(a)==10 and set(a.seed)==set(SEEDS),'temporal: seed coverage')
        close([row.mean,row.std],[a.mean_r.mean(),a.mean_r.std(ddof=1)],'temporal: summary')
    return {'mean_ablation_folds':len(mean)//4,'temporal_seed_rows':len(temp),
            'temporal_fold_scores':len(temporal_folds),'feeling_feature_scores':len(features)}


def verify(repo):
    repo=Path(repo).resolve()
    manifest=json.loads((repo/'provenance/submission420.json').read_text())
    require(manifest['runs']==420 and manifest['seeds']==list(SEEDS),'Wrong submission release')
    root=repo/'reference/420'
    require(len({r['path'] for r in manifest['files']})==len(manifest['files']),'Duplicate manifest path')
    for row in manifest['files']:
        path=root/row['path']
        require(path.resolve().is_relative_to(root) and not path.is_symlink(),'Unsafe result path')
        data=path.read_bytes()
        require(len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256'],
                'Result SHA mismatch: '+row['path'])
        if 'rows' in row: require(len(read_csv(path))==row['rows'],'Row count mismatch: '+row['path'])
    for row in manifest['source_modules']:
        require(hashlib.sha256((repo/row['path']).read_bytes()).hexdigest()==row['sha256'],
                'Source SHA mismatch: '+row['path'])
    runs=read_csv(root/'cohort/runs.csv')
    require(len(runs)==420 and runs.run_id.nunique()==420 and runs.subject.nunique()==30
            and runs.film.nunique()==14 and runs.n_windows.sum()==42539,'Wrong 420-run cohort')
    require(runs.groupby('subject').film.nunique().eq(14).all(),'Incomplete films per participant')
    main=[(400,c) for c in MAIN400]+[(421,c) for c in MAIN421]
    routes=list(product((400,421),[c+'_'+r for c in ('appraisal','expression','action','physiology','feeling4','feeling7') for r in ('skip','noskip')]))
    result=dict(status='PASS',runs=420,seeds=list(SEEDS),files=len(manifest['files']),
                main_folds=check_means(root,'main',main),route_folds=check_means(root,'routes',routes),
                matched_score_rows=check_matched(root),**check_remaining(root),
                scope='File identity, exact grids and saved-score arithmetic; no training or new bootstrap inference')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'),help='Repository checkout')
    args=parser.parse_args()
    print(json.dumps(verify(args.root),indent=2))


if __name__=='__main__': main()
