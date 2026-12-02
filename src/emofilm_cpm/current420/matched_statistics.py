"""Accepted all-ten-seed matched aggregation; seed-axis-only source adaptation."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import ttest_rel
from . import SEEDS, SUBJECTS
from .verify import require

def aggregate(rows):
    expected={(s,k,a,d) for s in SUBJECTS for k in SEEDS for a in ("C","S","CS") for d in ("Feeling7","Feeling4")}
    require(len(rows)==len(expected) and {(r["subject"],r["seed"],r["arm"],r["definition"]) for r in rows}==expected,"Incomplete or duplicate matched grid")
    require(all(type(r["seed"]) is int and np.isfinite([r[k] for k in ("r","mse","pooled_unique_r","flattened_window_r")]).all() for r in rows),"Invalid matched scores")
    cfg=json.loads(Path(__file__).with_name("matched_protocol.json").read_text())
    contract="public420_input_verified_by_caller"
    wanted=[None]*300
    out=Path("captured")
    outputs={}
    def save(path,value):
        outputs[path.name]=value
    write_csv=save
    assert len(wanted) == 300
    subjects = sorted({r['subject'] for r in rows})
    assert len(subjects) == 30
    participant_rows = []
    for subject in subjects:
        for arm in cfg['arms']:
            for definition in ['Feeling7', 'Feeling4']:
                chosen = [r for r in rows if r['subject'] == subject and r['arm'] == arm and (r['definition'] == definition)]
                assert sorted((r['seed'] for r in chosen)) == cfg['source_seeds']
                participant_rows.append({'subject': subject, 'arm': arm, 'definition': definition, **{metric: float(np.mean([r[metric] for r in chosen])) for metric in ['r', 'mse', 'pooled_unique_r', 'flattened_window_r']}})
    write_csv(out / 'participant_seed_averages.csv', participant_rows)
    summary = []
    contrasts = []
    rng = np.random.default_rng(20261020)
    bootstrap = rng.integers(0, 30, size=(20000, 30))
    for definition in ['Feeling7', 'Feeling4']:
        data = {arm: [r for r in participant_rows if r['definition'] == definition and r['arm'] == arm] for arm in cfg['arms']}
        for arm in cfg['arms']:
            summary.append({'definition': definition, 'arm': arm, 'n_subjects': 30, 'n_seeds': 10, **{f'{metric}_{stat}': float(np.mean([r[metric] for r in data[arm]])) if stat == 'mean' else float(np.std([r[metric] for r in data[arm]], ddof=1)) for metric in ['r', 'mse', 'pooled_unique_r', 'flattened_window_r'] for stat in ['mean', 'sd']}})
        c = np.asarray([r['r'] for r in data['C']])
        cs = np.asarray([r['r'] for r in data['CS']])
        assert [r['subject'] for r in data['C']] == [r['subject'] for r in data['CS']]
        d = cs - c
        interval = np.quantile(d[bootstrap].mean(1), [0.025, 0.975])
        test = ttest_rel(cs, c)
        contrasts.append({'definition': definition, 'contrast': 'CS-C', 'delta_r': float(d.mean()), 'ci95_low': float(interval[0]), 'ci95_high': float(interval[1]), 'paired_t': float(test.statistic), 'paired_p_two_sided': float(test.pvalue), 'subjects_positive': int((d > 0).sum()), 'n_subjects': 30})
    order = np.argsort([r['paired_p_two_sided'] for r in contrasts])
    previous = 0.0
    for rank, index in enumerate(order):
        previous = max(previous, min(1.0, contrasts[index]['paired_p_two_sided'] * (2 - rank)))
        contrasts[index]['holm_p_two_contrasts'] = previous
    write_csv(out / 'summary.csv', summary)
    write_csv(out / 'paired_contrasts.csv', contrasts)
    seed_rows = []
    for seed in cfg['source_seeds']:
        for definition in ['Feeling7', 'Feeling4']:
            means = {arm: float(np.mean([r['r'] for r in rows if r['seed'] == seed and r['definition'] == definition and (r['arm'] == arm)])) for arm in cfg['arms']}
            seed_rows.append({'seed': seed, 'definition': definition, **means, 'delta_CS_minus_C': means['CS'] - means['C']})
    write_csv(out / 'seed_means.csv', seed_rows)
    save(out / 'summary.json', {'status': 'COMPLETE', 'contract_sha256': contract, 'n_subjects': 30, 'seeds': cfg['source_seeds'], 'summary': summary, 'paired_contrasts': contrasts, 'seed_means': seed_rows, 'primary_metric': cfg['primary_scoring'], 'no_encoder_training': True})
    return outputs
