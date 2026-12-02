"""Scientific definitions from src/followup420/mean_ablation.py; see provenance/submission420.json."""
import numpy as np
import pandas as pd
from scipy import stats
from . import mean_protocol as p
from .verify import require
from .kernels import definitions as scientific

def corr(prediction, truth):
    require(prediction.shape == truth.shape and prediction.ndim == 3, "Wrong scoring arrays")
    require(np.isfinite(prediction).all() and np.isfinite(truth).all(), "Nonfinite ablation arrays")
    return scientific("vendor/main/component_reliance.py", ["corr"], {"np": np}).corr(prediction, truth)

def reconstruct(model, x, ids, n_rois, device):
    """Exact source batching, float32 CPU mean and four independent replacements."""
    import contextlib
    import torch
    require(n_rois in (400, 421) and not getattr(model, "use_skip", True), "No-skip 400/421 model required")
    model.eval().requires_grad_(False)
    require(not any(m.training for m in model.modules()) and not any(v.requires_grad for v in model.parameters()),
            "Model is not fixed/eval")
    kernel = scientific("vendor/public/replay_ablation.py", ["test_mean", "mean_block"], {})

    def autocast():
        return torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else contextlib.nullcontext()

    parts, intact = [], []
    with torch.inference_mode():
        for begin in range(0, len(ids), 128):
            batch = torch.from_numpy(np.array(x[ids[begin:begin+128], :, :n_rois], copy=True)).to(device)
            with autocast():
                output = model(batch)
            require(output["non_feeling"].shape == (len(batch), 20, 30), "Wrong component layout")
            parts.append(output["non_feeling"].float().cpu())
            intact.append(output["feeling"].float().cpu().numpy())
        nf = torch.cat(parts)
        means = kernel.test_mean(nf)
        arrays = dict(non_feeling=nf.numpy(), intact=np.concatenate(intact))
        for name, (a, b) in p.SLICES.items():
            predictions = []
            for start in range(0, len(nf), 128):
                block = kernel.mean_block(nf, means, start, a, b)
                with autocast():
                    value = model.feeling_head(block.to(device))
                predictions.append(value.float().cpu().numpy())
            arrays[name] = np.concatenate(predictions)
    require(all(np.isfinite(a).all() for a in arrays.values()), "Nonfinite frozen-head output")
    return arrays, means.numpy()

def fold_metrics(arrays, saved, native_metrics):
    truth, intact = arrays["targets"], arrays["intact"]
    baseline = corr(intact, truth)
    r_error = float(np.max(np.abs(baseline - native_metrics["per_dimension_r"])))
    require(r_error < 5e-5 and intact.shape == saved.shape
            and np.allclose(intact, saved, atol=2e-4, rtol=1e-3), "Intact replay differs from NEW420 saved output")
    ablations = {}
    for name in p.SLICES:
        r = corr(arrays[name], truth)
        ablations[name] = dict(mean_r=float(r.mean()), per_dimension_r=r.tolist(),
                               delta_r=float(baseline.mean() - r.mean()))
    return dict(intact_r=float(baseline.mean()), intact_per_dimension_r=baseline.tolist(), ablations=ablations,
                baseline_max_abs_r_error=r_error,
                baseline_prediction_max_error=float(np.max(np.abs(intact - saved))))

def summarize(records):
    """Source summarize_reliance estimator with explicit complete Cartesian grid."""
    rows, seen = [], set()
    for record in records:
        t, subject = record["task"], record["subject"]
        key = (t["task_id"], subject)
        require(key not in seen, "Duplicate mean-ablation fold")
        seen.add(key)
        require(t["task_id"] == f"roi{t['n_rois']}_{t['condition']}_seed{t['seed']}"
                and type(t["seed"]) is int and t["seed"] in p.SEEDS, "Wrong ablation task identity")
        require(set(record["ablations"]) == set(p.SLICES), "Incomplete component replacements")
        for name, value in record["ablations"].items():
            require(np.isclose(record["intact_r"] - value["mean_r"], value["delta_r"], atol=1e-12)
                    and np.isclose(np.mean(value["per_dimension_r"]), value["mean_r"], atol=1e-12),
                    "Inconsistent ablation metric")
            rows.append(dict(n_rois=t["n_rois"], condition=t["condition"], seed=t["seed"], subject=subject,
                             component=name, intact_r=record["intact_r"], ablated_r=value["mean_r"], delta_r=value["delta_r"]))
    require(seen == {(task, subject) for task in p.ABLATION_TASK_IDS for subject in p.SUBJECTS},
            "Require all 1200 mean-ablation folds, all10 seeds/all30 subjects")
    df = pd.DataFrame(rows)
    require(np.isfinite(df[["intact_r", "ablated_r", "delta_r"]].to_numpy()).all(), "Nonfinite ablation metrics")
    sub = df.groupby(["n_rois", "condition", "subject", "component"])[["intact_r", "ablated_r", "delta_r"]].mean().reset_index()
    nboot, seed = p.BOOTSTRAP_ABLATION
    bootstrap = np.random.default_rng(seed).integers(0, 30, size=(nboot, 30))
    summaries, omnibus, contrasts = [], [], []
    for (roi, condition), group in sub.groupby(["n_rois", "condition"]):
        pivot = group.pivot(index="subject", columns="component", values="delta_r")[list(p.SLICES)].sort_index()
        require(pivot.shape == (30, 4), "Incomplete subject/component grid")
        a = pivot.to_numpy()
        ci = np.quantile(a[bootstrap].mean(axis=1), [.025, .975], axis=0)
        f = stats.friedmanchisquare(*(a[:, j] for j in range(4)))
        omnibus.append(dict(n_rois=roi, condition=condition, chi2=float(f.statistic), p=float(f.pvalue)))
        for j, name in enumerate(p.SLICES):
            summaries.append(dict(n_rois=roi, condition=condition, component=name, mean_delta=float(a[:, j].mean()),
                                  sd_subjects=float(a[:, j].std(ddof=1)), ci_low=float(ci[0, j]), ci_high=float(ci[1, j]),
                                  subjects_positive=int((a[:, j] > 0).sum()), subjects_largest=int((a[:, j] == a.max(axis=1)).sum())))
        raw = []
        for j, name in enumerate(list(p.SLICES)[:-1]):
            d = a[:, 3] - a[:, j]
            t, prob = stats.ttest_1samp(d, 0)
            bounds = np.quantile(d[bootstrap].mean(axis=1), [.025, .975])
            raw.append(dict(n_rois=roi, condition=condition, contrast="Physiology - " + name, delta=float(d.mean()),
                            ci_low=float(bounds[0]), ci_high=float(bounds[1]), t=float(t), p=float(prob)))
        order = np.argsort([r["p"] for r in raw])
        corrected = np.maximum.accumulate([raw[int(idx)]["p"] * (3-i) for i, idx in enumerate(order)])
        for idx, prob in zip(order, corrected):
            raw[int(idx)]["p_holm"] = float(min(1, prob))
        contrasts.extend(raw)
    tables = dict(reliance_fold_metrics=df, reliance_subject_metrics=sub, reliance_summary=pd.DataFrame(summaries),
                  reliance_friedman=pd.DataFrame(omnibus), reliance_planned_contrasts=pd.DataFrame(contrasts))
    for table in tables.values():
        require(np.isfinite(table.select_dtypes(include="number").to_numpy()).all(), "Undefined ablation statistic")
    return tables, dict(subject_indices=bootstrap)
