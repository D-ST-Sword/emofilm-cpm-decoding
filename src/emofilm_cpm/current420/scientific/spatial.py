"""Scientific definitions from src/analysis420/vendor/alignment/recompute_cpu.py; see provenance/submission420.json."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.stats import rankdata, spearmanr, friedmanchisquare, ttest_rel
from sklearn.linear_model import RidgeCV
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from .common import correlation
from ..atomic import write_json
from ..kernels import groups
GROUPS={k.capitalize():v for k,v in groups().items()}

class Accumulator:
    def __init__(self, p=37, q=421):
        self.n = 0
        self.sx, self.sy = np.zeros(p), np.zeros(q)
        self.xx, self.yy, self.xy = np.zeros(p), np.zeros(q), np.zeros((p, q))

    def add(self, x, y):
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        assert len(x) == len(y) and np.isfinite(x).all() and np.isfinite(y).all()
        self.n += len(x)
        self.sx += x.sum(0)
        self.sy += y.sum(0)
        self.xx += (x*x).sum(0)
        self.yy += (y*y).sum(0)
        self.xy += x.T @ y

    def result(self):
        cov = self.xy - np.outer(self.sx, self.sy)/self.n
        den = np.sqrt(np.maximum(self.xx-self.sx**2/self.n, 0)[:, None] *
                      np.maximum(self.yy-self.sy**2/self.n, 0)[None, :])
        assert (den > 0).all()
        return np.clip(cov/den, -1, 1)

def clustering(sim, name, features, out):
    cpm = np.concatenate([np.full(len(ix), i) for i, ix in enumerate(GROUPS.values())])
    cosine_dist = np.maximum(1 - (sim+sim.T)/2, 0)
    np.fill_diagonal(cosine_dist, 0)
    reports = []
    # Preserve the old implementation for attribution, and separately supply
    # the Euclidean metric required by Ward. Never silently conflate them.
    for method, dist in [("legacy_ward_1_minus_similarity", cosine_dist),
                         ("ward_euclidean_normalized_profiles", np.sqrt(2*cosine_dist))]:
        z = linkage(squareform(dist, checks=True), method="ward")
        np.save(out/f"{name}_{method}_linkage.npy", z)
        labels = {"feature": features}
        for k in range(2, 11):
            lab = fcluster(z, k, criterion="maxclust")
            labels[f"k{k}"] = lab
            reports.append({"source": name, "method": method, "k": k,
                            "silhouette": float(silhouette_score(dist, lab, metric="precomputed")),
                            "ARI_CPM": float(adjusted_rand_score(cpm, lab))})
        pd.DataFrame(labels).to_csv(out/f"{name}_{method}_labels.csv", index=False)
    return reports

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--skip-ridge", action="store_true")
    args = ap.parse_args()
    root = args.root
    out = root/"results/cpu"
    out.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(root/"manifests/runs.csv")
    columns = json.loads((root/"manifests/columns.json").read_text())
    m414 = json.loads((root/"sources/source414_metadata.json").read_text())
    m421 = json.loads((root/"sources/source421_metadata.json").read_text())
    roi_names = m414["roi_labels"] + m421["added_roi_labels"]
    modes = ["event_only", "hrf_unfiltered", "hrf_matched_filter"]
    accum = {m: Accumulator() for m in modes}
    subject_accum = {s: Accumulator() for s in sorted(set(runs.subject))}
    ann, ann_subjects = [], []
    first_check = None
    for i, r in enumerate(runs.to_dict("records")):
        with np.load(root/r["data"]) as d:
            x = d["fmri"]
            y, mask = d["annotation"], d["annotation_valid"]
            ann.append(y[mask])
            ann_subjects.append(r["subject"])
            hm = d["spatial_valid"]
            accum["event_only"].add(y[mask, :37], x[mask])
            accum["hrf_unfiltered"].add(d["hrf"][hm, :37], x[hm])
            accum["hrf_matched_filter"].add(d["hrf_filtered"][hm, :37], x[hm])
            subject_accum[r["subject"]].add(d["hrf_filtered"][hm, :37], x[hm])
            if first_check is None:
                a = Accumulator()
                a.add(d["hrf_filtered"][hm, :37], x[hm])
                direct = correlation(d["hrf_filtered"][hm, :37], x[hm])
                first_check = float(np.max(np.abs(a.result()-direct)))
                assert first_check < 1e-10
        if i % 50 == 0:
            print(f"Spatial accumulation {i+1}/{len(runs)}", flush=True)
    all_cluster, profiles, subjects = [], {}, []
    for mode, a in accum.items():
        r = a.result()
        np.save(out/f"{mode}_feature_roi_correlations.npy", r)
        pd.DataFrame(r, index=columns[:37], columns=roi_names).to_csv(out/f"{mode}_feature_roi_correlations.csv")
        comp = np.stack([np.abs(r[ix]).mean(0) for ix in GROUPS.values()], axis=1)
        profiles[mode] = comp
        table = pd.DataFrame(comp, columns=list(GROUPS))
        table.insert(0, "roi", roi_names)
        table.to_csv(out/f"{mode}_component_profiles.csv", index=False)
        table.iloc[400:].to_csv(out/f"{mode}_extended21_profiles.csv", index=False)
        pct = np.stack([(rankdata(comp[:, j])-1)/(len(comp)-1)*100 for j in range(5)], axis=1)
        pd.DataFrame(pct, index=roi_names, columns=list(GROUPS)).to_csv(out/f"{mode}_within_component_percentiles.csv")
        normalized = r[:, :400] / np.linalg.norm(r[:, :400], axis=1, keepdims=True)
        sim = np.clip(normalized @ normalized.T, -1, 1)
        np.fill_diagonal(sim, 1)
        all_cluster.extend(clustering(sim, mode, columns[:37], out))
        sets = [set(np.argsort(comp[:400, j])[-20:]) for j in range(5)]
        top_rows = []
        for j, component in enumerate(GROUPS):
            other = set.union(*(sets[k] for k in range(5) if k != j))
            for rank, k in enumerate(np.argsort(comp[:400, j])[::-1][:20], 1):
                top_rows.append({"component": component, "rank": rank, "roi_index": int(k),
                                 "roi": roi_names[k], "mean_abs_r": comp[k, j], "unique_top20": k not in other})
        pd.DataFrame(top_rows).to_csv(out/f"{mode}_top20_cortical.csv", index=False)
        pd.DataFrame(spearmanr(comp[:400]).statistic, index=list(GROUPS), columns=list(GROUPS)).to_csv(
            out/f"{mode}_component_profile_spearman.csv")
    for subject, a in subject_accum.items():
        r = a.result()
        np.save(out/f"subject_{subject}_feature_roi_correlations.npy", r)
        for j, component in enumerate(GROUPS):
            score = np.abs(r[GROUPS[component]]).mean(0)
            subjects.extend({"subject": subject, "roi": roi_names[k], "component": component,
                             "mean_abs_r": score[k]} for k in range(421))
    pd.DataFrame(subjects).to_csv(out/"subject_component_profiles.csv", index=False)
    annotation = np.concatenate(ann)
    unique = np.concatenate([np.load(p)["values"] for p in sorted((root/"sources/ratings").glob("*.npz"))])
    for name, values in [("matched_runs", annotation), ("unique_films_1hz", unique)]:
        corr = correlation(values[:, :37], values[:, 37:])
        pd.DataFrame(corr, index=columns[:37], columns=columns[37:]).to_csv(out/f"{name}_feature_emotion.csv")
        top = []
        component_names = [c for c, ix in GROUPS.items() for _ in ix]
        for e in range(13):
            for rank, j in enumerate(np.argsort(np.abs(corr[:, e]))[::-1][:5], 1):
                top.append({"emotion": columns[e+37], "rank": rank, "feature": columns[j],
                            "component": component_names[j], "r": corr[j, e]})
        pd.DataFrame(top).to_csv(out/f"{name}_top5_features.csv", index=False)
        sim = correlation(values[:, :37], values[:, :37])
        np.fill_diagonal(sim, 1)
        all_cluster.extend(clustering(sim, f"behavior_{name}", columns[:37], out))
    pd.DataFrame(all_cluster).to_csv(out/"clustering_metrics.csv", index=False)
    write_json(root/"reports/spatial_validation.json", {
        "first_run_accumulator_vs_independent_centered_formula_max_error": first_check,
        "sample_counts": {k: a.n for k, a in accum.items()},
        "unique_annotation_samples": len(unique),
        "methods_saved_separately": modes,
        "not_yet_manuscript_results": True})
    print("Spatial, feature-emotion, and clustering complete", flush=True)
    if args.skip_ridge:
        return
    fold_list = json.loads((root/"manifests/folds.json").read_text())
    by_subject = {s: np.concatenate([a for a, sid in zip(ann, ann_subjects) if sid == s]).astype(np.float64)
                  for s in subject_accum}
    ridge_rows, detail = [], []
    for f in fold_list:
        train = np.concatenate([by_subject[s] for s in f["train"]])
        test = by_subject[f["test"]]
        for component, target_ix in GROUPS.items():
            input_ix = [i for i in range(37) if i not in target_ix]
            sx, sy = StandardScaler(), StandardScaler()
            x, y = sx.fit_transform(train[:, input_ix]), sy.fit_transform(train[:, target_ix])
            xt, yt = sx.transform(test[:, input_ix]), sy.transform(test[:, target_ix])
            model = RidgeCV(alphas=[.01, .1, 1., 10., 100.])
            model.fit(x, y)
            pred = model.predict(xt)
            rs = np.diag(correlation(yt, pred))
            ridge_rows.append({"subject": f["test"], "component": component,
                               "mean_r": float(rs.mean()), "alpha": float(model.alpha_),
                               "n_train": len(x), "n_test": len(xt)})
            detail.extend({"subject": f["test"], "component": component, "feature": columns[j], "r": float(v)}
                          for j, v in zip(target_ix, rs))
        pd.DataFrame(ridge_rows).to_csv(out/"ridge_subject_results.csv", index=False)
        print(f"Ridge complete: {f['test']}", flush=True)
    pd.DataFrame(detail).to_csv(out/"ridge_feature_results.csv", index=False)
    df = pd.DataFrame(ridge_rows)
    summary = df.groupby("component").mean_r.agg(["mean", "std", "count"])
    summary.to_csv(out/"ridge_summary.csv")
    pivot = df.pivot(index="subject", columns="component", values="mean_r")
    friedman = friedmanchisquare(*(pivot[c] for c in GROUPS))
    comparisons = []
    for c in GROUPS:
        if c != "Feeling":
            t, p = ttest_rel(pivot.Feeling, pivot[c])
            comparisons.append({"comparison": f"Feeling - {c}", "t": float(t),
                                "p": float(p), "p_bonferroni": min(float(p)*4, 1),
                                "mean_difference": float((pivot.Feeling-pivot[c]).mean())})
    write_json(out/"ridge_stats.json", {"friedman_chi2": float(friedman.statistic),
                                      "friedman_p": float(friedman.pvalue), "comparisons": comparisons,
                                      "note": "Stimulus-locked label-space reconstruction; no new stimulus-generalization claim."})
    print("All CPU statistics complete", flush=True)
