"""Prepare clock-verified physiology and CPU LOSO controls without GPU work."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from ._physiology_common import correlation, supported_interp, write_json


def ridge_loso(records, xkey, ykey, maskkey, roi_groups, out):
    subjects = sorted({r["subject"] for r in records})
    rows = []
    chunks = {}
    for s in subjects:
        recs = [r for r in records if r["subject"] == s]
        chunks[s] = (np.vstack([r[xkey][r[maskkey]] for r in recs]),
                     np.vstack([r[ykey][r[maskkey]] for r in recs]))
    for s in subjects:
        trainx = np.vstack([xy[0] for k, xy in chunks.items() if k != s])
        trainy = np.vstack([xy[1] for k, xy in chunks.items() if k != s])
        testx, testy = chunks[s]
        sy = StandardScaler().fit(trainy)
        ty = sy.transform(trainy)
        for name, indices in roi_groups.items():
            sx = StandardScaler().fit(trainx[:, indices])
            model = Ridge(alpha=1.).fit(sx.transform(trainx[:, indices]), ty)
            pred_z = model.predict(sx.transform(testx[:, indices])).reshape(-1, trainy.shape[1])
            pred = sy.inverse_transform(pred_z)
            rs = np.diag(correlation(testy, pred))
            for i, r in enumerate(rs):
                rows.append({"subject": s, "input": name, "target_index": i, "r": float(r),
                             "n_train": len(trainy), "n_test": len(testy)})
        print(xkey, s, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out, index=False)
    frame.groupby(["input", "target_index"]).r.agg(["mean", "std", "count"]).to_csv(out.with_name(out.stem+"_summary.csv"))


def prepare(root, verified_root):
    cfg = json.loads((root/"config/protocol.json").read_text())
    runs = pd.read_csv(root/"manifests/runs.csv")
    provenance = json.loads((verified_root/"reports/physio_trigger_validation_all399.json").read_text())
    verified = {r["run_id"]: r for r in provenance
                if r.get("physiology_status") == "SYNCHRONIZED_FROM_RAW_TIMESTAMPS_AND_TRIGGERS"}
    dst = root/"data/physiology"
    dst.mkdir(parents=True, exist_ok=True)
    folder = root/"data/windows"
    window_runs = np.load(folder/"run_index.npy")
    window_starts = np.load(folder/"start_tr.npy")
    n, t = len(window_runs), cfg["decoding"]["sequence_length"]
    win = np.lib.format.open_memmap(folder/"physiology.npy", mode="w+", dtype="float32", shape=(n, t, 4))
    win[:] = np.nan
    accepted, exclusions, records = [], [], []
    delay = cfg["decoding"]["bold_delay_trs"]*cfg["tr_seconds"]
    for ri, row in enumerate(runs.to_dict("records")):
        rid = row["run_id"]
        if rid not in verified:
            exclusions.append(rid)
            continue
        with np.load(verified_root/f"data/physiology_verified/{rid}.npz") as p:
            phys = np.column_stack([p[k] for k in ["hr", "hrv_rmssd", "hrv_sdnn", "breathing_rate"]])
        with np.load(root/row["data"]) as d:
            scan = d["scan_time_s"]
            assert len(phys) == len(scan)
            # The retained feature extractor centers its 10-second windows at TR/2.
            centers = scan+row["tr"]/2
            same_time = supported_interp(centers, phys, scan)
            lagged = supported_interp(centers, phys, scan-delay)
            raw_mask = d["annotation_valid"] & np.isfinite(same_time).all(1)
            lag_mask = d["decoder_valid"] & np.isfinite(lagged).all(1)
            np.savez_compressed(dst/f"{rid}.npz", simultaneous=same_time.astype("float32"),
                                decoder_aligned=lagged.astype("float32"), simultaneous_valid=raw_mask,
                                decoder_valid=lag_mask)
            ids = np.flatnonzero(window_runs == ri)
            ix = window_starts[ids, None]+np.arange(t)
            win[ids] = lagged[ix]
            good = lag_mask[ix].all(1)
            accepted.extend(ids[good].tolist())
            records.append({"subject": row["subject"], "phys": same_time,
                            "perceived": d["annotation"][:, 32:37], "fmri": d["fmri"][:, :400],
                            "lag_hr": lagged[:, :1], "raw_mask": raw_mask, "lag_mask": lag_mask,
                            "lag_phys": lagged})
    win.flush()
    accepted = np.array(sorted(accepted), dtype=np.int64)
    np.save(root/"manifests/physiology_matched_windows.npy", accepted)
    assert np.isfinite(win[accepted]).all()
    scaler_reports = []
    for fold in json.loads((root/"manifests/folds.json").read_text()):
        chunks = [r["lag_phys"][r["lag_mask"]] for r in records if r["subject"] in fold["train"]]
        scaler = StandardScaler().fit(np.vstack(chunks))
        scaler_reports.append({"test_subject": fold["test"], "mean": scaler.mean_.tolist(),
                               "scale": scaler.scale_.tolist(), "n_samples": int(scaler.n_samples_seen_)})
    write_json(root/"manifests/physiology_scalers.json", scaler_reports)
    out = root/"results/physiology_cpu"
    out.mkdir(parents=True, exist_ok=True)
    ridge_loso(records, "phys", "perceived", "raw_mask", {"measured_physiology": list(range(4))},
               out/"measured_to_perceived.csv")
    labels = pd.read_csv(root/"sources/Schaefer2018_400Parcels_17Networks_order.txt", sep="\t", header=None)
    assert len(labels) == 400
    names = labels.iloc[:, 1].astype(str).tolist()
    networks = sorted({label.split("_")[2] for label in names})
    groups = {name: [i for i, label in enumerate(names) if label.split("_")[2] == name] for name in networks}
    groups["cortex400"] = list(range(400))
    ridge_loso(records, "fmri", "lag_hr", "lag_mask", groups, out/"cortical_to_hr_4tr.csv")
    write_json(root/"reports/physiology_preparation.json", {
        "n_clock_and_signal_verified_runs": len(records), "excluded_runs": exclusions,
        "n_subjects": len({r['subject'] for r in records}), "n_matched_windows": len(accepted),
        "peripheral_feature_centers": "scan_time + TR/2; retained historical 10-second feature windows",
        "measured_to_perceived": "simultaneous scanner time; original ratings; Ridge alpha=1; LOSO train29/test1",
        "cortical_to_hr": "fMRI at t predicts HR at t-5.2s; Ridge alpha=1; LOSO train29/test1",
        "fusion": "same global window IDs for fMRI/physiology/fusion; physiology t-5.2s; scaler train28 only",
        "feature_extractor": "historical cardiac/respiration algorithms retained; clock corrected",
        "feature_quality_caveat": "origin checks verify synchronization, not physiological accuracy of peak detection"})
