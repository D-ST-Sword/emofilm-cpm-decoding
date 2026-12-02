"""Scientific definitions from src/analysis420/vendor/alignment/prepare_physiology.py; see provenance/submission420.json."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from .common import correlation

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
