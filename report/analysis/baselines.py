"""Chance baselines for the report, from saved outputs only (drum_pca_pc/outputs/t2/*.parquet, flare_mask.parquet,
flare_detection_events.csv, t2_index.csv, root_causes.csv). Run: venv/bin/python report/analysis/baselines.py"""
import time, json
from pathlib import Path
import numpy as np, pandas as pd

t0 = time.time()
R = Path(__file__).resolve().parents[2]
O = R / "drum_pca_pc" / "outputs"
idx = pd.read_csv(O / "t2_index.csv")
mask = pd.read_parquet(O / "flare_mask.parquet")
ev = pd.read_csv(O / "flare_detection_events.csv", parse_dates=["start", "end"])
ts = mask.index
n = len(ts)
removed = (mask.in_flare | mask.in_pre_window).to_numpy()
in_flare = mask.in_flare.to_numpy()

X = np.full((len(idx), n), np.nan, dtype=np.float32)
names = []
for k, r in enumerate(idx.itertuples(index=False)):
    f = O / "t2" / r.unit / Path(str(r.file).replace("\\", "/")).name
    X[k] = pd.read_parquet(f, columns=["T2"])["T2"].to_numpy()
    names.append(f"{r.unit}/{r.drum}")
thr = idx.threshold.to_numpy(dtype=np.float32)
finite_any = np.isfinite(X).any(axis=0)
print("loaded", X.shape, round(time.time() - t0, 1), "s", flush=True)

# normal windows: contiguous normal 1-min samples, tiled in 60-min windows (as notebook cell 24)
W = 60
norm = (~removed) & finite_any
d = np.diff(np.r_[0, norm.astype(np.int8), 0])
starts = []
for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
    starts.extend(range(s, e - W + 1, W))
starts = np.array(starts)

def window_stats(starts):
    """Per window: per-drum max ratio T2/thr, and first exceedance offset (any drum)."""
    ratio = np.full((len(starts), len(idx)), np.nan, dtype=np.float32)
    first = np.full(len(starts), np.nan)
    for k in range(len(idx)):
        x = X[k] / thr[k]
        for j, s in enumerate(starts):
            seg = x[s:s + W]
            if np.isfinite(seg).any():
                ratio[j, k] = np.nanmax(seg)
    exc = np.zeros((len(starts), W), dtype=bool)
    for j, s in enumerate(starts):
        exc[j] = (np.nan_to_num(X[:, s:s + W] / thr[:, None], nan=0.0) > 1).any(axis=0)
    has = exc.any(axis=1)
    first[has] = exc[has].argmax(axis=1)
    return ratio, first

ratio_n, first_n = window_stats(starts)
alarm_n = np.isfinite(first_n)
lead_n = W - first_n[alarm_n]  # minutes from first exceedance to window end

# pre-flare windows (60 min before flare start, excluding earlier flares), as in cell 24
tpos = {t: i for i, t in enumerate(ts)}
pre_idx = []
for e in ev.itertuples(index=False):
    i0 = ts.searchsorted(e.start)
    w = np.arange(max(0, i0 - W), i0)
    w = w[~in_flare[w]]
    pre_idx.append(w)
ratio_p = np.full((len(ev), len(idx)), np.nan, dtype=np.float32)
lead_p = np.full(len(ev), np.nan)
for fi, w in enumerate(pre_idx):
    if len(w) == 0:
        continue
    blk = X[:, w] / thr[:, None]
    with np.errstate(all="ignore"):
        ratio_p[fi] = np.nanmax(np.where(np.isfinite(blk), blk, -np.inf), axis=1)
    ratio_p[fi][~np.isfinite(ratio_p[fi])] = np.nan
    ex = (np.nan_to_num(blk, nan=0.0) > 1).any(axis=0)
    if ex.any():
        lead_p[fi] = (ev.start.iloc[fi] - ts[w[ex.argmax()]]).total_seconds() / 60.0

# overall: autocorrelation of drum T2 on consecutive normal samples
ac = []
for k in range(len(idx)):
    x = X[k]
    ok = norm[:-1] & norm[1:] & np.isfinite(x[:-1]) & np.isfinite(x[1:])
    if ok.sum() > 100:
        a, b = x[:-1][ok], x[1:][ok]
        ac.append(np.corrcoef(a, b)[0, 1])
ac = np.array(ac)

top1_n = np.nanargmax(np.where(np.isfinite(ratio_n), ratio_n, -np.inf)[alarm_n], axis=1)
top1_p = np.array([np.nanargmax(r) if np.isfinite(r).any() else -1 for r in ratio_p])
top1_p = top1_p[top1_p >= 0]
cn = pd.Series(np.array(names)[top1_n]).value_counts()
cp = pd.Series(np.array(names)[top1_p]).value_counts()
def hhi(c): p = c / c.sum(); return float((p ** 2).sum())
share_n = cn / cn.sum(); share_p = cp / cp.sum()
top10_overlap = len(set(cn.index[:10]) & set(cp.index[:10]))
rho = pd.concat([share_n, share_p], axis=1).fillna(0).corr(method="spearman").iloc[0, 1]
# median over flares of the top-1 ratio versus top-1 ratio in alarmed normal windows
mx_n = np.nanmax(np.where(np.isfinite(ratio_n), ratio_n, -np.inf), axis=1)
mx_p = np.nanmax(np.where(np.isfinite(ratio_p), ratio_p, -np.inf), axis=1)

det = np.isfinite(lead_p)
out = {
 "n_minutes": int(n), "n_drums": int(len(idx)), "normal_minutes": int(norm.sum()),
 "flare_days": float(in_flare.sum() / 1440), "normal_days": float(norm.sum() / 1440),
 "N_win": int(len(starts)), "alarm_windows": int(alarm_n.sum()),
 "alarm_rate_recomputed": float(alarm_n.mean()),
 "recall_recomputed": float(det.mean()), "n_flares": int(len(ev)),
 "lead_flares_median": float(np.nanmedian(lead_p)), "lead_flares_mean": float(np.nanmean(lead_p)),
 "lead_flares_share_60": float(np.mean(lead_p[det] >= 59.5)),
 "lead_normal_median": float(np.median(lead_n)), "lead_normal_mean": float(np.mean(lead_n)),
 "lead_normal_share_60": float(np.mean(lead_n >= 59.5)),
 "top1_ratio_median_flares": float(np.median(mx_p[np.isfinite(mx_p) & (mx_p > -np.inf)])),
 "top1_ratio_median_normal_alarmed": float(np.median(mx_n[alarm_n])),
 "top1_ratio_median_normal_all": float(np.median(mx_n)),
 "top1_distinct_flares": int(cp.size), "top1_distinct_normal": int(cn.size),
 "top1_max_share_flares": float(share_p.iloc[0]), "top1_max_name_flares": cp.index[0],
 "top1_max_share_normal": float(share_n.iloc[0]), "top1_max_name_normal": cn.index[0],
 "hhi_flares": hhi(cp), "hhi_normal": hhi(cn), "hhi_uniform": 1 / len(idx),
 "top10_overlap": top10_overlap, "spearman_top1_share": float(rho),
 "top5_normal": cn.head(5).to_dict(), "top5_flares": cp.head(5).to_dict(),
 "lag1_autocorr_T2_median": float(np.median(ac)), "lag1_autocorr_T2_q25": float(np.quantile(ac, .25)),
 "lag1_autocorr_T2_q75": float(np.quantile(ac, .75)), "n_drums_ac": int(len(ac)),
 "seconds": round(time.time() - t0, 1),
}
json.dump(out, open(Path(__file__).with_name("baselines.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
