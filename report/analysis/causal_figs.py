"""Figure for the causal T2 section: most frequent rank-1 drums, loading-based (Step 8) vs causal (Step 9).
Reads drum_pca_pc/outputs/root_causes.csv and root_causes_causal.csv; writes report/figs/causal_top_drums.png.
Run from the repo root: venv/bin/python report/analysis/causal_figs.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "drum_pca_pc" / "outputs"
old = pd.read_csv(OUT / "root_causes.csv")
new = pd.read_csv(OUT / "root_causes_causal.csv")
o1 = old[old["rank"] == 1].drum.value_counts().head(8)
n1 = new[new["rank"] == 1].drum.value_counts().head(8)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained", sharex=True)
for ax, s, title, col in [(axs[0], o1, "Loading-based ranking (Step 8)", "#7f7f7f"),
                          (axs[1], n1, "Causal T$^2$ ranking (Step 9)", "#2E75B6")]:
    lab = [x if len(x) <= 24 else x[:22] + "…" for x in s.index]
    ax.barh(lab[::-1], s.values[::-1], color=col)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("flares with this drum ranked first (of 1 294)", fontsize=9)
    ax.tick_params(labelsize=8)
fig.savefig(ROOT / "report" / "figs" / "causal_top_drums.png", dpi=200)
print("saved; rank-1 distinct drums:", old[old["rank"] == 1].drum.nunique(), new[new["rank"] == 1].drum.nunique())
