"""Re-check the drum PC results and timings for the old and the new PC configuration.

Input: the lab run's PC input (31,044 rows x 254 drum PCs), read from git (commit 4516db3,
drum_pca_pc/outputs/checkpoints/pc_input.pkl; the file was removed from the tree in b76df57). The latest lab
run (commit 4d53a70) prints the same input summary (254 PC nodes, 31,044 rows, smallest eigenvalue 1.898e-04).

    old configuration: alpha 0.05, max_l 1   (lab notebook, commit 4516db3: 10,167 edges, 25.7 s)
    new configuration: alpha 0.01, max_l 5   (lab notebook, commit 4d53a70: 984 edges, 8.2 s)

Sections:
  A. vectorized_pc on both configurations, run twice in one process (run 1 = as the notebook times it after
     warmup(); run 2 = everything compiled and cached). The new graph is compared edge by edge with the committed
     drum_pca_pc/outputs/pc_edges.csv.
  B. Adjacency per depth for the new configuration, and the number of CI tests causal-learn's PC-stable
     skeleton would run at each depth: sum over nodes x of deg(x) * C(deg(x) - 1, depth)
     (SkeletonDiscovery.skeleton_discovery loops over ordered pairs and every subset of adj(x) minus y).
  C. Column-order test for the new configuration: reversed and 4 random orders (seed 0).

    python presentations/week11/evidence/latest_config_check.py > presentations/week11/evidence/latest_config_check.log
"""
import io
import pickle
import platform
import subprocess
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "parallel_pc_experiment"))
import vectorized_pc as vpc  # noqa: E402

COMMIT, PATH = "4516db3", "drum_pca_pc/outputs/checkpoints/pc_input.pkl"
blob = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{COMMIT}:{PATH}"])
ck = pickle.load(io.BytesIO(blob))["data"]
X, NODES = np.ascontiguousarray(ck["Dk"]), list(ck["pc_nodes"])
print(f"# {platform.machine()} | python {platform.python_version()} | numpy {np.__version__} | "
      f"numba {vpc.numba.__version__ if vpc.HAVE_NUMBA else 'none'}")
print(f"input {COMMIT}:{PATH}  rows {X.shape[0]}  PCs {X.shape[1]}")

vpc.set_threads(8, 8)
t = time.perf_counter()
vpc.warmup()
print(f"warmup (numba compile) {time.perf_counter() - t:.1f} s")


def edges_of(A):
    D = A & ~A.T
    return int(np.triu(A | A.T, 1).sum()), int(D.sum()), int(np.triu(A & A.T, 1).sum())


# ---------------------------------------------------------------- A. both configurations, timed twice
RESULT = {}
for name, alpha, max_l in [("old", 0.05, 1), ("new", 0.01, 5)]:
    for run in (1, 2):
        t = time.perf_counter()
        A, sep = vpc.pc(X, alpha=alpha, max_l=max_l)
        wall = time.perf_counter() - t
        tm = {k: round(v, 3) for k, v in vpc.LAST_INFO["times"].items()}
        n, d, u = edges_of(A)
        print(f"A {name} alpha={alpha} max_l={max_l} run={run}: wall {wall:.2f} s | {tm} | "
              f"meek_path {vpc.LAST_INFO['meek_path']} | edges {n} directed {d} undirected {u}")
    RESULT[name] = A

A = RESULT["new"]
idx = {n: i for i, n in enumerate(NODES)}
ref = pd.read_csv(ROOT / "drum_pca_pc" / "outputs" / "pc_edges.csv")
mine = set()
for i, j in zip(*np.nonzero(np.triu(A | A.T, 1))):
    if A[i, j] and A[j, i]:
        mine.add((NODES[i], NODES[j], "--"))
    elif A[i, j]:
        mine.add((NODES[i], NODES[j], "->"))
    else:
        mine.add((NODES[j], NODES[i], "->"))
theirs = set()
for r in ref.itertuples():
    if r.type == "--":
        a, b = sorted([r.source, r.target], key=idx.get)
        theirs.add((a, b, "--"))
    else:
        theirs.add((r.source, r.target, r.type))
print(f"A new graph vs committed pc_edges.csv: identical={mine == theirs} mine={len(mine)} committed={len(theirs)} "
      f"only_mine={len(mine - theirs)} only_committed={len(theirs - mine)}")

# ---------------------------------------------------------------- B. adjacency and CI-test counts per depth
adj = ~np.eye(X.shape[1], dtype=bool)
total = 0
for depth in range(0, 6):
    deg = adj.sum(1)
    if deg.max() - 1 <= depth - 1 and depth > 0:
        break
    tests = int(sum(int(k) * comb(max(int(k) - 1, 0), depth) for k in deg))
    total += tests
    a_next, _ = vpc.skeleton(X, alpha=0.01, max_l=depth)
    print(f"B depth={depth}: edges_in={int(adj.sum()) // 2} mean_deg={deg.mean():.2f} max_deg={deg.max()} "
          f"causal_learn_tests={tests} edges_out={int(a_next.sum()) // 2}")
    adj = a_next
print(f"B total causal_learn_tests={total}")

# ---------------------------------------------------------------- C. column-order test, new configuration
p = X.shape[1]
D0 = A & ~A.T
rng = np.random.default_rng(0)
for nm, perm in [("reversed", np.arange(p)[::-1])] + [(f"random {k}", rng.permutation(p)) for k in range(1, 5)]:
    B, _ = vpc.pc(X[:, perm], alpha=0.01, max_l=5)
    inv = np.empty_like(perm)
    inv[perm] = np.arange(p)
    B = B[np.ix_(inv, inv)]
    D1 = B & ~B.T
    both = np.triu((A | A.T) & (B | B.T), 1)
    i, j = np.nonzero(both)
    flipped = int(((D0[i, j] & D1[j, i]) | (D0[j, i] & D1[i, j])).sum())
    und_change = int(((D0[i, j] | D0[j, i]) != (D1[i, j] | D1[j, i])).sum())
    print(f"C {nm}: skeleton_identical={np.array_equal(A | A.T, B | B.T)} edges={int(both.sum())} "
          f"flipped={flipped} pct={100 * flipped / both.sum():.1f} directed_vs_undirected_changed={und_change}")
