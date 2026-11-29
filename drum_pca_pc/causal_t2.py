"""Causation-based T² decomposition (Li, Jin & Shi 2008) on the drum-PC graph.

Ported from the week-10 unit-level code (git 2f3c75a, unit_pca_pc_t2/helpers.py) and rewired to the drum PCs.
Pure functions; the notebook cell (Step 9) supplies the data. Nothing here reads or writes files except `run_causal_t2`
when given an output folder.

Method (paper Eqs. 5, 9-11, 13):
  1. PC graph (CPDAG, pc_edges.csv) -> DAG (Dor-Tarsi; forced steps / cycle breaks are counted).
  2. For every node j with parents P: beta_j = R_PP^-1 R_Pj, sigma2_j = 1 - beta_j' R_Pj (R = normal-operation
     correlation of the standardised drum-PC scores).
  3. Causal term T_j(t) = (Z_j(t) - sum_k beta_jk Z_pak(t)) / sigma_j: how far PC j moved beyond what its parents explain.
  4. Per node threshold: empirical 99th percentile of T_j² on normal rows (same rule as the drum T²).
  5. Per flare: nodes ranked by max over the pre-flare window of T_j² / threshold_j.
"""
import numpy as np
import pandas as pd

SIGMA2_MIN = 1e-6


# ---------------------------------------------------------------- scores
def signed_scores(m, X, window_size, gap_cross=None):
    """Standardised, signed PC scores of one drum: (Y_win - mu_y) / sd_y, same pipeline as drum_t2 (trailing window)."""
    Z = (X - m["mu"]) / m["sd"]
    Y = Z @ m["P"]
    if window_size > 1:
        Y = np.array(pd.DataFrame(Y).rolling(window_size, min_periods=window_size).mean(), dtype=float)
        Y[:window_size - 1] = np.nan
        if gap_cross is not None:
            Y[gap_cross] = np.nan
    return (Y - m["mu_y"]) / np.sqrt(m["var_y"])


# ---------------------------------------------------------------- CPDAG -> DAG (Dor-Tarsi)
def cpdag_to_dag(edges, names):
    """Orient the PC output into a DAG with the Dor-Tarsi procedure (week-10 cpdag_to_dag).

    Returns (parents, stats). If no consistent extension exists, the best sink is forced; with no sink the node with
    the fewest outgoing edges is removed and its edges reversed (counted in stats)."""
    out, inn, und = ({v: set() for v in names} for _ in range(3))
    for s, t, ty in edges[["source", "target", "type"]].itertuples(index=False):
        if ty == "->":
            out[s].add(t)
            inn[t].add(s)
        else:
            und[s].add(t)
            und[t].add(s)
    dag, remaining, counts = set(), set(names), {"forced": 0, "reversed": 0}

    def adj(x):
        return out[x] | inn[x] | und[x]

    def remove(x):
        for y in list(und[x]):
            dag.add((y, x))
            und[y].discard(x)
        for y in list(inn[x]):
            dag.add((y, x))
            out[y].discard(x)
        for y in list(out[x]):
            dag.add((y, x))
            inn[y].discard(x)
            counts["reversed"] += 1
        out[x], inn[x], und[x] = set(), set(), set()
        remaining.discard(x)

    def violations(x):
        ax = adj(x)
        return sum(1 for y in und[x] if not (ax - {y}) <= (adj(y) | {y}))

    order = {v: i for i, v in enumerate(names)}
    while remaining:
        sinks = sorted((v for v in remaining if not out[v]), key=order.get)
        if sinks:
            ok = [v for v in sinks if violations(v) == 0]
            if not ok:
                counts["forced"] += 1
            remove(ok[0] if ok else min(sinks, key=lambda v: (violations(v), order[v])))
        else:
            remove(min(remaining, key=lambda v: (len(out[v]), order[v])))
    parents = {v: [] for v in names}
    for s, t in dag:
        parents[t].append(s)
    parents = {v: sorted(p, key=order.get) for v, p in parents.items()}
    skel = {frozenset(e) for e in edges[["source", "target"]].itertuples(index=False)}
    assert {frozenset(e) for e in dag} == skel, "DAG does not keep the CPDAG skeleton"
    # acyclicity (Kahn)
    indeg = {v: len(parents[v]) for v in names}
    children = {v: [] for v in names}
    for t, ps in parents.items():
        for s in ps:
            children[s].append(t)
    stack, seen = [v for v in names if indeg[v] == 0], 0
    while stack:
        v = stack.pop()
        seen += 1
        for c in children[v]:
            indeg[c] -= 1
            if indeg[c] == 0:
                stack.append(c)
    assert seen == len(names), "result is not acyclic"
    return parents, {"n_edges": len(dag), "n_forced_steps": counts["forced"], "n_reversed_edges": counts["reversed"]}


# ---------------------------------------------------------------- regressions and terms
def fit_regressions(R, names, parents):
    """beta_j = R_PP^-1 R_Pj, sigma2_j = 1 - beta_j' R_Pj (paper Eqs. 5, 11). Returns B (B[k, j] = parent k of j), sigma2."""
    p = len(names)
    pos = {t: i for i, t in enumerate(names)}
    B = np.zeros((p, p))
    sigma2 = np.ones(p)
    floored = []
    for j, t in enumerate(names):
        P = [pos[q] for q in parents[t]]
        if P:
            try:
                beta = np.linalg.solve(R[np.ix_(P, P)], R[P, j])
            except np.linalg.LinAlgError:
                beta = np.linalg.lstsq(R[np.ix_(P, P)], R[P, j], rcond=None)[0]
            B[P, j] = beta
            sigma2[j] = 1.0 - beta @ R[P, j]
        if sigma2[j] < SIGMA2_MIN:
            floored.append(t)
            sigma2[j] = SIGMA2_MIN
    return B, sigma2, floored


def causal_terms(Z, B, sigma2):
    """T_j(t) = (Z_j - sum_k beta_jk Z_pak) / sigma_j (paper Eq. 9). Z: rows = timestamps, columns = nodes."""
    return (Z - Z @ B) / np.sqrt(sigma2)


# ---------------------------------------------------------------- driver
def run_causal_t2(Z, ts, names, edges, normal_mask, events, pre_min=60, top_k=3, pct=99, chunk=100_000):
    """Full causal decomposition and per-flare ranking.

    Args:
        Z: (n_rows, n_nodes) signed standardised drum-PC scores (NaN where the window is invalid), columns = names.
        ts: DatetimeIndex of the rows. names: node names. edges: pc_edges.csv table (source, target, type).
        normal_mask: boolean array, True on normal-operation rows (no flare, no pre-flare).
        events: DataFrame with start, end. pre_min: pre-flare window length. pct: empirical threshold percentile.
    Returns: dict with parents, stats, sigma2, thresholds (per node), ranking (DataFrame), sum_check (dict).
    """
    parents, stats = cpdag_to_dag(edges, names)
    ok = normal_mask & np.isfinite(Z).all(axis=1)
    Zn = Z[ok].astype(float)
    R = np.corrcoef(Zn, rowvar=False)                      # normal-operation correlation of the standardised scores
    B, sigma2, floored = fit_regressions(R, names, parents)
    stats.update(n_normal_rows=int(ok.sum()), n_floored=len(floored))

    # consistency check on normal rows: sum of squared terms vs overall T2 = Z' R^-1 Z (equal iff DAG is exact)
    sub = np.random.default_rng(0).choice(len(Zn), size=min(20_000, len(Zn)), replace=False)
    Zs = Zn[sub]
    T_sub = causal_terms(Zs, B, sigma2)
    t2_full = ((Zs @ np.linalg.pinv(R)) * Zs).sum(1)
    sum_check = {"median_rel_gap": float(np.median(np.abs((T_sub ** 2).sum(1) - t2_full) / np.maximum(t2_full, 1e-9))),
                 "median_term_mean": float(np.median(T_sub.mean(0))),
                 "median_term_std": float(np.median(T_sub.std(0)))}

    # per-node empirical thresholds on normal rows, then per-flare ranking
    T2n = causal_terms(Zn, B, sigma2) ** 2
    thr = np.percentile(T2n, pct, axis=0)
    thr = np.where(thr > 0, thr, np.nan)

    in_flare = np.zeros(len(ts), bool)
    for e in events.itertuples(index=False):
        in_flare |= (ts >= e.start) & (ts <= e.end)
    rows = []
    for e in events.itertuples(index=False):
        lo = ts.searchsorted(e.start - pd.Timedelta(minutes=pre_min), side="left")
        hi = ts.searchsorted(e.start, side="left")
        idx = np.arange(lo, hi)
        idx = idx[~in_flare[idx]] if len(idx) else idx
        idx = idx[np.isfinite(Z[idx]).all(axis=1)] if len(idx) else idx
        if len(idx) == 0:
            continue
        ratio = (causal_terms(Z[idx].astype(float), B, sigma2) ** 2) / thr
        score = np.nanmax(ratio, axis=0)
        for rank, j in enumerate(np.argsort(-np.nan_to_num(score, nan=-1))[:top_k], 1):
            rows.append({"event_id": e.event_id, "start": e.start, "rank": rank, "node": names[j],
                         "ratio_max": float(score[j]), "n_parents": len(parents[names[j]]),
                         "parents": ";".join(parents[names[j]][:5])})
    return {"parents": parents, "stats": stats, "sigma2": sigma2, "thresholds": dict(zip(names, thr)),
            "ranking": pd.DataFrame(rows), "sum_check": sum_check}
