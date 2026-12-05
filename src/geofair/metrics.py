"""Accuracy, disparity metrics and home-level (cluster) bootstrap confidence intervals.

Images from the same home are strongly correlated (same lighting, same camera, same
household), so confidence intervals resample *homes*, not individual images.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def topk_correct(scores: np.ndarray, label_sets: list[list[int]], k: int = 1) -> np.ndarray:
    """True if any of the top-k predicted classes is one of the image's labels."""
    k = min(k, scores.shape[1])
    topk = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    return np.array([bool(set(row.tolist()) & set(labels)) for row, labels in zip(topk, label_sets)])


def cluster_bootstrap_ci(
    correct: np.ndarray, clusters: np.ndarray, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """Mean accuracy with a (1-alpha) CI from resampling clusters (homes) with replacement."""
    correct = np.asarray(correct, dtype=float)
    if len(correct) == 0:
        return float("nan"), float("nan"), float("nan")
    codes, uniq = pd.factorize(np.asarray(clusters))
    sums = np.bincount(codes, weights=correct, minlength=len(uniq))
    counts = np.bincount(codes, minlength=len(uniq)).astype(float)
    mean = sums.sum() / counts.sum()
    if len(uniq) < 2 or n_boot <= 0:
        return float(mean), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(mean), float(lo), float(hi)


def group_accuracy(
    df: pd.DataFrame, correct: np.ndarray, group_col: str, n_boot: int = 1000, seed: int = 0
) -> pd.DataFrame:
    rows = []
    correct = np.asarray(correct)
    for g, sub in df.groupby(group_col, sort=True, observed=True):
        m = df.index.isin(sub.index)
        acc, lo, hi = cluster_bootstrap_ci(correct[m], sub["home"].values, n_boot=n_boot, seed=seed)
        rows.append(
            {group_col: g, "n_images": int(m.sum()), "n_homes": sub["home"].nunique(), "acc": acc, "ci_lo": lo, "ci_hi": hi}
        )
    return pd.DataFrame(rows)


def income_bins(df: pd.DataFrame, n_bins: int = 8) -> pd.Series:
    """Log-spaced income bins labelled by their geometric centre (USD/month)."""
    log_inc = np.log10(df["income"].clip(lower=1))
    edges = np.linspace(log_inc.min(), log_inc.max() + 1e-9, n_bins + 1)
    which = np.clip(np.digitize(log_inc, edges) - 1, 0, n_bins - 1)
    centres = 10 ** ((edges[:-1] + edges[1:]) / 2)
    return pd.Series(np.round(centres[which]).astype(int), index=df.index, name="income_bin")


def disparity_summary(df: pd.DataFrame, correct: np.ndarray, n_boot: int = 1000) -> dict:
    """Headline numbers: overall accuracy, Q1/Q4 accuracy, the gap, worst region, income correlation."""
    correct = np.asarray(correct, dtype=float)
    overall = cluster_bootstrap_ci(correct, df["home"].values, n_boot=n_boot)
    q = group_accuracy(df, correct, "income_quartile", n_boot=n_boot).set_index("income_quartile")
    q1, q4 = q["acc"].iloc[0], q["acc"].iloc[-1]

    # Bootstrap CI for the Q4 - Q1 gap (resample homes within each quartile).
    rng = np.random.default_rng(1)
    gaps = []
    groups = {g: (correct[df["income_quartile"].values == g], df["home"].values[df["income_quartile"].values == g])
              for g in [q.index[0], q.index[-1]]}
    prepared = {}
    for g, (c, h) in groups.items():
        codes, uniq = pd.factorize(h)
        prepared[g] = (np.bincount(codes, weights=c, minlength=len(uniq)), np.bincount(codes, minlength=len(uniq)).astype(float))
    for _ in range(n_boot):
        accs = []
        for g in [q.index[0], q.index[-1]]:
            s, n = prepared[g]
            i = rng.integers(0, len(s), len(s))
            accs.append(s[i].sum() / n[i].sum())
        gaps.append(accs[1] - accs[0])
    gap_lo, gap_hi = (np.quantile(gaps, [0.025, 0.975]) if gaps else (np.nan, np.nan))

    out = {
        "acc": overall[0], "acc_lo": overall[1], "acc_hi": overall[2],
        "acc_Q1": q1, "acc_Q4": q4, "gap_Q4_minus_Q1": q4 - q1,
        "gap_lo": float(gap_lo), "gap_hi": float(gap_hi),
        "relative_gap_pct": 100 * (q4 - q1) / q4 if q4 > 0 else np.nan,
    }
    if df["region"].nunique() > 1:
        r = group_accuracy(df, correct, "region", n_boot=0)
        worst = r.loc[r["acc"].idxmin()]
        out["worst_region"] = worst["region"]
        out["acc_worst_region"] = worst["acc"]

    home = pd.DataFrame({"home": df["home"].values, "income": df["income"].values, "c": correct})
    per_home = home.groupby("home").agg(income=("income", "first"), acc=("c", "mean"), n=("c", "size"))
    per_home = per_home[per_home["n"] >= 5]
    if len(per_home) > 5:
        rho, p = spearmanr(per_home["income"], per_home["acc"])
        out["spearman_income_vs_home_acc"] = float(rho)
        out["spearman_p"] = float(p)
    return out
