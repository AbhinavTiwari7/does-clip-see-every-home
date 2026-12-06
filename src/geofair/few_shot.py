# few-shot linear probe: rich-only vs diverse training examples, same number of examples per class in both

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

from .metrics import group_accuracy
from .zero_shot import l2norm


def primary_labels(label_sets: list[list[int]]) -> np.ndarray:
    return np.array([ls[0] for ls in label_sets])


def split_homes(df: pd.DataFrame, test_frac: float = 0.5, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    gss = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    tr, te = next(gss.split(df, groups=df["home"].values))
    return tr, te


def matched_shots(
    y: np.ndarray, pool_a: np.ndarray, pool_b: np.ndarray, k: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    # sample the same number of examples per class from two index pools
    a_idx, b_idx = [], []
    for c in np.unique(y[pool_a]):
        ca, cb = pool_a[y[pool_a] == c], pool_b[y[pool_b] == c]
        n = min(k, len(ca), len(cb))
        if n == 0:
            continue
        a_idx.append(rng.choice(ca, n, replace=False))
        b_idx.append(rng.choice(cb, n, replace=False))
    if not a_idx:
        return np.array([], dtype=int), np.array([], dtype=int)
    return np.concatenate(a_idx), np.concatenate(b_idx)


def run_few_shot(
    feats: np.ndarray,
    df: pd.DataFrame,
    k_values=(1, 2, 4, 8, 16),
    seeds=(0, 1, 2, 3, 4),
    n_boot: int = 0,
) -> pd.DataFrame:
    X = l2norm(feats.astype(np.float32))
    y = primary_labels(df["label_idx"].tolist())
    label_sets = df["label_idx"].tolist()
    rows = []
    for seed in seeds:
        tr, te = split_homes(df, seed=seed)
        med = df.iloc[tr].groupby("home")["income"].first().median()
        rich = tr[df["income"].values[tr] >= med]
        df_te = df.iloc[te].reset_index(drop=True)
        rng = np.random.default_rng(seed)
        for k in k_values:
            rich_idx, div_idx = matched_shots(y, rich, tr, k, rng)
            for regime, idx in [("rich_only", rich_idx), ("diverse", div_idx)]:
                if len(np.unique(y[idx])) < 2:
                    continue
                clf = LogisticRegression(max_iter=2000, C=10.0)
                clf.fit(X[idx], y[idx])
                pred = clf.classes_[np.argmax(clf.decision_function(X[te]), axis=1)]
                correct = np.array([p in label_sets[i] for p, i in zip(pred, te)])
                base = {"seed": seed, "k": k, "regime": regime, "n_train": len(idx), "n_classes": len(np.unique(y[idx]))}
                rows.append({**base, "group": "all", "acc": correct.mean()})
                g = group_accuracy(df_te, correct, "income_quartile", n_boot=n_boot)
                for _, r in g.iterrows():
                    rows.append({**base, "group": r["income_quartile"], "acc": r["acc"]})
    return pd.DataFrame(rows)


def summarise_few_shot(res: pd.DataFrame) -> pd.DataFrame:
    return (
        res.groupby(["k", "regime", "group"])["acc"]
        .agg(acc_mean="mean", acc_std="std", n_seeds="count")
        .reset_index()
    )
