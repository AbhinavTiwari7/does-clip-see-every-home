"""Figures. All functions take result tables and write a PNG."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .data import QUARTILE_LABELS  # noqa: E402

PALETTE = ["#2a6fdb", "#e07a1f", "#1b9e77", "#c2185b", "#7b5ea7", "#5f6b73"]

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
})


def _save(fig, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def acc_vs_income(by_bin: pd.DataFrame, path: str, title: str = "Zero-shot accuracy vs household income"):
    """by_bin columns: model, income_bin, acc, ci_lo, ci_hi."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, (model, sub) in enumerate(by_bin.groupby("model", sort=False)):
        sub = sub.sort_values("income_bin")
        c = PALETTE[i % len(PALETTE)]
        ax.plot(sub["income_bin"], 100 * sub["acc"], marker="o", ms=4, color=c, label=model)
        ax.fill_between(sub["income_bin"], 100 * sub["ci_lo"], 100 * sub["ci_hi"], color=c, alpha=0.15, lw=0)
    ax.set_xscale("log")
    ax.set_xlabel("Household income (USD / month, log scale)")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    _save(fig, path)


def quartile_bars(table: pd.DataFrame, series_col: str, path: str, title: str):
    """table columns: <series_col>, income_quartile, acc, ci_lo, ci_hi. Grouped bars per quartile."""
    series = list(dict.fromkeys(table[series_col]))
    x = np.arange(len(QUARTILE_LABELS))
    w = 0.8 / max(len(series), 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, s in enumerate(series):
        sub = table[table[series_col] == s].set_index("income_quartile").reindex(QUARTILE_LABELS)
        acc = 100 * sub["acc"].values
        err = None
        if {"ci_lo", "ci_hi"} <= set(sub.columns) and sub["ci_lo"].notna().all():
            err = np.vstack([acc - 100 * sub["ci_lo"].values, 100 * sub["ci_hi"].values - acc])
        ax.bar(x + (i - (len(series) - 1) / 2) * w, acc, w, yerr=err, capsize=2,
               color=PALETTE[i % len(PALETTE)], label=str(s))
    ax.set_xticks(x, QUARTILE_LABELS)
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=min(len(series), 4))
    _save(fig, path)


def region_bars(by_region: pd.DataFrame, path: str, title: str):
    sub = by_region.sort_values("acc")
    fig, ax = plt.subplots(figsize=(6, 0.45 * len(sub) + 1.2))
    acc = 100 * sub["acc"].values
    err = np.vstack([acc - 100 * sub["ci_lo"].values, 100 * sub["ci_hi"].values - acc])
    ax.barh(sub["region"].astype(str), acc, xerr=err, capsize=2, color=PALETTE[0])
    ax.set_xlabel("Top-1 accuracy (%)")
    ax.set_title(title)
    _save(fig, path)


def few_shot_gap(summary: pd.DataFrame, path: str, title: str):
    """Accuracy on the poorest quartile (solid) and richest quartile (dashed) vs k, per regime."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, regime in enumerate(["rich_only", "diverse"]):
        for group, ls in [(QUARTILE_LABELS[0], "-"), (QUARTILE_LABELS[-1], "--")]:
            sub = summary[(summary["regime"] == regime) & (summary["group"] == group)].sort_values("k")
            if sub.empty:
                continue
            ax.errorbar(sub["k"], 100 * sub["acc_mean"], yerr=100 * sub["acc_std"].fillna(0), ls=ls, marker="o",
                        ms=4, capsize=2, color=PALETTE[i], label=f"{regime} - {group}")
    ax.set_xscale("log", base=2)
    ks = sorted(summary["k"].unique())
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.minorticks_off()
    ax.set_xlabel("Training examples per class (k)")
    ax.set_ylabel("Top-1 accuracy (%)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    _save(fig, path)
