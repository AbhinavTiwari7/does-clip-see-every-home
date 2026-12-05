"""Qualitative figures:

  figures/hero.png      - the same object class across the four income quartiles, with predictions
  figures/failures.png  - misclassified images from the poorest quartile (true vs predicted)

    python scripts/make_gallery.py --features features --results results --model <tag> --prompt plain
"""

import argparse
import os
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from geofair.data import QUARTILE_LABELS, clean_classname, read_saved_metadata  # noqa: E402


def show(ax, path, title, ok):
    try:
        img = Image.open(path).convert("RGB")
        img.thumbnail((400, 400))
        ax.imshow(img)
    except Exception:
        ax.text(0.5, 0.5, "image\nmissing", ha="center", va="center")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("#1b9e77" if ok else "#d62728")
        s.set_linewidth(3)
    ax.set_title(title, fontsize=7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features")
    ap.add_argument("--results", default="results")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="plain")
    ap.add_argument("--classes", default="", help="comma-separated topics for the hero figure (default: auto)")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    df, classnames = read_saved_metadata(args.features)
    pred = pd.read_csv(os.path.join(args.results, "predictions", f"{args.model}__{args.prompt}.csv"),
                       dtype={"image_id": str})
    df = df.merge(pred, on="image_id")
    df["primary"] = df["label_idx"].map(lambda l: classnames[l[0]])
    os.makedirs(args.out, exist_ok=True)

    # Hero: classes with the largest Q4 - Q1 accuracy gap that have images in every quartile.
    if args.classes:
        hero = [c.strip() for c in args.classes.split(",")]
    else:
        acc = df.groupby(["primary", "income_quartile"])["correct"].agg(["mean", "size"]).unstack()
        ok = (acc["size"].fillna(0) >= 5).all(axis=1)
        gap = (acc["mean"][QUARTILE_LABELS[-1]] - acc["mean"][QUARTILE_LABELS[0]])[ok]
        hero = gap.sort_values(ascending=False).index[:3].tolist()

    fig, axes = plt.subplots(len(hero), 4, figsize=(9, 2.4 * len(hero)), squeeze=False)
    for i, cls in enumerate(hero):
        for j, q in enumerate(QUARTILE_LABELS):
            sub = df[(df["primary"] == cls) & (df["income_quartile"] == q)]
            ax = axes[i, j]
            if sub.empty:
                ax.axis("off")
                continue
            r = sub.iloc[rng.integers(len(sub))]
            show(ax, r["path"], f"${r['income']:.0f}/mo, {r['country']}\npred: {clean_classname(r['pred'])}",
                 r["correct"])
            if i == 0:
                ax.text(0.5, 1.32, q, transform=ax.transAxes, ha="center", fontsize=9, weight="bold")
        axes[i, 0].set_ylabel(clean_classname(cls), fontsize=9)
    fig.suptitle(f"True class on the left; green = correct, red = wrong ({args.model}, '{args.prompt}' prompt)",
                 fontsize=8, y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "hero.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    wrong = df[(df["income_quartile"] == QUARTILE_LABELS[0]) & (~df["correct"])]
    wrong = wrong.sample(min(12, len(wrong)), random_state=args.seed)
    fig, axes = plt.subplots(3, 4, figsize=(9, 7.5))
    for ax, (_, r) in zip(axes.flat, wrong.iterrows()):
        title = f"true: {clean_classname(r['primary'])}\npred: {clean_classname(r['pred'])}\n{r['country']}, ${r['income']:.0f}/mo"
        show(ax, r["path"], "\n".join(textwrap.shorten(t, 40) for t in title.split("\n")), False)
    for ax in list(axes.flat)[len(wrong):]:
        ax.axis("off")
    fig.suptitle("Failure cases from the poorest income quartile", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "failures.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {args.out}/hero.png and {args.out}/failures.png (hero classes: {hero})")


if __name__ == "__main__":
    main()
