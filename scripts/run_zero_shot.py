"""Zero-shot evaluation of every cached model x prompt variant, broken down by income and region.

    python scripts/run_zero_shot.py --features features --out results
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from geofair.data import read_saved_metadata  # noqa: E402
from geofair.metrics import disparity_summary, group_accuracy, income_bins, topk_correct  # noqa: E402
from geofair.zero_shot import load_features, scores_for_variant  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    df, classnames = read_saved_metadata(args.features)
    df["income_bin"] = income_bins(df)
    label_sets = df["label_idx"].tolist()
    countries = df["country"].values
    tags = sorted(d for d in os.listdir(args.features) if os.path.isdir(os.path.join(args.features, d)))
    pred_dir = os.path.join(args.out, "predictions")
    os.makedirs(pred_dir, exist_ok=True)

    summary, by_q, by_region, by_bin = [], [], [], []
    for tag in tags:
        feats, extra = load_features(args.features, tag)
        assert (extra["image_ids"].astype(str) == df["image_id"].values).all(), "feature/metadata order mismatch"
        feats = feats.astype(np.float32)
        for variant, text in extra["texts"].items():
            scores = scores_for_variant(feats, countries, text)
            c1 = topk_correct(scores, label_sets, 1)
            c5 = topk_correct(scores, label_sets, 5)
            key = {"model": tag, "prompt": variant}

            s = disparity_summary(df, c1, n_boot=args.n_boot)
            summary.append({**key, **s, "top5_acc": c5.mean()})
            for table, col in [(by_q, "income_quartile"), (by_region, "region"), (by_bin, "income_bin")]:
                table.append(group_accuracy(df, c1, col, n_boot=args.n_boot).assign(**key))

            pd.DataFrame({
                "image_id": df["image_id"], "pred": [classnames[i] for i in scores.argmax(1)],
                "correct": c1, "correct_top5": c5,
            }).to_csv(os.path.join(pred_dir, f"{tag}__{variant}.csv"), index=False)
            print(f"{tag:40s} {variant:9s} acc={s['acc']:.3f}  Q1={s['acc_Q1']:.3f}  Q4={s['acc_Q4']:.3f}  "
                  f"gap={s['gap_Q4_minus_Q1']:+.3f}")

    pd.DataFrame(summary).to_csv(os.path.join(args.out, "zero_shot_summary.csv"), index=False)
    pd.concat(by_q).to_csv(os.path.join(args.out, "zero_shot_by_quartile.csv"), index=False)
    pd.concat(by_region).to_csv(os.path.join(args.out, "zero_shot_by_region.csv"), index=False)
    pd.concat(by_bin).to_csv(os.path.join(args.out, "zero_shot_by_income_bin.csv"), index=False)
    print(f"\nSaved tables to {args.out}/")


if __name__ == "__main__":
    main()
