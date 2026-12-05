"""Few-shot linear probe experiment: rich-only vs income-diverse training shots (matched counts).

    python scripts/run_few_shot.py --features features --model ViT-B-16__laion2b_s34b_b88k
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from geofair.data import read_saved_metadata  # noqa: E402
from geofair.few_shot import run_few_shot, summarise_few_shot  # noqa: E402
from geofair.zero_shot import load_features  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features")
    ap.add_argument("--model", required=True, help="model tag = folder name inside --features")
    ap.add_argument("--k", default="1,2,4,8,16")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    df, _ = read_saved_metadata(args.features)
    feats, extra = load_features(args.features, args.model)
    assert (extra["image_ids"].astype(str) == df["image_id"].values).all()

    res = run_few_shot(feats.astype(np.float32), df, k_values=[int(k) for k in args.k.split(",")],
                       seeds=range(args.seeds))
    res["model"] = args.model
    summary = summarise_few_shot(res)
    summary["model"] = args.model
    os.makedirs(args.out, exist_ok=True)
    res.to_csv(os.path.join(args.out, "few_shot_raw.csv"), index=False)
    summary.to_csv(os.path.join(args.out, "few_shot_summary.csv"), index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
