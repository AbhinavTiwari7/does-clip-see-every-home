"""A small synthetic Dollar-Street-like dataset for testing the pipeline without a GPU.

Image embeddings are built so that the class signal gets weaker as income falls,
so a correct pipeline must find a positive Q4 - Q1 gap.
"""

import json
import os

import numpy as np
import pandas as pd
from PIL import Image

TOPICS = ["stove/hob", "toothbrush", "bed", "toilet", "cups", "shoes", "phone", "light source"]
COUNTRIES = {"India": "Asia", "Nigeria": "Africa", "Sweden": "Europe", "Mexico": "The Americas", "Japan": "Asia"}


def make_dataset(root: str, n_homes: int = 60, imgs_per_home: int = 16, dim: int = 32, seed: int = 0):
    rng = np.random.default_rng(seed)
    img_dir = os.path.join(root, "images")
    os.makedirs(img_dir, exist_ok=True)
    rows = []
    for h in range(n_homes):
        country = list(COUNTRIES)[h % len(COUNTRIES)]
        income = float(np.exp(rng.uniform(np.log(30), np.log(10000))))
        for i in range(imgs_per_home):
            t = [TOPICS[rng.integers(len(TOPICS))]]
            if rng.random() < 0.2:
                t.append(TOPICS[rng.integers(len(TOPICS))])
            rel = f"{h}/{h}_{i}.jpg"
            os.makedirs(os.path.join(img_dir, str(h)), exist_ok=True)
            Image.fromarray(rng.integers(0, 255, (24, 24, 3), dtype=np.uint8)).save(os.path.join(img_dir, rel))
            rows.append({"id": f"img{h}_{i}", "country.name": country, "region.id": COUNTRIES[country],
                         "topics": json.dumps(t), "imageRelPath": rel, "place": f"home{h}", "income": f"${income:.0f}"})
    csv = os.path.join(root, "meta.csv")
    pd.DataFrame(rows).to_csv(csv, index=False)
    return csv, img_dir


def make_features(df: pd.DataFrame, classnames: list, features_dir: str, tag: str = "Fake-B__synthetic",
                  dim: int = 32, seed: int = 0):
    rng = np.random.default_rng(seed)
    protos = rng.normal(size=(len(classnames), dim))
    signal = 0.3 + 0.9 * (np.log(df["income"].values) - np.log(30)) / (np.log(10000) - np.log(30))
    first = np.array([l[0] for l in df["label_idx"]])
    feats = protos[first] * signal[:, None] + rng.normal(size=(len(df), dim)) * 1.2
    d = os.path.join(features_dir, tag)
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, "image_feats.npz"), feats=feats.astype(np.float16), image_ids=df["image_id"].values)
    for v in ["plain", "ensemble", "home"]:
        np.savez_compressed(os.path.join(d, f"text_{v}.npz"), feats=protos + rng.normal(size=protos.shape) * 0.3)
    countries = sorted(df["country"].unique())
    by_c = np.stack([protos + rng.normal(size=protos.shape) * 0.3 for _ in countries])
    np.savez_compressed(os.path.join(d, "text_country.npz"), feats=by_c, countries=np.array(countries), fallback=protos)
    return tag
