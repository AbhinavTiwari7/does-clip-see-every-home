"""Zero-shot classification from cached image and text embeddings."""

from __future__ import annotations

import os

import numpy as np


def l2norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def zero_shot_scores(img: np.ndarray, text: np.ndarray) -> np.ndarray:
    """Cosine similarity between N image embeddings and C class embeddings -> (N, C)."""
    return l2norm(img) @ l2norm(text).T


def country_conditioned_scores(
    img: np.ndarray, countries: np.ndarray, text_by_country: dict[str, np.ndarray], fallback: np.ndarray
) -> np.ndarray:
    """Like zero_shot_scores, but each image is scored against prompts that mention its own country."""
    img = l2norm(img)
    out = np.empty((img.shape[0], fallback.shape[0]), dtype=np.float32)
    for c in np.unique(countries):
        m = countries == c
        out[m] = img[m] @ l2norm(text_by_country.get(c, fallback)).T
    return out


def load_features(features_dir: str, tag: str) -> tuple[np.ndarray, dict]:
    """Load cached image features and every text-feature variant for one model tag."""
    d = os.path.join(features_dir, tag)
    img = np.load(os.path.join(d, "image_feats.npz"), allow_pickle=True)
    texts = {}
    for f in sorted(os.listdir(d)):
        if f.startswith("text_") and f.endswith(".npz"):
            z = np.load(os.path.join(d, f), allow_pickle=True)
            name = f[len("text_"):-len(".npz")]
            if "countries" in z.files:
                texts[name] = {"by_country": dict(zip(z["countries"].tolist(), z["feats"])), "fallback": z["fallback"]}
            else:
                texts[name] = z["feats"]
    return img["feats"], {"image_ids": img["image_ids"], "texts": texts}


def scores_for_variant(img: np.ndarray, countries: np.ndarray, text_entry) -> np.ndarray:
    if isinstance(text_entry, dict):
        return country_conditioned_scores(img, countries, text_entry["by_country"], text_entry["fallback"])
    return zero_shot_scores(img, text_entry)
