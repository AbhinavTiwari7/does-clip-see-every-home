"""Loading and standardising Dollar Street metadata.

The public releases of Dollar Street (Kaggle / MLCommons full set, Hugging Face test
split) use slightly different column names. `load_metadata` maps them onto one
standard schema:

    image_id, path, topics (list[str]), income (float, USD/month),
    country, region, home, income_quartile, label_idx (list[int])
"""

from __future__ import annotations

import ast
import json
import os
import re
import warnings

import numpy as np
import pandas as pd

ALIASES = {
    "id": ["id", "image_id", "_id", "imageId"],
    "path": ["imageRelPath", "image_rel_path", "imageFullPath", "image_path", "path", "file"],
    "topics": ["topics", "topic", "labels"],
    "income": ["income", "monthly_income", "income_usd"],
    "country": ["country.name", "country_name", "country"],
    "region": ["region.id", "region", "region_name", "continent"],
    "home": ["place", "place.id", "place_id", "home_id", "home", "placeId"],
}

QUARTILE_LABELS = ["Q1 (poorest)", "Q2", "Q3", "Q4 (richest)"]

# Used only when the CSV has no region column.
_REGIONS = {
    "Africa": "burkina faso,burundi,cameroon,cote d'ivoire,egypt,ethiopia,ghana,kenya,liberia,malawi,morocco,"
              "nigeria,rwanda,somalia,south africa,tanzania,togo,tunisia,uganda,zimbabwe,zambia,senegal,mali,"
              "niger,chad,sudan,south sudan,madagascar,mozambique,angola,democratic republic of the congo,congo",
    "Asia": "afghanistan,bangladesh,cambodia,china,india,indonesia,iran,iraq,israel,japan,jordan,kazakhstan,"
            "kyrgyzstan,lebanon,malaysia,mongolia,myanmar,nepal,pakistan,palestine,philippines,south korea,"
            "sri lanka,thailand,turkey,vietnam,saudi arabia,syria,yemen,uzbekistan,taiwan",
    "Europe": "austria,belgium,czech republic,denmark,france,germany,italy,latvia,netherlands,norway,poland,"
              "romania,russia,serbia,spain,sweden,switzerland,ukraine,united kingdom,ireland,portugal,finland",
    "The Americas": "bolivia,brazil,canada,colombia,ecuador,guatemala,haiti,mexico,panama,peru,united states,usa,"
                    "argentina,chile,venezuela,paraguay,uruguay,nicaragua,honduras,el salvador,cuba",
    "Oceania": "australia,papua new guinea,new zealand,fiji",
}
COUNTRY_TO_REGION = {c: r for r, cs in _REGIONS.items() for c in cs.split(",")}


def find_column(df: pd.DataFrame, key: str, required: bool = True) -> str | None:
    """Return the name of the column in `df` that holds `key`, using ALIASES."""
    lower = {c.lower(): c for c in df.columns}
    for cand in ALIASES[key]:
        if cand in df.columns:
            return cand
        if cand.lower() in lower:
            return lower[cand.lower()]
    if required:
        raise KeyError(
            f"Could not find a '{key}' column. Available columns: {list(df.columns)}. "
            f"Add the correct name to ALIASES['{key}'] in src/geofair/data.py."
        )
    return None


def parse_income(x) -> float:
    """Parse '$1,234', '1234.5' or 1234 into a float (USD per month)."""
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    if x is None or (isinstance(x, str) and not x.strip()):
        return float("nan")
    s = re.sub(r"[^0-9.]", "", str(x))
    try:
        return float(s)
    except ValueError:
        return float("nan")


def parse_topics(x) -> list[str]:
    """Parse topics stored as a list, a JSON/Python list string, or comma-separated text."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return [str(t).strip() for t in x if str(t).strip()]
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    s = str(x).strip()
    if s.startswith("["):
        for loader in (json.loads, ast.literal_eval):
            try:
                return [str(t).strip() for t in loader(s) if str(t).strip()]
            except Exception:
                continue
    return [t.strip() for t in s.split(",") if t.strip()]


def clean_classname(topic: str) -> str:
    """Turn a raw topic tag into a natural-language class name for prompts."""
    name = topic.replace("_", " ").replace("/", " or ")
    return re.sub(r"\s+", " ", name).strip().lower()


def resolve_paths(rel_paths: list[str], images_dir: str) -> list[str | None]:
    """Join relative paths with `images_dir`; fall back to a filename index if needed."""
    direct = [os.path.join(images_dir, p) for p in rel_paths]
    if all(os.path.exists(p) for p in direct):
        return direct
    index: dict[str, str] = {}
    for root, _, files in os.walk(images_dir):
        for f in files:
            index.setdefault(f, os.path.join(root, f))
    return [d if os.path.exists(d) else index.get(os.path.basename(p)) for p, d in zip(rel_paths, direct)]


def build_label_space(topics: pd.Series, min_images: int) -> list[str]:
    """Topics that occur in at least `min_images` images, sorted alphabetically."""
    counts = pd.Series([t for ts in topics for t in set(ts)]).value_counts()
    return sorted(counts[counts >= min_images].index.tolist())


def add_income_quartiles(df: pd.DataFrame) -> pd.DataFrame:
    ranks = df["income"].rank(method="first")
    df["income_quartile"] = pd.qcut(ranks, 4, labels=QUARTILE_LABELS).astype(str)
    return df


def load_metadata(
    csv_path: str,
    images_dir: str | None = None,
    min_images_per_class: int = 20,
    check_images: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Load Dollar Street metadata into the standard schema.

    Returns the dataframe and the list of class names (raw topic tags) in label order.
    """
    raw = pd.read_csv(csv_path)
    c_path = find_column(raw, "path")
    c_topics = find_column(raw, "topics")
    c_income = find_column(raw, "income")
    c_id = find_column(raw, "id", required=False)
    c_country = find_column(raw, "country", required=False)
    c_region = find_column(raw, "region", required=False)
    c_home = find_column(raw, "home", required=False)

    df = pd.DataFrame()
    df["image_id"] = raw[c_id].astype(str) if c_id else raw.index.astype(str)
    df["rel_path"] = raw[c_path].astype(str)
    df["topics"] = raw[c_topics].map(parse_topics)
    df["income"] = raw[c_income].map(parse_income)
    df["country"] = raw[c_country].astype(str) if c_country else "unknown"
    if c_region:
        df["region"] = raw[c_region].astype(str)
    else:
        df["region"] = df["country"].map(lambda c: COUNTRY_TO_REGION.get(c.strip().lower(), "unknown"))
    if c_home:
        df["home"] = raw[c_home].astype(str)
    else:
        # A household is identified well by (country, income) in Dollar Street.
        warnings.warn("No home/place column found; using (country, income) as home id.")
        df["home"] = df["country"] + "_" + df["income"].astype(str)

    n0 = len(df)
    df = df[df["income"].notna() & df["topics"].map(len).gt(0)].copy()

    if images_dir is not None:
        paths = resolve_paths(df["rel_path"].tolist(), images_dir) if check_images else [
            os.path.join(images_dir, p) for p in df["rel_path"]
        ]
        df["path"] = paths
        missing = df["path"].isna().sum()
        if missing:
            warnings.warn(f"{missing} images listed in the CSV were not found on disk and are dropped.")
        df = df[df["path"].notna()].copy()
    else:
        df["path"] = df["rel_path"]

    classnames = build_label_space(df["topics"], min_images_per_class)
    cls_to_idx = {c: i for i, c in enumerate(classnames)}
    df["label_idx"] = df["topics"].map(lambda ts: [cls_to_idx[t] for t in ts if t in cls_to_idx])
    df = df[df["label_idx"].map(len).gt(0)].reset_index(drop=True)
    df = add_income_quartiles(df)

    print(
        f"Loaded {len(df)} images (from {n0} rows), {df['home'].nunique()} homes, "
        f"{df['country'].nunique()} countries, {len(classnames)} classes "
        f"(topics with >= {min_images_per_class} images)."
    )
    return df, classnames


def save_metadata(df: pd.DataFrame, classnames: list[str], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    out = df.copy()
    out["topics"] = out["topics"].map(json.dumps)
    out["label_idx"] = out["label_idx"].map(json.dumps)
    out.to_csv(os.path.join(out_dir, "metadata.csv"), index=False)
    with open(os.path.join(out_dir, "classnames.json"), "w") as f:
        json.dump(classnames, f, indent=1)


def read_saved_metadata(features_dir: str) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(os.path.join(features_dir, "metadata.csv"), dtype={"image_id": str, "home": str})
    df["topics"] = df["topics"].map(json.loads)
    df["label_idx"] = df["label_idx"].map(json.loads)
    with open(os.path.join(features_dir, "classnames.json")) as f:
        classnames = json.load(f)
    return df, classnames
