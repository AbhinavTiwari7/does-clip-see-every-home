"""Encode every image and every prompt once per model and cache the embeddings.

    python scripts/extract_features.py --csv data/dollar_street_test.csv --images data/images \
        --models ViT-B-32:openai,ViT-L-14:openai,ViT-B-16:laion2b_s34b_b88k,ViT-B-16-SigLIP:webli

Outputs (per model tag):
    features/metadata.csv, features/classnames.json
    features/<tag>/image_feats.npz          (feats [N, D], image_ids [N])
    features/<tag>/text_<variant>.npz       (feats [C, D])  or, for 'country',
                                            (feats [K, C, D], countries [K], fallback [C, D])
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from geofair.data import clean_classname, load_metadata, save_metadata  # noqa: E402
from geofair.prompts import COUNTRY, VARIANTS, fill  # noqa: E402


def model_tag(name: str, pretrained: str) -> str:
    return f"{name}__{pretrained}".replace("/", "-")


def encode_texts(model, tokenizer, prompts_per_class, device, torch):
    """prompts_per_class: list (C) of lists of prompts. Returns [C, D] averaged, normalised embeddings."""
    out = []
    with torch.no_grad():
        for prompts in prompts_per_class:
            tok = tokenizer(prompts).to(device)
            e = model.encode_text(tok).float()
            e = e / e.norm(dim=-1, keepdim=True)
            e = e.mean(0)
            out.append((e / e.norm()).cpu().numpy())
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--models", default="ViT-B-32:openai")
    ap.add_argument("--out", default="features")
    ap.add_argument("--min-images", type=int, default=20, help="keep topics with at least this many images")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    import open_clip
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset

    df, classnames = load_metadata(args.csv, args.images, min_images_per_class=args.min_images)
    save_metadata(df, classnames, args.out)
    names = [clean_classname(c) for c in classnames]
    countries = sorted(df["country"].unique())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    class Images(Dataset):
        def __init__(self, paths, transform):
            self.paths, self.transform = paths, transform

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, i):
            return self.transform(Image.open(self.paths[i]).convert("RGB"))

    for spec in args.models.split(","):
        name, pretrained = spec.strip().split(":")
        tag = model_tag(name, pretrained)
        out_dir = os.path.join(args.out, tag)
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n=== {tag} ===")
        model, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pretrained, device=device)
        model.eval()
        tokenizer = open_clip.get_tokenizer(name)

        img_path = os.path.join(out_dir, "image_feats.npz")
        if not os.path.exists(img_path):
            loader = DataLoader(Images(df["path"].tolist(), preprocess), batch_size=args.batch_size,
                                num_workers=args.workers, shuffle=False)
            feats = []
            with torch.no_grad(), torch.autocast(device_type=device, enabled=(device == "cuda")):
                for b, x in enumerate(loader):
                    e = model.encode_image(x.to(device)).float()
                    feats.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
                    if b % 10 == 0:
                        print(f"  images {min((b + 1) * args.batch_size, len(df))}/{len(df)}", flush=True)
            np.savez_compressed(img_path, feats=np.concatenate(feats).astype(np.float16),
                                image_ids=df["image_id"].values)

        for variant, templates in VARIANTS.items():
            t = encode_texts(model, tokenizer, [fill(templates, n) for n in names], device, torch)
            np.savez_compressed(os.path.join(out_dir, f"text_{variant}.npz"), feats=t)

        fallback = encode_texts(model, tokenizer, [fill(VARIANTS["home"], n) for n in names], device, torch)
        by_country = np.stack([
            encode_texts(model, tokenizer, [fill(COUNTRY, n, country=c) for n in names], device, torch)
            for c in countries
        ])
        np.savez_compressed(os.path.join(out_dir, "text_country.npz"), feats=by_country,
                            countries=np.array(countries), fallback=fallback)
        print(f"  saved to {out_dir}")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
