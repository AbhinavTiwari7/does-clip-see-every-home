"""Download the Dollar Street test split (metadata CSV + images) from the Hugging Face Hub.

    python scripts/download_data.py --out data/

To use the full MLCommons release instead (about 100 GB), download it from Kaggle
(mlcommons/the-dollar-street-dataset) and pass --csv / --images to extract_features.py.
"""

import argparse
import os
import zipfile

from huggingface_hub import hf_hub_download

REPO_ID = "nlphuji/dollar_street_test"
CSV_NAME = "dollar_street_test.csv"
ZIP_NAME = "dollarstreet_test_images.zip"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    csv_path = hf_hub_download(REPO_ID, CSV_NAME, repo_type="dataset", local_dir=args.out)
    zip_path = hf_hub_download(REPO_ID, ZIP_NAME, repo_type="dataset", local_dir=args.out)

    images_dir = os.path.join(args.out, "images")
    if not os.path.isdir(images_dir) or not os.listdir(images_dir):
        print("Extracting images ...")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(images_dir)

    print(f"CSV:    {csv_path}")
    print(f"Images: {images_dir}")


if __name__ == "__main__":
    main()
