"""Load the cleaned dataset from GCS or local disk, depending on config."""

import argparse
from pathlib import Path

import pandas as pd
from google.cloud import storage

from src.config import load_config


def download_from_gcs(bucket_name: str, blob_name: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    storage.Client().bucket(bucket_name).blob(blob_name).download_to_filename(dest)
    print(f"Downloaded gs://{bucket_name}/{blob_name} -> {dest}")
    return dest


def load_data(cfg: dict) -> pd.DataFrame:
    source = cfg["data"]["source"]
    if source == "gcs":
        gcs = cfg["gcs"]
        path = download_from_gcs(gcs["bucket"], gcs["blob_name"], Path(gcs["download_path"]))
    elif source == "local":
        path = Path(cfg["data"]["processed_path"])
    else:
        raise ValueError(f"Unknown data.source '{source}' (expected 'local' or 'gcs')")
    return pd.read_csv(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    df = load_data(load_config(parser.parse_args().config))
    print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")
