"""Upload the cleaned CSV to Google Cloud Storage."""

import argparse

from google.cloud import storage

from src.config import load_config


def upload(bucket_name: str, blob_name: str, local_path: str) -> str:
    client = storage.Client()
    client.bucket(bucket_name).blob(blob_name).upload_from_filename(local_path)
    return f"gs://{bucket_name}/{blob_name}"


def main(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    uri = upload(cfg["gcs"]["bucket"], cfg["gcs"]["blob_name"], cfg["data"]["processed_path"])
    print(f"Uploaded {cfg['data']['processed_path']} -> {uri}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    main(parser.parse_args().config)
