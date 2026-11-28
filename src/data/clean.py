"""Download the raw UCI Adult files and write a cleaned CSV."""

import argparse
import urllib.request
from pathlib import Path

import pandas as pd

from src.config import load_config

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income",
]
TARGET_MAP = {">50K": 1, "<=50K": 0}


def download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
    return dest


def parse_raw(source, skip_first_line: bool = False) -> pd.DataFrame:
    # adult.test starts with a non-data line ("|1x3 Cross validator").
    return pd.read_csv(
        source,
        header=None,
        names=COLUMNS,
        skipinitialspace=True,
        na_values="?",
        skiprows=1 if skip_first_line else 0,
    )


def clean(df: pd.DataFrame, drop_columns: list[str], target: str) -> pd.DataFrame:
    df = df.copy()
    # adult.test labels end with a trailing period (">50K.").
    df[target] = df[target].str.strip().str.rstrip(".").map(TARGET_MAP)
    df = df.drop(columns=drop_columns).dropna().drop_duplicates().reset_index(drop=True)
    df[target] = df[target].astype(int)
    return df


def main(config_path: str | None = None) -> None:
    cfg = load_config(config_path)
    data_cfg = cfg["data"]
    raw_dir = Path(data_cfg["raw_dir"])

    train_raw = parse_raw(download(data_cfg["raw_urls"]["train"], raw_dir / "adult.data"))
    test_raw = parse_raw(download(data_cfg["raw_urls"]["test"], raw_dir / "adult.test"), skip_first_line=True)

    df = clean(pd.concat([train_raw, test_raw], ignore_index=True), data_cfg["drop_columns"], data_cfg["target"])

    out = Path(data_cfg["processed_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} rows to {out} (positive rate {df[data_cfg['target']].mean():.3f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    main(parser.parse_args().config)
