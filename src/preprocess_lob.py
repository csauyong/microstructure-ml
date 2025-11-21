import argparse
import os
import pandas as pd
import yaml

from pathlib import Path

def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def load_raw_data(raw_dir: str) -> pd.DataFrame:
    # For now, assume a single CSV. You can later generalise.
    csv_files = [f for f in os.listdir(raw_dir) if f.endswith(".csv")]
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")
    df = pd.read_csv(os.path.join(raw_dir, csv_files[0]))
    return df

def preprocess_lob(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    time_col = cfg["data"]["time_column"]
    df[time_col] = pd.to_datetime(df[time_col])
    df = df.sort_values(time_col)

    # Optionally: resample, fill missing, filter trading hours, etc.
    df = df.dropna()

    # Compute mid-price if not provided
    if cfg["data"]["midprice_column"] not in df.columns:
        bid = df["bid1"]
        ask = df["ask1"]
        df[cfg["data"]["midprice_column"]] = (bid + ask) / 2.0

    return df

def main(config_path: str):
    cfg = load_config(config_path)
    raw_dir = cfg["paths"]["raw_data_dir"]
    interim_dir = cfg["paths"]["interim_data_dir"]
    Path(interim_dir).mkdir(parents=True, exist_ok=True)

    df_raw = load_raw_data(raw_dir)
    df_clean = preprocess_lob(df_raw, cfg)

    out_path = os.path.join(interim_dir, "clean_lob.parquet")
    df_clean.to_parquet(out_path, index=False)
    print(f"Saved cleaned LOB data to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()
    main(args.config)