import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def compute_ofi(df: pd.DataFrame) -> pd.Series:
    # Very simple OFI example based on best bid/ask
    mid = df["mid_price"]
    delta_mid = mid.diff().fillna(0.0)
    # sign of mid-price change times volume (placeholder)
    return np.sign(delta_mid) * df["bid_size1"].fillna(0.0)

def create_labels(df: pd.DataFrame, cfg: dict) -> pd.Series:
    horizon = cfg["target"]["horizon_seconds"]
    mid_col = cfg["data"]["midprice_column"]

    df = df.copy()
    df["mid_future"] = df[mid_col].shift(-horizon)
    returns = (df["mid_future"] - df[mid_col]) / df[mid_col]

    up_th = cfg["target"]["up_threshold"]
    down_th = cfg["target"]["down_threshold"]

    labels = pd.Series(0, index=df.index)  # 0 = flat
    labels[returns > up_th] = 1           # up
    labels[returns < down_th] = -1        # down

    return labels

def build_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    feats = pd.DataFrame(index=df.index)
    lob_cols = cfg["data"]["lob_columns"]

    # Basic raw LOB levels
    for col in lob_cols:
        feats[col] = df[col]

    # Spread & mid
    feats["spread"] = df["ask1"] - df["bid1"]
    feats["mid_price"] = df[cfg["data"]["midprice_column"]]

    # OFI
    if cfg["features"]["include_ofi"]:
        feats["ofi"] = compute_ofi(df)

    # Rolling stats
    for w in cfg["features"]["window_sizes"]:
        feats[f"mid_ret_mean_{w}"] = feats["mid_price"].pct_change().rolling(w).mean()
        feats[f"mid_ret_std_{w}"] = feats["mid_price"].pct_change().rolling(w).std()

    feats = feats.dropna()
    return feats

def main(config_path: str):
    cfg = load_config(config_path)

    interim_dir = cfg["paths"]["interim_data_dir"]
    processed_path = cfg["paths"]["processed_data_path"]
    Path(os.path.dirname(processed_path)).mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(os.path.join(interim_dir, "clean_lob.parquet"))
    labels = create_labels(df, cfg)
    features = build_features(df, cfg)

    # Align labels
    labels = labels.loc[features.index]
    out = features.copy()
    out["label"] = labels

    out = out.dropna(subset=["label"])
    out.to_parquet(processed_path, index=False)
    print(f"Saved features & labels to {processed_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()
    main(args.config)