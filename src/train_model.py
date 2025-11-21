import argparse
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def main(config_path: str):
    cfg = load_config(config_path)
    data_path = cfg["paths"]["processed_data_path"]
    model_dir = cfg["paths"]["model_dir"]
    metrics_dir = cfg["paths"]["metrics_dir"]

    Path(model_dir).mkdir(parents=True, exist_ok=True)
    Path(metrics_dir).mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data_path)
    y = df["label"].values
    X = df.drop(columns=["label"]).values

    # Chronological split would be better; using simple split as placeholder
    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=cfg["model"]["validation"]["test_fraction"],
        random_state=cfg["model"]["validation"]["random_state"],
        stratify=None,
    )

    # Map labels -1,0,1 → classes for LightGBM (e.g. 0,1,2)
    class_mapping = { -1: 0, 0: 1, 1: 2 }
    y_train_mapped = np.vectorize(class_mapping.get)(y_train)
    y_val_mapped = np.vectorize(class_mapping.get)(y_val)

    train_data = lgb.Dataset(X_train, label=y_train_mapped)
    val_data = lgb.Dataset(X_val, label=y_val_mapped, reference=train_data)

    params = cfg["model"]["params"]
    params.update({
        "objective": "multiclass",
        "num_class": 3,
    })

    model = lgb.train(
        params,
        train_data,
        valid_sets=[train_data, val_data],
        valid_names=["train", "valid"],
        verbose_eval=50,
    )

    # Save model
    model_path = os.path.join(model_dir, "model_lightgbm.txt")
    model.save_model(model_path)
    print(f"Saved model to {model_path}")

    # Evaluate logloss as example
    y_val_proba = model.predict(X_val)
    val_loss = log_loss(y_val_mapped, y_val_proba)
    print(f"Validation logloss: {val_loss:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    args = parser.parse_args()
    main(args.config)