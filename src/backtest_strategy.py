import argparse
import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def backtest(features: pd.DataFrame,
             probs: np.ndarray,
             cfg: dict) -> dict:
    """
    probs: ndarray (N, 3) with probabilities for classes [-1,0,1] mapped to [0,1,2].
    """
    back_cfg = cfg["backtest"]
    long_th = back_cfg["long_threshold"]
    short_th = back_cfg["short_threshold"]
    tc_bps = back_cfg["transaction_cost_bps"]

    # Map probabilities to P(up)
    p_up = probs[:, 2]  # class index 2 = label 1 (up)
    p_down = probs[:, 0]

    positions = np.zeros(len(p_up))
    positions[p_up > long_th] = 1.0
    positions[p_up < short_th] = -1.0

    # Price series for realised returns
    mid = features["mid_price"].values
    rets = np.zeros_like(mid)
    rets[:-1] = (mid[1:] - mid[:-1]) / mid[:-1]

    # Strategy returns: position * next-step return
    strat_rets = positions[:-1] * rets[1:]

    # Transaction costs (very simple)
    pos_changes = np.abs(np.diff(positions))
    tc = tc_bps / 10000.0 * pos_changes  # cost per unit turnover
    tc = np.concatenate([[0.0], tc])     # align length
    net_rets = strat_rets - tc[:-1]

    cum_pnl = np.cumsum(net_rets)
    sharpe = np.mean(net_rets) / (np.std(net_rets) + 1e-9) * np.sqrt(252 * 6.5 * 60)  # fudge factor

    results = {
        "mean_return": float(np.mean(net_rets)),
        "volatility": float(np.std(net_rets)),
        "sharpe": float(sharpe),
        "max_drawdown": float(np.min(cum_pnl - np.maximum.accumulate(cum_pnl))),
        "final_pnl": float(cum_pnl[-1]),
    }

    return results

def main(backtest_config_path: str, model_config_path: str = "config/config.yaml"):
    back_cfg = load_config(backtest_config_path)
    cfg = load_config(model_config_path)

    features_path = back_cfg["paths"]["features_path"]
    model_dir = cfg["paths"]["model_dir"]
    report_dir = back_cfg["paths"]["report_dir"]

    Path(report_dir).mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(features_path)
    X = df.drop(columns=["label"]).values

    model_path = os.path.join(model_dir, "model_lightgbm.txt")
    model = lgb.Booster(model_file=model_path)

    probs = model.predict(X)
    results = backtest(df, probs, {"backtest": back_cfg["backtest"]})

    out_path = os.path.join(report_dir, "backtest_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print("Backtest results:")
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/backtest.yaml")
    parser.add_argument("--model_config", type=str, default="config/config.yaml")
    args = parser.parse_args()
    main(args.config, args.model_config)