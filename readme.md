# Short-Horizon Price Movement Prediction from Limit Order Book Data

This project uses limit order book (LOB) data to predict short-horizon price movements and evaluates a simple trading strategy based on machine learning signals. It is designed as a research-style repo suitable for quantitative research internship applications.

## 1. Project Overview

- **Goal:** Predict next-horizon (e.g. next 1–10 seconds) mid-price movement using LOB features.
- **Data:** High-frequency limit order book snapshots and trade data for a single liquid instrument.
- **Models:** Gradient boosting (e.g. LightGBM / XGBoost) and optionally deep models (1D CNN / LSTM).
- **Outputs:**
  - Classifier for `up / down / flat` or probability of `up` move.
  - Backtest of a simple long/short strategy using the model output.
  - Performance metrics (Sharpe, hit-rate, drawdowns, turnover).

This repository is intentionally structured like a small research codebase you might find in a quant team.

## 2. Repository Structure

See the directory tree in this README for an overview.

Key directories:
- `src/data/` – Data loading and preprocessing
- `src/features/` – Feature engineering (order flow, spreads, depths)
- `src/models/` – Training and evaluation scripts
- `src/backtest/` – Simple backtest of ML-based trading signals
- `notebooks/` – Exploratory analysis and prototyping
- `reports/` – Final figures and written summary

## 3. Setup

### 3.1. Create environment

```bash
python -m venv venv
source venv/bin/activate   # on Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt