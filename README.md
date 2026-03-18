# Predictive Autoscaling on Zanbil.ir Web Logs

Extension of *"Predictive Autoscaling of Dockerized ML Workloads Using Prophet and LSTM"*  
to a real-world e-commerce HTTP access-log dataset.

---

## What this reproduces

| Paper figure | File generated |
|---|---|
| Fig 2 – summary table | `reports/master_summary.csv` (+ stdout) |
| Fig 3 – Prophet policy bars | `reports/prophet_policy_comparison.png` |
| Fig 4 – LSTM policy bars | `reports/lstm_policy_comparison.png` |
| Fig 5 – Prophet forecast | `reports/prophet_demand_vs_forecast.png` |
| Fig 6 – LSTM forecast | `reports/lstm_demand_vs_forecast.png` |
| (new) Combined comparison | `reports/combined_prophet_vs_lstm.png` |
| (new) Latency CDF | `reports/latency_cdf.png` |

---

## Dataset

**Web Server Access Logs (Zanbil.ir)**  
https://www.kaggle.com/datasets/eliasdabbas/web-server-access-logs

3.3 GB of real Apache access logs from an Iranian e-commerce site (June 2019).  
Contains natural diurnal cycles, weekend dips, and flash-crowd events —  
the same phenomena the paper's synthetic generator tried to replicate.

See `data/README.md` for download instructions.

---

## Quick-start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset → place access.log* files in data/

# 3. (Optional) Explore the data
python scripts/eda.py

# 4. Run the full pipeline
python scripts/run.py
```

---

## Project structure

```
zanbil-autoscaling/
│
├── data/                       ← place access.log* files here
│   └── README.md
│
├── reports/                    ← auto-created; all outputs land here
│
├── src/
│   ├── data_loader.py          ← Apache log parser → req_per_min DataFrame
│   ├── metrics.py              ← MAE / RMSE / MAPE / SMAPE
│   ├── policies.py             ← static2 / simple / buffered / conf / policy_aware
│   ├── safety_net.py           ← latency+CPU model & safety override
│   ├── simulator.py            ← minute-by-minute autoscaling simulator
│   └── models/
│       ├── prophet_model.py    ← Prophet training & forecasting
│       └── lstm_model.py       ← PyTorch LSTM + rolling forecast
│
└── scripts/
    ├── run.py                  ← full pipeline (Prophet + LSTM × 5 policies)
    └── eda.py                  ← exploratory data analysis plots
```

---

## Key changes vs the original paper

| Aspect | Original (paper) | This repo |
|---|---|---|
| Input data | Synthetic 14-day trace | Real Zanbil.ir HTTP logs |
| Data loader | `generate_trading_workload()` (SPY CSV) | `load_zanbil_logs()` (Apache logs) |
| Event detection | Hard-coded flag column | Rolling z-score spike detector |
| LSTM forecasting | Single scalar at end | `forecast_lstm_rolling()` – full test-set DF |
| Policies in run.py | Prophet only | Both models × all 5 policies |
| `simulator.py` | `scaled` state bug | Fixed: reset `scaled=False` each step |
| Output | 3 files | 15+ files: CSVs + PNG plots |

---

## Simulation parameters

| Parameter | Value |
|---|---|
| Capacity per container | 25 req/min |
| Initial containers | 2 |
| Policy-aware cooldown | 10 min |
| Latency SLA | 150 ms |
| CPU SLA | 90 % |
| Train / test split | 70 / 30 (chronological) |
| LSTM input window | 60 min |
| LSTM forecast horizon | 15 min |
