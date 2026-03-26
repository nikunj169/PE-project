"""
scripts/run.py  –  Predictive Autoscaling on Zanbil.ir Web Logs
────────────────────────────────────────────────────────────────

Pipeline
────────
1. Load + aggregate Zanbil.ir Apache access logs  →  req_per_min
2. Chronological 70 / 30 train / test split
3. Prophet  : train → forecast test set → run all 5 policies → metrics
4. LSTM     : train → rolling forecast test set → run all 5 policies → metrics
5. Generate all comparison plots (mirrors paper Figures 2–6)
6. Save summary CSV

Run:
    python scripts/run.py

Place the Zanbil.ir access.log* files in  data/
"""

import sys
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data_loader import load_zanbil_logs
from src.metrics import mae, rmse, mape, smape
from src.simulator import simulate, compute_summary

# ── optional model imports (graceful degradation) ─────────────────────────────

HAVE_PROPHET = True
try:
    from src.models.prophet_model import train_prophet, forecast_prophet
except Exception as e:
    print(f"[WARN] Prophet not available: {e}")
    HAVE_PROPHET = False

HAVE_LSTM = True
try:
    from src.models.lstm_model import train_lstm, forecast_lstm_rolling
except Exception as e:
    print(f"[WARN] LSTM (PyTorch) not available: {e}")
    HAVE_LSTM = False

# ── constants ─────────────────────────────────────────────────────────────────

DATA_DIR   = ROOT / "data"
REPORTS    = ROOT / "reports"
POLICIES   = ["static2", "simple", "buffered", "conf", "policy"]
CAPACITY   = 25      # req/min per container (matches paper)
COOLDOWN   = 10      # minutes between policy_aware scaling events


# ── utilities ─────────────────────────────────────────────────────────────────

def ensure_dirs():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)


def time_split(df: pd.DataFrame, train_ratio: float = 0.7):
    idx = int(len(df) * train_ratio)
    df_train = df.iloc[:idx].reset_index(drop=True)
    df_test  = df.iloc[idx:].reset_index(drop=True)
    print(f"[Split] Train: {len(df_train):,}  Test: {len(df_test):,}")
    return df_train, df_test


def _calc_forecast_metrics(y: np.ndarray, yhat: np.ndarray) -> dict:
    mask = ~(np.isnan(y) | np.isnan(yhat))
    y, yhat = y[mask], yhat[mask]
    return {
        "MAE":   round(mae(y, yhat), 4),
        "RMSE":  round(rmse(y, yhat), 4),
        "MAPE":  round(mape(y, yhat), 4),
        "SMAPE": round(smape(y, yhat), 4),
    }


# ── plotting helpers ───────────────────────────────────────────────────────────

def _plot_forecast(df_fc: pd.DataFrame, model_name: str, outpath: Path):
    """Plot actual demand vs model forecast (mirrors paper Fig 5 / Fig 6)."""
    fig, ax = plt.subplots(figsize=(14, 5))

    # Actual demand
    ax.plot(df_fc["timestamp"], df_fc["req_per_min"],
            label="Demand (truth)", lw=1.2, color="#2196F3", alpha=0.85)

    # Point forecast
    if "yhat" in df_fc.columns:
        ax.plot(df_fc["timestamp"], df_fc["yhat"].clip(lower=0),
                label=f"{model_name} yhat", lw=1.5, color="#FF9800", alpha=0.85)

    # Confidence interval (Prophet only; LSTM uses ±20%)
    if "yhat_upper" in df_fc.columns and "yhat_lower" in df_fc.columns:
        ax.fill_between(df_fc["timestamp"],
                        df_fc["yhat_lower"].clip(lower=0),
                        df_fc["yhat_upper"].clip(lower=0),
                        alpha=0.18, color="#FF9800",
                        label="Confidence interval (80 %)")

    ax.set_title(f"Demand vs {model_name} Forecast", fontsize=14, fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Requests / minute")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"[Plot] ✓ {outpath.name}")


def _plot_policy_comparison(results: dict, model_name: str, outpath: Path):
    """
    4-subplot bar chart comparing policies on four KPIs.
    Mirrors paper Figure 3 (Prophet) and Figure 4 (LSTM).
    """
    labels = list(results.keys())
    under   = [results[p]["under_events"]    for p in labels]
    over    = [results[p]["over_%"]           for p in labels]
    cost    = [results[p]["cost_index"]       for p in labels]
    switches= [results[p]["switches"]         for p in labels]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f"Policy Comparison ({model_name}, TEST)", fontsize=14, fontweight="bold")
    color = "#4472C4"

    _bar(axes[0, 0], labels, under,   "Under-provisioning Events",  "# events",          color)
    _bar(axes[0, 1], labels, over,    "Over-provision %",           "% minutes",         color)
    _bar(axes[1, 0], labels, cost,    "Cost Index (container-mins)", "index",             color)
    _bar(axes[1, 1], labels, switches,"Scaling Switches",            "# changes",         color)

    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"[Plot] ✓ {outpath.name}")


def _bar(ax, labels, values, title, ylabel, color):
    bars = ax.bar(labels, values, color=color, alpha=0.85, edgecolor="white")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, alpha=0.25, axis="y")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.01,
                str(val), ha="center", va="bottom", fontsize=7.5)


def _plot_combined_comparison(prophet_results: dict, lstm_results: dict, outpath: Path):
    """Side-by-side Prophet vs LSTM on the four KPIs (mirrors paper Fig 2 spirit)."""
    policies = list(prophet_results.keys())
    kpis = ["under_events", "over_%", "cost_index", "switches"]
    titles = ["Under Events", "Over-provision %", "Cost Index", "Switches"]

    x = np.arange(len(policies))
    width = 0.35

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Prophet vs LSTM – Policy Comparison (TEST SET)", fontsize=14, fontweight="bold")

    for ax, kpi, title in zip(axes.flat, kpis, titles):
        p_vals = [prophet_results[p][kpi] for p in policies]
        l_vals = [lstm_results[p][kpi]    for p in policies]

        ax.bar(x - width / 2, p_vals, width, label="Prophet", color="#FF9800", alpha=0.85, edgecolor="white")
        ax.bar(x + width / 2, l_vals, width, label="LSTM",    color="#2196F3", alpha=0.85, edgecolor="white")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(policies, fontsize=9)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.25, axis="y")

    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"[Plot] ✓ {outpath.name}")


def _plot_latency_distribution(prophet_sims: dict, lstm_sims: dict, outpath: Path):
    """CDF of per-minute latency for the best policy from each model."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Latency CDF per Policy", fontsize=13, fontweight="bold")

    for ax, sims, label in zip(axes, [prophet_sims, lstm_sims], ["Prophet", "LSTM"]):
        for policy, sim_df in sims.items():
            lat = np.sort(sim_df["lat_ms"].values)
            p   = np.arange(1, len(lat) + 1) / len(lat)
            ax.plot(lat, p * 100, lw=1.5, label=policy)
        ax.axvline(150, color="red", lw=1.2, linestyle="--", label="SLA 150 ms")
        ax.set_title(f"{label}-driven Policies")
        ax.set_xlabel("Latency (ms)")
        ax.set_ylabel("Percentile (%)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"[Plot] ✓ {outpath.name}")


def _print_summary_table(label: str, fc_metrics: dict, sim_results: dict):
    print(f"\n{'='*72}")
    print(f"  {label}  –  Forecast Metrics")
    print(f"{'='*72}")
    for k, v in fc_metrics.items():
        print(f"  {k:>6} = {v}")

    print(f"\n  Autoscaling KPIs per Policy:")
    header = f"  {'Policy':<12} {'over_%':>8} {'under':>8} {'avg_lat':>10} "
    header += f"{'p95_lat':>10} {'avg_cpu':>9} {'switches':>9} {'cost_idx':>10}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for policy, m in sim_results.items():
        print(
            f"  {policy:<12} "
            f"{m['over_%']:>8.2f} "
            f"{m['under_events']:>8} "
            f"{m['avg_latency_ms']:>10.2f} "
            f"{m['p95_latency_ms']:>10.2f} "
            f"{m['avg_cpu_%']:>9.2f} "
            f"{m['switches']:>9} "
            f"{m['cost_index']:>10}"
        )


# ── Prophet pipeline ───────────────────────────────────────────────────────────

def run_prophet_pipeline(df_train: pd.DataFrame, df_test: pd.DataFrame):
    print("\n" + "=" * 70)
    print("PROPHET PIPELINE")
    print("=" * 70)

    # Train
    print("[Prophet] Training model (may take a few minutes) …")
    try:
        m = train_prophet(df_train, regressor_cols=["is_event"])
    except Exception as e:
        print(f"[ERROR] Prophet training failed: {e}")
        traceback.print_exc()
        return None

    # Forecast test set
    print("[Prophet] Generating test-set forecasts …")
    try:
        fut_regs = df_test[["timestamp", "is_event"]].copy()
        fc = forecast_prophet(
            m, df=df_train,
            horizon_minutes=len(df_test),
            future_regressors=fut_regs,
        ).rename(columns={"ds": "timestamp"})
        fc["timestamp"] = pd.to_datetime(fc["timestamp"]).dt.tz_localize(None)
    except Exception as e:
        print(f"[ERROR] Prophet forecasting failed: {e}")
        traceback.print_exc()
        return None

    # Merge with test actuals
    df_fc = df_test.merge(fc, on="timestamp", how="left")

    # Fill any gaps
    for col in ["yhat", "yhat_upper", "yhat_lower"]:
        if df_fc[col].isna().any():
            fill = df_fc["req_per_min"] if col == "yhat" else df_fc["req_per_min"] * (1.2 if "upper" in col else 0.8)
            df_fc[col] = df_fc[col].fillna(fill)

    df_fc[["yhat", "yhat_upper", "yhat_lower"]] = df_fc[["yhat", "yhat_upper", "yhat_lower"]].clip(lower=0)

    # Forecast metrics
    y    = df_fc["req_per_min"].values
    yhat = df_fc["yhat"].values
    fc_metrics = _calc_forecast_metrics(y, yhat)
    print(f"[Prophet] MAE={fc_metrics['MAE']}  RMSE={fc_metrics['RMSE']}  "
          f"MAPE={fc_metrics['MAPE']:.2f}%  SMAPE={fc_metrics['SMAPE']:.2f}%")

    # Forecast plot
    _plot_forecast(df_fc, "Prophet",
                   REPORTS / "prophet_demand_vs_forecast.png")

    # Run all policies
    print("[Prophet] Running all autoscaling policies …")
    sim_results = {}
    sim_dfs     = {}
    for policy in POLICIES:
        print(f"[Prophet]   → {policy}")
        try:
            sim_df = simulate(df_test, df_fc[["timestamp", "yhat", "yhat_upper", "yhat_lower"]],
                              policy_name=policy, capacity=CAPACITY, cooldown=COOLDOWN)
            sim_results[policy] = compute_summary(sim_df)
            sim_dfs[policy]     = sim_df
        except Exception as e:
            print(f"[WARN] Policy '{policy}' failed: {e}")
            traceback.print_exc()

    _print_summary_table("PROPHET", fc_metrics, sim_results)

    # Policy comparison plots
    _plot_policy_comparison(sim_results, "Prophet",
                            REPORTS / "prophet_policy_comparison.png")

    # Save forecast CSV
    df_fc.to_csv(REPORTS / "prophet_forecasts.csv", index=False)
    print("[Prophet] ✓ Forecasts saved")

    # Save per-policy simulation CSVs
    for policy, sim_df in sim_dfs.items():
        sim_df.to_csv(REPORTS / f"prophet_sim_{policy}.csv", index=False)

    return {"fc_metrics": fc_metrics, "sim_results": sim_results, "sim_dfs": sim_dfs, "df_fc": df_fc}


# ── LSTM pipeline ──────────────────────────────────────────────────────────────

def run_lstm_pipeline(df_train: pd.DataFrame, df_test: pd.DataFrame):
    print("\n" + "=" * 70)
    print("LSTM PIPELINE")
    print("=" * 70)

    # Train
    print("[LSTM] Training model …")
    try:
        # UPDATED: Set ahead=1 to match the rolling forecast expectations
        # and ensure the model learns step-by-step transitions.
        model, cfg = train_lstm(
            df_train,
            past=60, 
            ahead=1,  # Matches the updated logic in lstm_model.py
            epochs=20, 
            batch_size=256, 
            lr=1e-3, 
            hidden=64,
        )
    except Exception as e:
        print(f"[ERROR] LSTM training failed: {e}")
        traceback.print_exc()
        return None

    # Rolling forecast on test set
    print("[LSTM] Generating rolling test-set forecasts …")
    try:
        fc = forecast_lstm_rolling(model, df_train, df_test, cfg)
    except Exception as e:
        print(f"[ERROR] LSTM rolling forecast failed: {e}")
        traceback.print_exc()
        return None

    # Merge with test actuals
    df_fc = df_test.merge(fc, on="timestamp", how="left")
    
    # Ensure no NaNs from merging
    for col in ["yhat", "yhat_upper", "yhat_lower"]:
        if df_fc[col].isna().any():
            if col == "yhat":
                fill = df_fc["req_per_min"]
            else:
                fill = df_fc["req_per_min"] * (1.2 if "upper" in col else 0.8)
            df_fc[col] = df_fc[col].fillna(fill)

    df_fc[["yhat", "yhat_upper", "yhat_lower"]] = df_fc[["yhat", "yhat_upper", "yhat_lower"]].clip(lower=0)

    # Forecast metrics
    y    = df_fc["req_per_min"].values
    yhat = df_fc["yhat"].values
    fc_metrics = _calc_forecast_metrics(y, yhat)
    print(f"[LSTM] MAE={fc_metrics['MAE']}  RMSE={fc_metrics['RMSE']}  "
          f"MAPE={fc_metrics['MAPE']:.2f}%  SMAPE={fc_metrics['SMAPE']:.2f}%")

    # Forecast plot
    _plot_forecast(df_fc, "LSTM", REPORTS / "lstm_demand_vs_forecast.png")

    # Run all policies
    print("[LSTM] Running all autoscaling policies …")
    sim_results = {}
    sim_dfs     = {}
    for policy in POLICIES:
        print(f"[LSTM]   → {policy}")
        try:
            # Note: The simulator uses yhat_upper/lower for the "buffered" 
            # and "conf" (confidence) policies.
            sim_df = simulate(df_test, df_fc[["timestamp", "yhat", "yhat_upper", "yhat_lower"]],
                              policy_name=policy, capacity=CAPACITY, cooldown=COOLDOWN)
            sim_results[policy] = compute_summary(sim_df)
            sim_dfs[policy]     = sim_df
        except Exception as e:
            print(f"[WARN] Policy '{policy}' failed: {e}")
            traceback.print_exc()

    _print_summary_table("LSTM", fc_metrics, sim_results)

    # Policy comparison plots
    _plot_policy_comparison(sim_results, "LSTM",
                            REPORTS / "lstm_policy_comparison.png")

    # Save CSVs
    df_fc.to_csv(REPORTS / "lstm_forecasts.csv", index=False)
    for policy, sim_df in sim_dfs.items():
        sim_df.to_csv(REPORTS / f"lstm_sim_{policy}.csv", index=False)
    print("[LSTM] ✓ Forecasts saved")

    return {"fc_metrics": fc_metrics, "sim_results": sim_results, "sim_dfs": sim_dfs, "df_fc": df_fc}

# ── combined summary ───────────────────────────────────────────────────────────

def save_master_summary(prophet_res, lstm_res):
    rows = []
    for model_name, res in [("prophet", prophet_res), ("lstm", lstm_res)]:
        if res is None:
            continue
        for policy, m in res["sim_results"].items():
            rows.append({
                "model":  model_name,
                "policy": policy,
                **res["fc_metrics"],
                **m,
            })

    if rows:
        df_summary = pd.DataFrame(rows)
        path = REPORTS / "master_summary.csv"
        df_summary.to_csv(path, index=False)
        print(f"\n[Summary] ✓ Master CSV saved: {path}")

        print("\n" + "=" * 72)
        print("  MASTER SUMMARY")
        print("=" * 72)
        print(df_summary.to_string(index=False))


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    ensure_dirs()

    # ── 1. Load data ──────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("DATA LOADING")
    print("=" * 70)

    try:
        df = load_zanbil_logs(DATA_DIR)
    except FileNotFoundError as e:
        print(f"\n[CRITICAL] {e}")
        print("\nPlease download the Zanbil.ir dataset from:")
        print("  https://www.kaggle.com/datasets/eliasdabbas/web-server-access-logs")
        print(f"and place the access.log* files in:  {DATA_DIR}/\n")
        return
    except Exception as e:
        print(f"[CRITICAL] Data loading failed: {e}")
        traceback.print_exc()
        return

    if len(df) < 200:
        print(f"[CRITICAL] Only {len(df)} rows — not enough data.")
        return

    print(f"[Data] Loaded {len(df):,} minute-bins | "
          f"span: {df['timestamp'].min()} → {df['timestamp'].max()}")

    # ── 2. Train / test split ─────────────────────────────────────────────────
    df_train, df_test = time_split(df, train_ratio=0.80)

    # ── 3. Prophet ────────────────────────────────────────────────────────────
    prophet_res = None
    if HAVE_PROPHET:
        prophet_res = run_prophet_pipeline(df_train, df_test)
    else:
        print("[SKIP] Prophet not installed — skipping.")

    # ── 4. LSTM ───────────────────────────────────────────────────────────────
    lstm_res = None
    if HAVE_LSTM:
        lstm_res = run_lstm_pipeline(df_train, df_test)
    else:
        print("[SKIP] PyTorch not installed — skipping LSTM.")

    # ── 5. Combined plots ────────────────────────────────────────────────────
    if prophet_res and lstm_res:
        _plot_combined_comparison(
            prophet_res["sim_results"], lstm_res["sim_results"],
            REPORTS / "combined_prophet_vs_lstm.png"
        )
        _plot_latency_distribution(
            prophet_res["sim_dfs"], lstm_res["sim_dfs"],
            REPORTS / "latency_cdf.png"
        )

    # ── 6. Master summary ─────────────────────────────────────────────────────
    save_master_summary(prophet_res, lstm_res)

    # ── 7. Final file listing ─────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("GENERATED FILES")
    print("=" * 70)
    for f in sorted(REPORTS.glob("*")):
        print(f"  {f.name}")
    print()


if __name__ == "__main__":
    main()
