"""
scripts/eda.py
──────────────
Exploratory data analysis of the Zanbil.ir access-log dataset.

Run:
    python scripts/eda.py

Outputs (saved to reports/eda_*.png):
    eda_timeseries.png       – full req/min timeline + event flags
    eda_hourly_heatmap.png   – mean req/min  heatmap (hour × weekday)
    eda_diurnal.png          – average hourly profile
    eda_distribution.png     – req/min histogram + ECDF
    eda_autocorr.png         – partial autocorrelation plot (first 120 lags)
    eda_weekly.png           – average profile by day-of-week
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_pacf

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.data_loader import load_zanbil_logs

REPORTS = ROOT / "reports"
DATA_DIR = ROOT / "data"

WEEKDAY_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# ── helpers ────────────────────────────────────────────────────────────────────

def _save(fig, name: str):
    path = REPORTS / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[EDA] ✓ {path}")


# ── individual plots ────────────────────────────────────────────────────────────

def plot_timeseries(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(16, 4))

    ax.plot(df["timestamp"], df["req_per_min"], lw=0.6, color="#2196F3", label="req/min")

    events = df[df["is_event"] == 1]
    ax.scatter(events["timestamp"], events["req_per_min"],
               color="red", s=6, zorder=5, label=f"Flash-crowd events ({len(events):,})")

    ax.set_title("Zanbil.ir – Request Rate Over Time", fontsize=13, fontweight="bold")
    ax.set_xlabel("Time")
    ax.set_ylabel("Requests / minute")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, "eda_timeseries.png")


def plot_hourly_heatmap(df: pd.DataFrame):
    df2 = df.copy()
    df2["hour"]    = df2["timestamp"].dt.hour
    df2["weekday"] = df2["timestamp"].dt.weekday   # 0=Mon … 6=Sun

    pivot = df2.pivot_table(values="req_per_min", index="hour", columns="weekday",
                            aggfunc="mean")
    pivot.columns = [WEEKDAY_LABELS[c] for c in pivot.columns]

    fig, ax = plt.subplots(figsize=(10, 7))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd", origin="lower")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(0, 24, 2))
    ax.set_yticklabels([f"{h:02d}:00" for h in range(0, 24, 2)])
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Hour of Day")
    ax.set_title("Mean req/min – Hour × Weekday Heatmap", fontsize=13, fontweight="bold")
    plt.colorbar(im, ax=ax, label="Mean req/min")
    fig.tight_layout()
    _save(fig, "eda_hourly_heatmap.png")


def plot_diurnal(df: pd.DataFrame):
    df2 = df.copy()
    df2["hour"] = df2["timestamp"].dt.hour
    hourly = df2.groupby("hour")["req_per_min"].agg(["mean", "std"]).reset_index()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(hourly["hour"],
                    hourly["mean"] - hourly["std"],
                    hourly["mean"] + hourly["std"],
                    alpha=0.2, color="#2196F3")
    ax.plot(hourly["hour"], hourly["mean"], color="#2196F3", lw=2, marker="o", ms=4)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)], rotation=30, ha="right")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Mean req/min (±1σ)")
    ax.set_title("Average Diurnal Profile", fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, "eda_diurnal.png")


def plot_weekly(df: pd.DataFrame):
    df2 = df.copy()
    df2["weekday"] = df2["timestamp"].dt.weekday
    weekly = df2.groupby("weekday")["req_per_min"].agg(["mean", "std"]).reset_index()

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(weekly["weekday"], weekly["mean"],
                  yerr=weekly["std"], capsize=4, color="#4CAF50", alpha=0.8)
    ax.set_xticks(range(7))
    ax.set_xticklabels(WEEKDAY_LABELS)
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Mean req/min")
    ax.set_title("Average Weekly Profile", fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    _save(fig, "eda_weekly.png")


def plot_distribution(df: pd.DataFrame):
    data = df["req_per_min"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Histogram
    axes[0].hist(data, bins=60, color="#9C27B0", alpha=0.75, edgecolor="white")
    axes[0].axvline(data.mean(), color="red", lw=1.5, linestyle="--", label=f"Mean {data.mean():.1f}")
    axes[0].axvline(data.median(), color="orange", lw=1.5, linestyle="--", label=f"Median {data.median():.1f}")
    axes[0].set_xlabel("req/min")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Request Rate Distribution")
    axes[0].legend(fontsize=9)

    # ECDF
    sorted_data = np.sort(data)
    p = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
    axes[1].plot(sorted_data, p * 100, lw=1.5, color="#9C27B0")
    axes[1].axvline(sorted_data[int(0.95 * len(sorted_data))], color="red",
                    lw=1.2, linestyle="--", label="p95")
    axes[1].axvline(sorted_data[int(0.99 * len(sorted_data))], color="darkred",
                    lw=1.2, linestyle="--", label="p99")
    axes[1].set_xlabel("req/min")
    axes[1].set_ylabel("Percentile (%)")
    axes[1].set_title("ECDF of Request Rate")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Zanbil.ir – Request Rate Distribution", fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save(fig, "eda_distribution.png")


def plot_autocorr(df: pd.DataFrame, lags: int = 180):
    series = df["req_per_min"].values.astype(float)

    fig, ax = plt.subplots(figsize=(12, 4))
    try:
        plot_pacf(series, lags=lags, method="ywm", ax=ax, zero=False,
                  color="#FF5722", alpha=0.8)
    except Exception:
        # Fallback: manual autocorrelation
        acf_vals = [np.corrcoef(series[:-k], series[k:])[0, 1] for k in range(1, lags + 1)]
        ax.bar(range(1, lags + 1), acf_vals, color="#FF5722", alpha=0.7)
        ax.axhline(0, color="black", lw=0.8)
        ax.axhline( 1.96 / np.sqrt(len(series)), color="blue", lw=1, linestyle="--")
        ax.axhline(-1.96 / np.sqrt(len(series)), color="blue", lw=1, linestyle="--")

    ax.set_title(f"Partial Autocorrelation (first {lags} lags)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Lag (minutes)")
    ax.set_ylabel("PACF")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, "eda_autocorr.png")


def print_stats(df: pd.DataFrame):
    print("\n" + "=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)
    rpm = df["req_per_min"]
    span = df["timestamp"].max() - df["timestamp"].min()
    print(f"  Time span    : {df['timestamp'].min()} → {df['timestamp'].max()}")
    print(f"                 ({span.days} days, {span.seconds//3600} hours)")
    print(f"  Total minutes: {len(df):,}")
    print(f"  req/min mean : {rpm.mean():.2f}")
    print(f"  req/min std  : {rpm.std():.2f}")
    print(f"  req/min min  : {rpm.min()}")
    print(f"  req/min p50  : {rpm.median():.1f}")
    print(f"  req/min p95  : {rpm.quantile(0.95):.1f}")
    print(f"  req/min p99  : {rpm.quantile(0.99):.1f}")
    print(f"  req/min max  : {rpm.max()}")
    print(f"  Event flags  : {df['is_event'].sum():,} ({100*df['is_event'].mean():.2f}%)")
    print("=" * 60 + "\n")


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    REPORTS.mkdir(parents=True, exist_ok=True)

    print("[EDA] Loading Zanbil.ir access logs …")
    df = load_zanbil_logs(DATA_DIR)

    print_stats(df)

    print("[EDA] Generating plots …")
    plot_timeseries(df)
    plot_hourly_heatmap(df)
    plot_diurnal(df)
    plot_weekly(df)
    plot_distribution(df)
    plot_autocorr(df)

    print(f"\n[EDA] All plots saved to {REPORTS}/")


if __name__ == "__main__":
    main()
