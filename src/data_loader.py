"""
src/data_loader.py
──────────────────
Parse Zanbil.ir Apache combined-log files into a per-minute demand DataFrame
compatible with the rest of the autoscaling pipeline.

Dataset:  "Web Server Access Logs (Zanbil.ir)"
          https://www.kaggle.com/datasets/eliasdabbas/web-server-access-logs
Format:   Apache combined log (access.log, access.log.1, access.log.2.gz …)
Typical line:
  5.10.85.86 - - [27/Jun/2019:00:00:00 +0330] "GET /image/... HTTP/1.1" 200 1651 "-" "Mozilla/…"
"""

import gzip
import re
from pathlib import Path
from typing import Optional, List

import numpy as np
import pandas as pd

# ── regex for Apache combined log ──────────────────────────────────────────────
_LOG_RE = re.compile(
    r'(?P<ip>\S+)'          # client IP
    r'\s+\S+\s+\S+\s+'     # ident / authuser (usually - -)
    r'\[(?P<dt>[^\]]+)\]'  # [day/Mon/year:HH:MM:SS tz]
    r'\s+"(?P<req>[^"]*)"' # "METHOD /path HTTP/x.x"
    r'\s+(?P<status>\d{3})'# response status
    r'\s+(?P<bytes>\S+)'   # bytes transferred
)

# Formats the Zanbil logs use; we try both in order
_DT_FORMATS = [
    "%d/%b/%Y:%H:%M:%S %z",   # standard with tz (+0330)
    "%d/%b/%Y:%H:%M:%S",      # without tz (rare)
]


def _parse_dt(raw: str) -> Optional[pd.Timestamp]:
    for fmt in _DT_FORMATS:
        try:
            return pd.to_datetime(raw, format=fmt, utc=True)
        except (ValueError, TypeError):
            continue
    return None


def _open_log(path: Path):
    """Return an iterable of text lines, handling .gz transparently."""
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", errors="replace")
    return open(path, "r", errors="replace")


def parse_log_file(filepath: Path) -> pd.DataFrame:
    """
    Parse a single Apache log file.

    Returns
    -------
    DataFrame with columns [timestamp (UTC, tz-aware), status_code (int)]
    """
    records: List[dict] = []
    filepath = Path(filepath)

    with _open_log(filepath) as fh:
        for line in fh:
            m = _LOG_RE.match(line)
            if not m:
                continue
            ts = _parse_dt(m.group("dt"))
            if ts is None:
                continue
            try:
                records.append({"timestamp": ts, "status_code": int(m.group("status"))})
            except ValueError:
                continue

    if not records:
        return pd.DataFrame(columns=["timestamp", "status_code"])
    return pd.DataFrame(records)


# ── flash-crowd event detection ────────────────────────────────────────────────

def _detect_events(series: pd.Series, window: int = 60, z_thresh: float = 3.0) -> pd.Series:
    """
    Flag minutes where request rate is ≥ z_thresh standard deviations above the
    rolling mean — a statistical proxy for flash-crowd / promotion events.

    Parameters
    ----------
    series    : req_per_min Series (integer-indexed)
    window    : rolling window width in minutes
    z_thresh  : number of rolling σ above mean to trigger flag
    """
    roll_mean = series.rolling(window, min_periods=max(1, window // 4)).mean()
    roll_std  = series.rolling(window, min_periods=max(1, window // 4)).std().fillna(0)
    threshold = roll_mean + z_thresh * roll_std
    return (series > threshold).astype(int)


# ── public API ─────────────────────────────────────────────────────────────────

def load_zanbil_logs(
    data_dir: str,
    file_pattern: str = "access.log*",
    max_files: Optional[int] = None,
    min_date: Optional[str] = None,
    max_date: Optional[str] = None,
    event_z_thresh: float = 3.0,
    event_window_min: int = 60,
) -> pd.DataFrame:
    """
    Load all matching log files under *data_dir*, aggregate to 1-minute bins,
    and return a DataFrame ready for the autoscaling pipeline.

    Parameters
    ----------
    data_dir         : directory that contains the .log / .log.N / .log.N.gz files
    file_pattern     : glob pattern (default: "access.log*")
    max_files        : cap on number of log files to read (None = all)
    min_date / max_date : optional ISO-format strings to clip the time range
    event_z_thresh   : z-score threshold for flash-crowd detection
    event_window_min : rolling window (minutes) for event detection

    Returns
    -------
    DataFrame with columns:
        timestamp   (datetime64, tz-naive, UTC-normalized)
        req_per_min (int)
        is_event    (int, 0/1)
    """
    data_dir = Path(data_dir)
    log_files = sorted(data_dir.glob(file_pattern))

    if not log_files:
        raise FileNotFoundError(
            f"No log files found in '{data_dir}' matching pattern '{file_pattern}'.\n"
            "Please place the Zanbil.ir access.log* files there."
        )

    if max_files is not None:
        log_files = log_files[:max_files]

    print(f"[Data] Found {len(log_files)} log file(s) — parsing …")

    dfs: List[pd.DataFrame] = []
    total_raw = 0
    for fp in log_files:
        print(f"[Data]   → {fp.name}")
        df_raw = parse_log_file(fp)
        total_raw += len(df_raw)
        if not df_raw.empty:
            dfs.append(df_raw)

    if not dfs:
        raise ValueError("No valid log entries parsed. Check log file format.")

    combined = pd.concat(dfs, ignore_index=True)
    print(f"[Data] Parsed {total_raw:,} raw log lines → {len(combined):,} valid entries")

    # ── sort & optional date clip ──────────────────────────────────────────────
    combined = combined.sort_values("timestamp").reset_index(drop=True)

    if min_date:
        combined = combined[combined["timestamp"] >= pd.Timestamp(min_date, tz="UTC")]
    if max_date:
        combined = combined[combined["timestamp"] <= pd.Timestamp(max_date, tz="UTC")]

    # ── aggregate to 1-minute bins ─────────────────────────────────────────────
    combined = combined.set_index("timestamp")
    agg = combined.resample("1min").size().reset_index()
    agg.columns = ["timestamp", "req_per_min"]

    # Drop tz info so rest of pipeline (Prophet etc.) receives tz-naive datetimes
    agg["timestamp"] = agg["timestamp"].dt.tz_localize(None)

    # ── fill gaps (minutes with zero requests still exist in time range) ───────
    full_range = pd.date_range(
        start=agg["timestamp"].min(),
        end=agg["timestamp"].max(),
        freq="1min",
    )
    agg = (
        agg.set_index("timestamp")
           .reindex(full_range, fill_value=0)
           .reset_index()
           .rename(columns={"index": "timestamp"})
    )

    # ── floor zeros to 1 (server was never truly idle — monitoring traffic) ───
    agg["req_per_min"] = agg["req_per_min"].clip(lower=1)

    # ── event flags ────────────────────────────────────────────────────────────
    agg["is_event"] = _detect_events(
        agg["req_per_min"],
        window=event_window_min,
        z_thresh=event_z_thresh,
    )

    n_events = int(agg["is_event"].sum())
    print(
        f"[Data] Aggregated to {len(agg):,} minute-bins | "
        f"req_per_min mean={agg['req_per_min'].mean():.1f} "
        f"max={agg['req_per_min'].max()} | "
        f"event flags={n_events} ({100*n_events/len(agg):.2f}%)"
    )
    return agg
