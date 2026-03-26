"""
src/simulator.py
────────────────
Minute-by-minute autoscaling simulator.

Policies supported
──────────────────
  static2   – fixed 2-container allocation; only the safety net can override
  simple    – ceil(pred / capacity)
  buffered  – ceil(pred * 1.15 / capacity)
  conf      – ceil(yhat_upper / capacity)   [needs yhat_upper column]
  policy    – incremental ±1 with cooldown

After every allocation decision the safety-net override adds +1 container if
latency > latency_sla or CPU > cpu_sla.
"""

import pandas as pd

from src.policies import simple_ceiling, buffered, confidence_aware, policy_aware
from src.safety_net import capacity_latency, safety_override


_VALID_POLICIES = ("static2", "simple", "buffered", "conf", "policy")


def simulate(
    df: pd.DataFrame,
    forecasts: pd.DataFrame,
    policy_name: str,
    capacity: int = 25,
    init_containers: int = 2,
    cooldown: int = 10,
    latency_sla: float = 150.0,
    cpu_sla: float = 90.0,
) -> pd.DataFrame:
    """
    Run a minute-by-minute autoscaling simulation.

    Parameters
    ----------
    df           : ground-truth DataFrame with columns [timestamp, req_per_min]
    forecasts    : aligned forecast DataFrame with columns [timestamp, yhat]
                   and optionally [yhat_upper, yhat_lower]
    policy_name  : one of static2 | simple | buffered | conf | policy
    capacity     : max req/min a single container can handle
    init_containers : starting container count
    cooldown     : minutes between allowed scaling decisions (policy_aware only)
    latency_sla  : ms threshold for safety-net override
    cpu_sla      : % threshold for safety-net override

    Returns
    -------
    DataFrame with one row per simulated minute containing:
        timestamp, demand, pred, containers, lat_ms, cpu_pct,
        over (int bool), under (int bool), scaled (int bool), policy
    """
    if policy_name not in _VALID_POLICIES:
        raise ValueError(f"Unknown policy '{policy_name}'. Choose from {_VALID_POLICIES}.")

    f_cap = capacity_latency()

    # Pre-index forecasts by timestamp for O(1) lookup
    fc_indexed = forecasts.set_index("timestamp")

    logs = []
    containers = init_containers
    last_scale_min: int | None = None

    df_reset = df.reset_index(drop=True)

    for step, row in df_reset.iterrows():
        ts = row["timestamp"]
        demand = float(row["req_per_min"])

        # ── fetch forecast ────────────────────────────────────────────────────
        if ts in fc_indexed.index:
            fc_row = fc_indexed.loc[ts]
            pred   = float(fc_row["yhat"])
            upper  = float(fc_row.get("yhat_upper", fc_row["yhat"]))
        else:
            # Fallback: use actual demand (perfect foresight) to avoid crash
            pred  = demand
            upper = demand

        # Clamp negatives that some models can produce
        pred  = max(0.0, pred)
        upper = max(0.0, upper)

        # ── policy decision ───────────────────────────────────────────────────
        scaled = False

        if policy_name == "static2":
            # No active scaling; safety net is the only recourse
            pass

        elif policy_name == "simple":
            target = simple_ceiling(pred, capacity)
            if target != containers:
                containers = target
                scaled = True

        elif policy_name == "buffered":
            target = buffered(pred, capacity, buffer=1.15)
            if target != containers:
                containers = target
                scaled = True

        elif policy_name == "conf":
            target = confidence_aware(upper, capacity)
            if target != containers:
                containers = target
                scaled = True

        elif policy_name == "policy":
            new_c, scaled = policy_aware(
                pred, capacity, containers,
                last_scale_min, now_min=step, cooldown=cooldown,
            )
            if scaled:
                containers = new_c

        # ── measure performance ───────────────────────────────────────────────
        latency, cpu = f_cap(demand, containers, capacity)

        # ── safety-net override ───────────────────────────────────────────────
        if safety_override(latency, cpu, latency_sla=latency_sla, cpu_sla=cpu_sla):
            containers += 1
            scaled = True
            latency, cpu = f_cap(demand, containers, capacity)

        if scaled:
            last_scale_min = step

        # over: provisioned capacity exceeds demand by >15 % buffer
        over  = int((containers * capacity) > demand * 1.15)
        under = int(demand > (containers * capacity))

        logs.append({
            "timestamp":  ts,
            "demand":     demand,
            "pred":       pred,
            "containers": containers,
            "lat_ms":     latency,
            "cpu_pct":    cpu,
            "over":       over,
            "under":      under,
            "scaled":     int(scaled),
            "policy":     policy_name,
        })

    return pd.DataFrame(logs)


def compute_summary(sim_df: pd.DataFrame) -> dict:
    """
    Aggregate per-minute simulation logs into scalar KPIs.

    Metrics
    -------
    over_%          : % of minutes where capacity exceeded demand by >15 %
    under_events    : count of minutes where demand exceeded capacity
    avg_latency_ms  : mean latency
    p95_latency_ms  : 95th-percentile latency
    avg_cpu_%       : mean CPU utilisation
    switches        : total scaling events
    cost_index      : Σ containers (container-minutes; proxy for $)
    """
    return {
        "over_%":         round(sim_df["over"].mean() * 100, 2),
        "under_events":   int(sim_df["under"].sum()),
        "avg_latency_ms": round(sim_df["lat_ms"].mean(), 3),
        "p95_latency_ms": round(sim_df["lat_ms"].quantile(0.95), 3),
        "avg_cpu_%":      round(sim_df["cpu_pct"].mean(), 3),
        "switches":       int(sim_df["scaled"].sum()),
        "cost_index":     int(sim_df["containers"].sum()),
    }
