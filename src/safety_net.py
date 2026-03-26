"""src/safety_net.py – Infrastructure performance model and safety override."""


def capacity_latency(
    cpu_perc_per_over: float = 2.5,
    base_latency: float = 40.0,
    alpha: float = 2.0,
    beta: float = 1.5,
):
    """
    Returns a callable  f(demand, containers, capacity_per_container)
    → (latency_ms: float, avg_cpu_percent: float)

    Model
    -----
    * Under load  (demand/container ≤ capacity): latency = base_latency ms
    * Over  load  (demand/container  > capacity): latency grows as a power-law
      above the overload magnitude.
    * CPU scales linearly up to 70 % at full capacity, then continues above.
    """
    def f(demand: float, containers: int, C: int):
        containers = max(1, containers)
        per = demand / containers           # req/min per container
        if per <= C:
            latency = base_latency
            cpu = min(100.0, (per / C) * 70.0)
        else:
            overload = per - C
            latency = base_latency + alpha * (overload ** beta)
            cpu = min(100.0, 70.0 + (per / C - 1) * cpu_perc_per_over * 100 / 2.5)
        return latency, cpu

    return f


def safety_override(
    latency: float,
    cpu: float,
    latency_sla: float = 150.0,
    cpu_sla: float = 90.0,
) -> bool:
    """Return True if either SLA constraint is violated."""
    return (latency > latency_sla) or (cpu > cpu_sla)
