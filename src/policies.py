"""src/policies.py – Autoscaling decision policies."""

import math


def simple_ceiling(pred: float, capacity: int) -> int:
    return max(1, math.ceil(pred / capacity))


def buffered(pred: float, capacity: int, buffer: float = 1.15) -> int:
    return max(1, math.ceil((pred * buffer) / capacity))


def confidence_aware(yhat_upper: float, capacity: int) -> int:
    return max(1, math.ceil(yhat_upper / capacity))


def policy_aware(
    pred: float,
    capacity: int,
    current: int,
    last_scale_min,
    now_min: int,
    cooldown: int = 10,
    down_thresh: float = 0.6,
    min_c: int = 1,
    max_c: int = 250,   # raised from 50 — real traffic peaks at ~4500 req/min;
                        # with capacity=25 that needs up to 180 containers.
                        # A hard cap of 50 silently under-provisions at peak.
):
    """
    Incremental ±1 scaling with cooldown.

    Returns (new_container_count, did_scale: bool).
    """
    if last_scale_min is not None and (now_min - last_scale_min) < cooldown:
        return current, False

    need = pred / capacity
    if need > current:
        return min(current + 1, max_c), True
    elif need < current * down_thresh:
        return max(current - 1, min_c), True
    return current, False
