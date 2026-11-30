"""Forecast-evaluation statistics."""
import numpy as np


def newey_west_var(d: np.ndarray, lag: int) -> float:
    """Long-run variance with Bartlett weights (Newey and West, 1987)."""
    d = d - d.mean()
    n = len(d)
    v = d @ d / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return v
