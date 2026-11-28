from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Levers:
    coverage: float = 1.0
    depth: str = "deep"
    routing: bool = False
    provenance: bool = False
    threshold: float = 0.0
    feedback: float = 0.5
    update: str = "base"
    preserve: float = 0.0

    def with_(self, **kw):
        return replace(self, **kw)


def allocate_hours(pool, draws, review_demand=None):
    d_sum = sum(draws.values()) if draws else np.zeros_like(pool)
    rev = np.zeros_like(pool) if review_demand is None else review_demand
    total = d_sum + rev
    scale = np.where(total > pool, pool / np.maximum(total, 1e-12), 1.0)
    actual = {k: v * scale for k, v in draws.items()}
    used = sum(actual.values()) if actual else np.zeros_like(pool)
    review = pool - used
    shortfall = np.where(total > pool, total - pool, 0.0)
    return np.maximum(review, 0.0), actual, shortfall
