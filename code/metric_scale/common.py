from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np


def fit_log_scale(log_ratio: np.ndarray, sigma: np.ndarray, weights: np.ndarray,
                  delta: float = 1.35) -> tuple[float, float]:
    """V2.2-compatible robust scalar log-scale objective used by the room-wall route."""
    from scipy.optimize import minimize_scalar

    y, s, w = [np.asarray(x, dtype=float) for x in (log_ratio, sigma, weights)]
    if len(y) == 0 or (s <= 0).any() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("empty or invalid scale evidence")
    objective = lambda t: float(np.dot(w, huber((t - y) / s, delta)))
    opt = minimize_scalar(objective, bounds=(float(y.min() - 1), float(y.max() + 1)), method="bounded")
    return float(opt.x), float(opt.fun)


def empirical_ci(samples: list[float] | np.ndarray) -> list[float]:
    return np.quantile(samples, [0.025, 0.975]).tolist()


def ci(samples: list[float] | np.ndarray) -> list[float]:
    """Compatibility alias matching the V2.2 metric_scale.common helper."""
    return empirical_ci(samples)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def huber(value: float | np.ndarray, delta: float) -> float | np.ndarray:
    x = np.asarray(value, dtype=np.float64)
    ax = np.abs(x)
    out = np.where(ax <= delta, 0.5 * x * x, delta * (ax - 0.5 * delta))
    return float(out) if out.ndim == 0 else out


def bounded_minimize(objective: Callable[[float], float], lo: float, hi: float,
                     grid_size: int = 401, refine_steps: int = 80) -> tuple[float, float]:
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        raise ValueError("invalid optimization bounds")
    grid = np.linspace(lo, hi, grid_size)
    losses = np.asarray([objective(float(x)) for x in grid], dtype=np.float64)
    best = int(np.nanargmin(losses))
    left = float(grid[max(0, best - 1)])
    right = float(grid[min(grid_size - 1, best + 1)])
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = right - phi * (right - left)
    d = left + phi * (right - left)
    fc, fd = objective(c), objective(d)
    for _ in range(refine_steps):
        if fc <= fd:
            right, d, fd = d, c, fc
            c = right - phi * (right - left)
            fc = objective(c)
        else:
            left, c, fc = c, d, fd
            d = left + phi * (right - left)
            fd = objective(d)
    alpha = (left + right) / 2.0
    return alpha, float(objective(alpha))


def environment_record() -> dict[str, Any]:
    try:
        import numpy
        numpy_version = numpy.__version__
    except Exception:
        numpy_version = None
    return {"python": sys.version.split()[0], "numpy": numpy_version,
            "platform": platform.platform(), "device": "CPU",
            "gpu_used": False, "model_forward_rerun": False}


def positive_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) and result > 0 else None
