"""Per-filter beam-width/beam-center fitting, matching thz-image-explorer's
`src/psf_tool/fitting.rs`. Unlike the old (pre-2.0) pipeline, X and Y are
fitted independently — the caller runs this once per axis file.

The fit reproduces the Rust one step for step: the same error-function
approximation, the same Nelder-Mead solver (argmin's, with its default
coefficients and stopping rule), bounds enforced as a cost penalty. On flat,
noise-dominated profiles (the highest filters) the result depends on the
solver's path, so a different optimizer would not land on the same values."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
from scipy import signal

__all__ = [
    "error_function", "compute_intensity",
    "MeanBeamFit", "fit_mean_beam",
    "BeamFitParams", "BeamWidthFits", "fit_beam_widths",
]

_SQRT_2 = math.sqrt(2.0)
_OUT_OF_BOUNDS_COST = 1e10
_MAX_ITERS = 8000


def _erf(x):
    """Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7), as used by the Rust side."""
    a1, a2, a3, a4, a5 = 0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429
    p = 0.3275911
    x = np.asarray(x, dtype=np.float64)
    sign = np.copysign(1.0, x)
    x = np.abs(x)
    t = 1.0 / (1.0 + p * x)
    y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * np.exp(-x * x)
    return sign * y


def error_function(x, x0, w):
    return (1.0 + _erf(_SQRT_2 * (np.asarray(x, dtype=np.float64) - x0) / w)) / 2.0


def compute_intensity(traces: np.ndarray) -> np.ndarray:
    """Sum-of-squares intensity per position, normalized to [0, 1]."""
    # Summed left to right (cumsum), like the Rust loop, rather than pairwise.
    intensity = np.cumsum(np.asarray(traces, dtype=np.float64) ** 2, axis=1)[:, -1]
    min_val = np.min(intensity)
    max_val = np.max(intensity)
    if abs(max_val - min_val) > 1e-10:
        intensity = (intensity - min_val) / (max_val - min_val)
    return intensity


Bounds = Tuple[Tuple[float, float], Tuple[float, float]]


def _nelder_mead(cost: Callable[[np.ndarray], float], p0: Sequence[float]) -> np.ndarray:
    """argmin 0.11's NelderMead with its defaults: reflection 1, expansion 2,
    contraction 0.5, shrink 0.5; stops when the standard deviation of the
    simplex's costs drops below f64 epsilon, or after 8000 iterations."""
    start = [np.array([p0[0], p0[1]], dtype=np.float64),
             np.array([p0[0] + 0.1, p0[1]], dtype=np.float64),
             np.array([p0[0], p0[1] + 0.1], dtype=np.float64)]
    simplex = sorted(((p, cost(p)) for p in start), key=lambda pc: pc[1])
    eps = np.finfo(np.float64).eps

    def shrink(simplex):
        best = simplex[0][0]
        return [simplex[0]] + [(q, cost(q)) for q in (best + (p - best) * 0.5 for p, _ in simplex[1:])]

    for _ in range(_MAX_ITERS):
        costs = np.array([c for _, c in simplex])
        mean = costs.sum() / 3.0
        if math.sqrt(np.sum((costs - mean) ** 2) / 2.0) < eps:
            break
        (p_best, c_best), (_, c_second), (p_worst, c_worst) = simplex
        centroid = (simplex[0][0] + simplex[1][0]) * 0.5
        xr = centroid + (centroid - p_worst) * 1.0
        cr = cost(xr)
        if c_second > cr >= c_best:
            simplex[2] = (xr, cr)
        elif cr < c_best:
            xe = centroid + (xr - centroid) * 2.0
            ce = cost(xe)
            simplex[2] = (xe, ce) if ce < cr else (xr, cr)
        elif cr < c_worst:
            xc = centroid + (xr - centroid) * 0.5
            cc = cost(xc)
            if cc <= cr:
                simplex[2] = (xc, cc)
            else:
                simplex = shrink(simplex)
        else:
            xc = centroid + (p_worst - centroid) * 0.5
            cc = cost(xc)
            if cc < c_worst:
                simplex[2] = (xc, cc)
            else:
                simplex = shrink(simplex)
        simplex.sort(key=lambda pc: pc[1])
    return simplex[0][0]


def _fit_error_function(positions, intensity, p0, bounds: Optional[Bounds] = None) -> np.ndarray:
    positions = np.asarray(positions, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)

    def cost(p):
        x0, w = p
        if bounds is not None:
            (lo_x0, lo_w), (hi_x0, hi_w) = bounds
            if x0 < lo_x0 or x0 > hi_x0 or w < lo_w or w > hi_w:
                return _OUT_OF_BOUNDS_COST
        r = intensity - error_function(positions, x0, w)
        return float(np.cumsum(r * r)[-1])

    return _nelder_mead(cost, p0)


@dataclass
class MeanBeamFit:
    x0: float
    popt: np.ndarray  # [x0, w]


def fit_mean_beam(positions, traces) -> MeanBeamFit:
    """Fit an error function to the (unfiltered) intensity profile to get an
    initial center/width estimate."""
    popt = _fit_error_function(positions, compute_intensity(traces), [0.0, 10.0])
    return MeanBeamFit(x0=float(popt[0]), popt=popt)


@dataclass
class BeamFitParams:
    w_max: float = 30.0
    use_monotonicity_constraint: bool = True


@dataclass
class BeamWidthFits:
    popt: np.ndarray  # shape (n_filters, 2): [center, width] per filter


def fit_beam_widths(mean_fit: MeanBeamFit, positions, traces, filters: np.ndarray,
                     fit_params: BeamFitParams,
                     progress_callback: Optional[Callable[[int, int], bool]] = None) -> BeamWidthFits:
    """Fit beam center/width per filter frequency, carrying the previous
    filter's fit forward as the initial guess (and, if
    `use_monotonicity_constraint`, tightening the bounds around it)."""
    positions = np.asarray(positions, dtype=np.float64)
    traces = np.asarray(traces, dtype=np.float64)
    n_filters = filters.shape[0]
    popt_out = np.zeros((n_filters, 2))

    w_max = fit_params.w_max
    range_max = w_max * 1.5
    bounds: Bounds = ((-range_max / 2.0, 0.01), (range_max / 2.0, w_max))
    p0 = np.array([mean_fit.popt[0], w_max])

    for nf in range(n_filters):
        # The filters are symmetric, so convolution and the Rust side's
        # correlation give the same result.
        filtered = signal.oaconvolve(traces, filters[nf][None, :], mode="same", axes=1)
        popt = _fit_error_function(positions, compute_intensity(filtered), p0, bounds)

        offset, w = popt[0], popt[1]
        if fit_params.use_monotonicity_constraint:
            bounds = ((-w / 2.0 + offset, 0.0), (w / 2.0 + offset, w))
        else:
            bounds = ((-range_max / 2.0, 0.01), (range_max / 2.0, w_max))

        popt_out[nf, 0] = popt[0]
        popt_out[nf, 1] = abs(popt[1])
        p0 = popt

        if progress_callback is not None and not progress_callback(nf + 1, n_filters):
            raise RuntimeError("Cancelled")

    return BeamWidthFits(popt=popt_out)
