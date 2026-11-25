"""Target transform for AO erosion-yield regression.

The MISSE-2 erosion yield spans several orders of magnitude (~1e-26 to ~1e-23
cm^3/atom), so every model is fit against ``log10(y + eps)`` rather than the raw
target. This module builds a scikit-learn ``FunctionTransformer`` that performs
that forward/inverse mapping, wrapped in a small ``TargetTransformSpec`` that
also records the epsilon shift and a human-readable note for the run report.

``eps`` is chosen automatically:

* all targets positive  -> ``eps = 0``            (plain log10)
* some target <= 0       -> ``eps = -min(y) + 0.1 * min_positive`` so that
  ``log10(y + eps)`` is finite for every row.

This is the single piece of the former ``src/train_eval.py`` that the live
pipeline (``scripts/train_and_evaluate.py``) still depends on; the rest of that
module belonged to a superseded experiment harness and has been removed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List

import numpy as np
from sklearn.preprocessing import FunctionTransformer


@dataclass
class TargetTransformSpec:
    """Bundle of the fitted transformer plus metadata for reporting."""

    transformer: Any        # sklearn FunctionTransformer (log10(y+eps) <-> 10**y - eps)
    transform_name: str     # human label, e.g. "log10(y + eps)"
    log_base: str           # "log10"
    epsilon: float          # additive shift applied before the log
    note: str | None        # explanation when a non-zero eps was needed


def _log10_with_eps(values: Any, eps: float) -> np.ndarray:
    """Forward transform: y -> log10(y + eps)."""
    return np.log10(np.asarray(values, dtype=float) + eps)


def _pow10_minus_eps(values: Any, eps: float) -> np.ndarray:
    """Inverse transform: z -> 10**z - eps (back to original units)."""
    return np.power(10.0, np.asarray(values, dtype=float)) - eps


def make_target_transformer(y: List[float]) -> TargetTransformSpec:
    """Build the log10(y + eps) target transformer for target vector ``y``.

    The epsilon shift keeps the log finite even if the target contains zeros or
    negatives; when every target is strictly positive, eps is exactly 0 so the
    transform is a plain log10.
    """
    y_np = np.asarray(y, dtype=float)
    min_y = float(np.min(y_np))
    positive = y_np[y_np > 0]
    min_pos = float(np.min(positive)) if positive.size > 0 else None

    if min_y > 0.0:
        epsilon = 0.0
        note = None
    elif min_pos is not None:
        # Shift just past the most-negative value so log10 stays defined, keeping
        # the offset small relative to the smallest positive target.
        epsilon = max(1e-40, -min_y + 0.1 * min_pos)
        note = (
            f"Detected non-positive targets (min={min_y:.3e}); using epsilon={epsilon:.3e} "
            "computed as -min(y) + 0.1*min_positive."
        )
    else:
        epsilon = max(1e-40, -min_y + 1e-40)
        note = (
            "Detected non-positive targets with no positive entries; using epsilon="
            f"{epsilon:.3e} so log10(y+eps) is defined."
        )

    transformer = FunctionTransformer(
        func=_log10_with_eps,
        inverse_func=_pow10_minus_eps,
        kw_args={"eps": epsilon},
        inv_kw_args={"eps": epsilon},
        validate=False,
    )
    return TargetTransformSpec(
        transformer=transformer,
        transform_name="log10(y + eps)",
        log_base="log10",
        epsilon=float(epsilon),
        note=note,
    )
