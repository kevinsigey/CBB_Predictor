"""Calibration measurement ported from the NBA predictor's artifact gate.

Only the two measuring functions are kept; the artifact gate itself is not part
of this package. Buckets are equal-count quantiles of the predicted probability,
so a small bucket cannot assert calibration from a handful of games.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def bucket_calibration(y_true, p_pred, n_buckets: int = 5) -> list[dict]:
    """Observed vs predicted rate per bucket of predicted probability.

    Buckets are equal-count quantiles of the predictions, so each holds the same
    number of games and a small bucket cannot assert calibration from two rows.
    Equal-count rather than equal-width on purpose: win probabilities cluster,
    and fixed-width buckets would put almost everything in one.

    The buckets partition the predictions exactly — `sum(n) == len(y)`.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(p_pred, dtype=float)
    if y.shape != p.shape:
        raise ValueError(f"y_true and p_pred must align: {y.shape} vs {p.shape}")

    frame = pd.DataFrame({"p": p, "y": y})
    # rank(method="first") breaks ties so identical predictions cannot land in
    # one bucket twice and leave another empty.
    frame["bucket"] = pd.qcut(frame["p"].rank(method="first"), n_buckets, labels=False)

    table = []
    for bucket, group in frame.groupby("bucket"):
        predicted = float(group["p"].mean())
        observed = float(group["y"].mean())
        table.append(
            {
                "bucket": int(bucket),
                "predicted": predicted,
                "observed": observed,
                "gap": observed - predicted,
                "n": int(len(group)),
            }
        )
    table.sort(key=lambda row: row["predicted"])
    return table


def calibration_gap(y_true, p_pred, n_buckets: int = 5) -> float:
    """Worst absolute gap across buckets. NaN when there is nothing to judge."""
    table = bucket_calibration(y_true, p_pred, n_buckets)
    if not table:
        return float("nan")
    return max(abs(row["gap"]) for row in table)
