"""Uncertainty utilities for the climate digital twin.

This module adds Monte Carlo Dropout inference without changing or retraining
the existing ConvLSTM model. The uncertainty estimates are approximate model
uncertainty based on stochastic dropout-enabled forward passes.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf


DEFAULT_MC_RUNS = 20
DEFAULT_CONFIDENCE_INTERVAL = 80


def _as_batch(sequence: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return a batch-shaped array and whether the input was a single sample."""
    arr = np.asarray(sequence, dtype=np.float32)
    if arr.ndim == 4:
        return arr[np.newaxis, ...], True
    if arr.ndim == 5:
        return arr, False
    raise ValueError(
        "Expected input shape (seq, rows, cols, channels) or "
        "(batch, seq, rows, cols, channels)."
    )


def confidence_from_std(std: np.ndarray, max_expected_std: float = 0.10) -> float:
    """Convert average normalized standard deviation into a 0-100 score.

    This is a relative confidence score, not a calibrated probability. Lower
    Monte Carlo spread produces higher confidence.
    """
    mean_std = float(np.nanmean(std))
    normalized = np.clip(mean_std / max_expected_std, 0.0, 1.0)
    return float((1.0 - normalized) * 100.0)


def summarize_samples(
    samples: np.ndarray,
    confidence_interval: int = DEFAULT_CONFIDENCE_INTERVAL,
) -> dict[str, np.ndarray | float]:
    """Summarize Monte Carlo prediction samples.

    Parameters
    ----------
    samples:
        Array with first dimension as Monte Carlo runs.
    confidence_interval:
        Central interval width in percent, for example 80 gives p10-p90.
    """
    lower_q = (100 - confidence_interval) / 2
    upper_q = 100 - lower_q
    std = np.nanstd(samples, axis=0)
    return {
        "samples": samples,
        "mean": np.nanmean(samples, axis=0),
        "std": std,
        "lower": np.nanpercentile(samples, lower_q, axis=0),
        "upper": np.nanpercentile(samples, upper_q, axis=0),
        "confidence": confidence_from_std(std),
    }


def mc_dropout_residual_predict(
    model: tf.keras.Model,
    sequence: np.ndarray,
    runs: int = DEFAULT_MC_RUNS,
    confidence_interval: int = DEFAULT_CONFIDENCE_INTERVAL,
) -> dict[str, np.ndarray | float]:
    """Run approximate Monte Carlo Dropout residual prediction.

    The existing model predicts residual deltas. For each stochastic forward
    pass, the predicted next state is computed as:

        next_state = current_state + predicted_delta

    Dropout is activated by calling the model with ``training=True``. This does
    not retrain or modify the model weights.
    """
    if runs < 2:
        raise ValueError("Monte Carlo runs must be at least 2.")

    batch, single = _as_batch(sequence)
    current = batch[:, -1]
    predictions = []

    for _ in range(runs):
        delta = model(batch, training=True).numpy()
        pred = np.clip(current + delta, 0.0, 1.0)
        predictions.append(pred)

    samples = np.asarray(predictions)
    if single:
        samples = samples[:, 0]

    return summarize_samples(samples, confidence_interval)


def mc_dropout_forecast(
    model: tf.keras.Model,
    initial_state: np.ndarray,
    days: int = 7,
    runs: int = DEFAULT_MC_RUNS,
    confidence_interval: int = DEFAULT_CONFIDENCE_INTERVAL,
) -> dict[str, np.ndarray | float]:
    """Recursive uncertainty-aware forecast without replacing ClimateTwin.

    For each forecast day, Monte Carlo Dropout samples are generated from the
    current state. The mean prediction is used to advance the state, while the
    per-day spread is retained as approximate uncertainty.
    """
    state = np.asarray(initial_state, dtype=np.float32).copy()
    means, stds, lowers, uppers, confidences = [], [], [], [], []

    for _ in range(days):
        summary = mc_dropout_residual_predict(
            model,
            state,
            runs=runs,
            confidence_interval=confidence_interval,
        )
        mean_pred = np.asarray(summary["mean"], dtype=np.float32)

        means.append(mean_pred)
        stds.append(np.asarray(summary["std"], dtype=np.float32))
        lowers.append(np.asarray(summary["lower"], dtype=np.float32))
        uppers.append(np.asarray(summary["upper"], dtype=np.float32))
        confidences.append(float(summary["confidence"]))

        state = np.roll(state, -1, axis=0)
        state[-1] = mean_pred

    return {
        "mean": np.asarray(means),
        "std": np.asarray(stds),
        "lower": np.asarray(lowers),
        "upper": np.asarray(uppers),
        "confidence": np.asarray(confidences),
        "overall_confidence": float(np.nanmean(confidences)),
    }