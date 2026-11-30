"""Label-free window selection, CUSUM calibration, and score-stream replay."""

import math
from dataclasses import dataclass
from typing import cast

import numpy as np
import torch

from utils.shift_scores import score_quantile

EPS = 1e-8


@dataclass
class MonitorCalibration:
    """Fixed pre-shift settings and their calibration diagnostics"""

    detection_threshold: float
    threshold_quantile_ref: float | None
    gate_threshold: float
    center: float
    scale: float
    kappa: float
    alert_threshold: float
    score_gate_quantile: float
    statistic: str
    window_size: int
    min_likely_benign: int
    max_anomaly_rate: float
    max_skipped_windows: int
    reference_alert_rate: float
    baseline_windows: int
    alert_calibration_windows: int
    event_false_alarm_rate: float
    event_horizon_windows: int
    bootstrap_replicates: int
    bootstrap_block_windows: int
    bootstrap_false_event_rate: float


@dataclass
class MonitorResult:
    """Replay diagnostics and eligible flow indices before the shared sample cap"""

    rows: list[dict[str, object]]
    selected_indices: torch.Tensor
    alert_rate: float
    first_alert_window: int | None
    selected_windows: int


@dataclass
class MonitorState:
    cusum_score: float = 0.0
    skipped_windows: int = 0
    drift_active: bool = False


@dataclass(frozen=True)
class MonitorStep:
    cusum_score: float | None
    alert: bool
    cusum_reset: bool


def _window_slices(num_scores: int, window_size: int):
    for start in range(0, num_scores, window_size):
        yield start, min(start + window_size, num_scores)


def _window_statistic(scores: torch.Tensor, statistic: str) -> float:
    if statistic == "mean":
        return float(scores.float().mean().item())
    quantiles = {"q50": 0.50, "q90": 0.90, "q95": 0.95}
    if statistic not in quantiles:
        raise ValueError(f"Unknown monitor_statistic={statistic!r}.")
    return score_quantile(scores, quantiles[statistic])


def evaluate_monitor_window(
    scores: torch.Tensor,
    *,
    gate_threshold: float,
    detection_threshold: float,
    min_likely_benign: int,
    max_anomaly_rate: float,
    statistic: str,
) -> tuple[bool, torch.Tensor, float, float | None]:
    """Gate windows by anomaly rate and likely-benign count, then summarize."""
    likely_mask = scores <= gate_threshold
    likely_scores = scores[likely_mask]
    anomaly_rate = float((scores > detection_threshold).float().mean().item())
    trusted = (
        likely_scores.numel() >= min_likely_benign and anomaly_rate <= max_anomaly_rate
    )
    window_stat = _window_statistic(likely_scores, statistic) if trusted else None
    return trusted, likely_mask, anomaly_rate, window_stat


def _window_statistics(
    scores: torch.Tensor,
    *,
    window_size: int,
    gate_threshold: float,
    detection_threshold: float,
    min_likely_benign: int,
    max_anomaly_rate: float,
    statistic: str,
) -> list[float | None]:
    statistics = []
    for start, end in _window_slices(scores.numel(), window_size):
        _, _, _, window_stat = evaluate_monitor_window(
            scores[start:end],
            gate_threshold=gate_threshold,
            detection_threshold=detection_threshold,
            min_likely_benign=min_likely_benign,
            max_anomaly_rate=max_anomaly_rate,
            statistic=statistic,
        )
        statistics.append(window_stat)
    return statistics


def standardize_window_statistic(
    window_stat: float | None,
    *,
    center: float,
    scale: float,
) -> float | None:
    if window_stat is None or not np.isfinite(window_stat):
        return None
    return (float(window_stat) - center) / max(scale, EPS)


def cusum_step(
    previous_cusum: float,
    standardized_statistic: float | None,
    *,
    kappa: float,
) -> float:
    """Accumulate upward deviations beyond the standardized reference value kappa."""
    if standardized_statistic is None or not np.isfinite(standardized_statistic):
        return float(previous_cusum)
    return max(0.0, previous_cusum + standardized_statistic - kappa)


def advance_monitor_state(
    state: MonitorState,
    *,
    trusted: bool,
    standardized_statistic: float | None,
    calibration: MonitorCalibration,
) -> MonitorStep:
    cusum_reset = False
    if trusted:
        state.skipped_windows = 0
    else:
        state.skipped_windows += 1
        if (
            calibration.max_skipped_windows >= 0
            and state.skipped_windows > calibration.max_skipped_windows
        ):
            state.cusum_score = 0.0
            cusum_reset = True

    state.cusum_score = cusum_step(
        state.cusum_score,
        standardized_statistic,
        kappa=calibration.kappa,
    )
    cusum_score = state.cusum_score if standardized_statistic is not None else None
    alert = bool(
        trusted
        and cusum_score is not None
        and np.isfinite(cusum_score)
        and cusum_score >= calibration.alert_threshold
    )
    state.drift_active = state.drift_active or alert
    return MonitorStep(cusum_score=cusum_score, alert=alert, cusum_reset=cusum_reset)


def _validation_cusum_scores(
    window_stats: list[float | None],
    *,
    center: float,
    scale: float,
    kappa: float,
    max_skipped_windows: int,
) -> list[float]:
    state = MonitorState()
    scores = []
    for window_stat in window_stats:
        standardized = standardize_window_statistic(
            window_stat, center=center, scale=scale
        )
        if standardized is None:
            state.skipped_windows += 1
            if max_skipped_windows >= 0 and state.skipped_windows > max_skipped_windows:
                state.cusum_score = 0.0
            continue
        state.skipped_windows = 0
        state.cusum_score = cusum_step(state.cusum_score, standardized, kappa=kappa)
        scores.append(state.cusum_score)
    return scores


def calibrate_event_alert_threshold(
    window_stats: list[float | None],
    *,
    center: float,
    scale: float,
    kappa: float,
    max_skipped_windows: int,
    false_event_rate: float,
    horizon_windows: int,
    block_windows: int,
    replicates: int,
    seed: int,
) -> tuple[float, float]:
    """Limit the fraction of bootstrap trajectories containing any false alert."""
    if not window_stats:
        return 1e30, 0.0

    sequence_length = len(window_stats)
    horizon = max(1, int(horizon_windows))
    block_size = min(max(1, int(block_windows)), sequence_length)
    num_replicates = max(1, int(replicates))
    max_start = sequence_length - block_size
    rng = np.random.default_rng(seed)
    maxima = np.empty(num_replicates, dtype=np.float64)
    source = np.asarray(
        [np.nan if value is None else value for value in window_stats],
        dtype=np.float64,
    )
    # Missing statistics mark rejected windows and retain their reset behavior.
    batch_size = min(num_replicates, max(1, 2_000_000 // horizon))

    for batch_start in range(0, num_replicates, batch_size):
        current_size = min(batch_size, num_replicates - batch_start)
        sampled = np.empty((current_size, horizon), dtype=np.float64)
        position = 0
        while position < horizon:
            width = min(block_size, horizon - position)
            starts = (
                rng.integers(0, max_start + 1, size=current_size)
                if max_start
                else np.zeros(current_size, dtype=np.int64)
            )
            sampled[:, position : position + width] = source[
                starts[:, None] + np.arange(width)
            ]
            position += width

        cusum = np.zeros(current_size, dtype=np.float64)
        batch_maxima = np.zeros(current_size, dtype=np.float64)
        skipped = np.zeros(current_size, dtype=np.int64)
        increments = ((sampled - center) / max(scale, EPS)) - kappa
        for position in range(horizon):
            valid = np.isfinite(increments[:, position])
            skipped[valid] = 0
            skipped[~valid] += 1
            if max_skipped_windows >= 0:
                cusum[(~valid) & (skipped > max_skipped_windows)] = 0.0
            cusum[valid] = np.maximum(0.0, cusum[valid] + increments[valid, position])
            batch_maxima = np.maximum(batch_maxima, cusum)
        maxima[batch_start : batch_start + current_size] = batch_maxima

    quantile = float(np.clip(1.0 - false_event_rate, 0.0, 1.0))
    threshold = float(np.quantile(maxima, quantile, method="higher"))
    # Alerts use >=; step above ties to keep the empirical false-event bound.
    threshold = float(np.nextafter(threshold, np.inf))
    return threshold, float(np.mean(maxima >= threshold))


def calibrate_monitor(
    pre_shift_train_scores: torch.Tensor,
    detection_threshold: float,
    config,
    *,
    pre_shift_val_scores: torch.Tensor,
    threshold_quantile_ref: float | None,
    event_horizon_windows: int,
) -> MonitorCalibration:
    """Fit the gate and standardization on training scores, alerts on validation."""
    window_size = int(config.monitor_window_size)
    gate_threshold = score_quantile(
        pre_shift_train_scores, config.monitor_score_gate_quantile
    )
    min_likely_benign = math.ceil(
        window_size * float(config.monitor_min_likely_benign_fraction)
    )
    max_anomaly_rate = float(config.monitor_max_anomaly_rate)
    statistic = str(config.monitor_statistic)
    train_stats = _window_statistics(
        pre_shift_train_scores,
        window_size=window_size,
        gate_threshold=gate_threshold,
        detection_threshold=detection_threshold,
        min_likely_benign=min_likely_benign,
        max_anomaly_rate=max_anomaly_rate,
        statistic=statistic,
    )
    baseline = np.asarray(
        [value for value in train_stats if value is not None and np.isfinite(value)],
        dtype=np.float64,
    )
    if baseline.size:
        center = float(np.mean(baseline))
        scale = max(float(np.std(baseline)), EPS)
    else:
        likely_scores = pre_shift_train_scores[pre_shift_train_scores <= gate_threshold]
        source = likely_scores if likely_scores.numel() else pre_shift_train_scores
        center = _window_statistic(source, statistic)
        scale = max(float(source.float().std(unbiased=False).item()), EPS)

    alert_stats = _window_statistics(
        pre_shift_val_scores,
        window_size=window_size,
        gate_threshold=gate_threshold,
        detection_threshold=detection_threshold,
        min_likely_benign=min_likely_benign,
        max_anomaly_rate=max_anomaly_rate,
        statistic=statistic,
    )
    requested_horizon = int(config.monitor_event_horizon_windows)
    horizon = requested_horizon if requested_horizon > 0 else event_horizon_windows
    bootstrap_seed = (
        config.seed
        if config.monitor_bootstrap_seed is None
        else config.monitor_bootstrap_seed
    )
    alert_threshold, false_event_rate = calibrate_event_alert_threshold(
        alert_stats,
        center=center,
        scale=scale,
        kappa=float(config.monitor_cusum_kappa),
        max_skipped_windows=int(config.monitor_cusum_max_skipped_windows),
        false_event_rate=float(config.monitor_event_false_alarm_rate),
        horizon_windows=horizon,
        block_windows=int(config.monitor_bootstrap_block_windows),
        replicates=int(config.monitor_bootstrap_replicates),
        seed=int(bootstrap_seed),
    )
    validation_cusum = _validation_cusum_scores(
        alert_stats,
        center=center,
        scale=scale,
        kappa=float(config.monitor_cusum_kappa),
        max_skipped_windows=int(config.monitor_cusum_max_skipped_windows),
    )
    reference_alert_rate = (
        float(np.mean([value >= alert_threshold for value in validation_cusum]))
        if validation_cusum
        else 0.0
    )
    if threshold_quantile_ref is None:
        threshold_quantile_ref = float(
            (pre_shift_train_scores <= detection_threshold).float().mean().item()
        )

    return MonitorCalibration(
        detection_threshold=detection_threshold,
        threshold_quantile_ref=threshold_quantile_ref,
        gate_threshold=gate_threshold,
        center=center,
        scale=scale,
        kappa=float(config.monitor_cusum_kappa),
        alert_threshold=alert_threshold,
        score_gate_quantile=float(config.monitor_score_gate_quantile),
        statistic=statistic,
        window_size=window_size,
        min_likely_benign=min_likely_benign,
        max_anomaly_rate=max_anomaly_rate,
        max_skipped_windows=int(config.monitor_cusum_max_skipped_windows),
        reference_alert_rate=reference_alert_rate,
        baseline_windows=int(baseline.size),
        alert_calibration_windows=len(alert_stats),
        event_false_alarm_rate=float(config.monitor_event_false_alarm_rate),
        event_horizon_windows=horizon,
        bootstrap_replicates=int(config.monitor_bootstrap_replicates),
        bootstrap_block_windows=int(config.monitor_bootstrap_block_windows),
        bootstrap_false_event_rate=false_event_rate,
    )


def run_monitor_stream(
    scores: torch.Tensor,
    labels: torch.Tensor | None,
    calibration: MonitorCalibration,
    *,
    segment: str,
    split: str,
    collect_from_start: bool = False,
) -> MonitorResult:
    """Replay a stream; labels only annotate retrospective artifact rows.

    Accepted windows supply all gate-passing flows after the first alert, or
    from the start when the boundary is supplied. Rejection can reset CUSUM,
    but the drift-active latch remains set for the rest of this replay.
    """
    rows = []
    selected_indices = []
    first_alert_window = None
    selected_windows = 0
    state = MonitorState()

    for window_index, (start, end) in enumerate(
        _window_slices(scores.numel(), calibration.window_size)
    ):
        window_scores = scores[start:end]
        trusted, likely_mask, anomaly_rate, window_stat = evaluate_monitor_window(
            window_scores,
            gate_threshold=calibration.gate_threshold,
            detection_threshold=calibration.detection_threshold,
            min_likely_benign=calibration.min_likely_benign,
            max_anomaly_rate=calibration.max_anomaly_rate,
            statistic=calibration.statistic,
        )
        standardized = standardize_window_statistic(
            window_stat, center=calibration.center, scale=calibration.scale
        )
        step = advance_monitor_state(
            state,
            trusted=trusted,
            standardized_statistic=standardized,
            calibration=calibration,
        )
        if step.alert and first_alert_window is None:
            first_alert_window = window_index

        likely_indices = torch.nonzero(likely_mask, as_tuple=False).flatten() + start
        if trusted and (collect_from_start or state.drift_active):
            selected_indices.append(likely_indices)
            selected_windows += 1

        if labels is None:
            num_malicious = None
            malicious_ratio = None
        else:
            window_labels = labels[start:end]
            num_malicious = int(window_labels.sum().item())
            malicious_ratio = float(window_labels.float().mean().item())
        rows.append(
            {
                "segment": segment,
                "split": split,
                "window_index": window_index,
                "start_index": start,
                "end_index": end,
                "num_samples": end - start,
                "num_likely_benign": int(likely_indices.numel()),
                "likely_benign_ratio": float(likely_indices.numel() / (end - start)),
                "anomaly_rate": anomaly_rate,
                "trusted": trusted,
                "skipped_window_run": state.skipped_windows,
                "cusum_reset": step.cusum_reset,
                "window_statistic": window_stat,
                "standardized_statistic": standardized,
                "cusum_score": step.cusum_score,
                "cusum_alert_margin": (
                    step.cusum_score - calibration.alert_threshold
                    if step.cusum_score is not None
                    else None
                ),
                "raw_alert": step.alert,
                "final_alert": step.alert,
                "drift_active": state.drift_active,
                "num_malicious": num_malicious,
                "malicious_ratio": malicious_ratio,
            }
        )

    return MonitorResult(
        rows=rows,
        selected_indices=(
            torch.cat(selected_indices).long()
            if selected_indices
            else torch.empty(0, dtype=torch.long)
        ),
        alert_rate=(
            float(np.mean([bool(row["final_alert"]) for row in rows])) if rows else 0.0
        ),
        first_alert_window=first_alert_window,
        selected_windows=selected_windows,
    )


def first_alert_sample_position(
    result: MonitorResult,
    *,
    window_size: int,
    num_samples: int,
) -> int | None:
    """Return the flow count at the end of the first alert window, or None"""
    if result.first_alert_window is None:
        return None
    return min((result.first_alert_window + 1) * window_size, num_samples)


def extract_post_shift_results(
    result: MonitorResult,
    *,
    post_shift_boundary: int,
) -> MonitorResult:
    """Extract post-shift results without resetting or rewindowing the replay.

    Selected indices become relative to the post-shift graph. Diagnostic rows and
    the first-alert window retain their original combined-stream coordinates.
    """

    indices = result.selected_indices
    post_shift_indices = (
        indices[indices >= post_shift_boundary] - post_shift_boundary
    ).long()
    rows = [
        row for row in result.rows if cast(int, row["end_index"]) > post_shift_boundary
    ]
    return MonitorResult(
        rows=rows,
        selected_indices=post_shift_indices,
        alert_rate=(
            float(np.mean([bool(row["final_alert"]) for row in rows])) if rows else 0.0
        ),
        first_alert_window=result.first_alert_window,
        selected_windows=sum(
            bool(row["trusted"]) and bool(row["drift_active"]) for row in rows
        ),
    )
