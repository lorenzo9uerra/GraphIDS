"""Pre-shift calibration, chronological replay, and one post-shift adaptation pass."""

import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch
from torch_geometric.data import Data

from utils.dataloaders import NetFlowDataset
from utils.shift_adaptation import (
    AdaptationReport,
    empty_adaptation_report,
    finetune_graph_encoder,
    limit_update_samples,
)
from utils.shift_monitor import (
    calibrate_monitor,
    extract_post_shift_results,
    first_alert_sample_position,
    run_monitor_stream,
)
from utils.shift_runtime import SHIFT_STUDY_VERSION, SHIFT_TARGET_SEGMENT
from utils.shift_scores import (
    ScoreMetrics,
    calibrate_pre_shift_threshold,
    collect_scores,
    refresh_threshold,
)

WINDOW_FIELDNAMES = [
    "segment",
    "split",
    "window_index",
    "start_index",
    "end_index",
    "num_samples",
    "num_likely_benign",
    "likely_benign_ratio",
    "anomaly_rate",
    "trusted",
    "skipped_window_run",
    "cusum_reset",
    "window_statistic",
    "standardized_statistic",
    "cusum_score",
    "cusum_alert_margin",
    "raw_alert",
    "final_alert",
    "drift_active",
    "num_malicious",
    "malicious_ratio",
]

RUNTIME_HPARAM_KEYS = (
    "shift_condition",
    "shift_adaptation_min_samples",
    "shift_adaptation_max_samples",
    "shift_adaptation_max_steps",
    "shift_adaptation_learning_rate",
    "shift_adaptation_weight_decay",
    "shift_adaptation_grad_clip",
    "monitor_window_size",
    "monitor_score_gate_quantile",
    "monitor_statistic",
    "monitor_cusum_kappa",
    "monitor_cusum_max_skipped_windows",
    "monitor_event_false_alarm_rate",
    "monitor_event_horizon_windows",
    "monitor_bootstrap_replicates",
    "monitor_bootstrap_block_windows",
    "monitor_bootstrap_seed",
    "monitor_min_likely_benign_fraction",
    "monitor_max_anomaly_rate",
)


class ShiftSummary(TypedDict):
    study_version: str
    condition: str
    dataset: str
    seed: int
    dataset_seed: int
    reference_test: ScoreMetrics
    target_test_static: ScoreMetrics
    target_test_final: ScoreMetrics
    first_alert_sample: int | None
    alert_before_target: bool | None
    adaptation_trigger_valid: bool
    reference_false_alert_rate: float
    target_alert_rate: float
    detection_delay_samples: int | None
    num_eligible_windows: int
    num_selected_samples: int
    adaptation: AdaptationReport
    final_threshold_source: str
    runtime_overhead_seconds: float


def first_alert_is_after_boundary(
    first_alert_sample: int | None, *, post_shift_boundary: int
) -> bool:
    """Apply the study's first-alert criterion using the known period boundary"""
    return bool(
        first_alert_sample is not None and first_alert_sample > post_shift_boundary
    )


def combine_stream_graphs(train_graph, val_graph) -> Data:
    """Build the replay graph from two temporal splits sharing dataset node IDs."""
    timestamps = torch.cat([train_graph.edge_timestamps, val_graph.edge_timestamps])
    order = torch.argsort(timestamps, stable=True)
    return Data(
        x=train_graph.x,
        edge_index=torch.cat([train_graph.edge_index, val_graph.edge_index], dim=1)[
            :, order
        ],
        edge_attr=torch.cat([train_graph.edge_attr, val_graph.edge_attr])[order],
        edge_labels=torch.cat([train_graph.edge_labels, val_graph.edge_labels])[order],
        edge_timestamps=timestamps[order],
        num_nodes=train_graph.num_nodes,
    )


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.item() if value.numel() == 1 else value.tolist()
    return str(value)


def _write_json(path: Path, payload: object) -> None:
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=_json_default)


def _write_window_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=WINDOW_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def build_post_shift_dataset(
    pre_shift_dataset: NetFlowDataset, config
) -> NetFlowDataset:
    return NetFlowDataset(
        name=config.dataset,
        data_dir=config.data_dir,
        force_reload=config.reload_dataset,
        fraction=config.fraction,
        data_type="mixed",
        seed=pre_shift_dataset.seed,
        split_mode="temporal_shift_aware",
        distribution_segment=SHIFT_TARGET_SEGMENT,
        reference_scaler_path=pre_shift_dataset.scaler_path,
    )


def run_shift_protocol(
    *,
    model,
    pre_shift_dataset: NetFlowDataset,
    config,
    checkpoint_threshold: float | None,
    device: str,
) -> ShiftSummary:
    """Replay, collect likely-benign post-shift flows, fine-tune, and refresh once.

    Both adaptation conditions share the same update procedure. The known-boundary
    run collects from the start of the post-shift stream; continuous CUSUM must
    first alert in that period. Post-shift labels only annotate diagnostics and
    evaluation.
    """
    started_at = time.perf_counter()
    output_dir = Path(config.shift_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    condition = config.shift_condition

    # Keep post-shift test separate and retain the pre-shift feature scaler
    post_shift_dataset = build_post_shift_dataset(pre_shift_dataset, config)
    post_shift_stream_graph = combine_stream_graphs(
        post_shift_dataset.train_graph, post_shift_dataset.val_graph
    )
    pre_shift_train = collect_scores(
        model, pre_shift_dataset.train_graph, config, device
    )
    pre_shift_val = collect_scores(model, pre_shift_dataset.val_graph, config, device)
    pre_shift_test = collect_scores(model, pre_shift_dataset.test_graph, config, device)
    post_shift_stream = collect_scores(model, post_shift_stream_graph, config, device)
    post_shift_test_static = collect_scores(
        model, post_shift_dataset.test_graph, config, device
    )

    detection_threshold, pre_shift_quantile, validation_threshold = (
        calibrate_pre_shift_threshold(
            pre_shift_train.scores,
            pre_shift_train.labels,
            pre_shift_val.scores,
            pre_shift_val.labels,
        )
    )
    calibration = None
    pre_shift_monitor = None
    post_shift_monitor = None
    rows: list[dict[str, object]] = []
    post_shift_boundary = pre_shift_test.scores.numel()
    first_alert_sample = None
    alert_before_post_shift = None
    adaptation_allowed = False
    detection_delay = None
    selected_indices = torch.empty(0, dtype=torch.long)
    eligible_windows = 0

    if condition != "static":
        # Calibrate CUSUM on pre-shift scores before replaying the unlabeled stream
        monitoring_samples = post_shift_stream.scores.numel()
        if condition == "cusum":
            monitoring_samples += post_shift_boundary
        horizon = (
            monitoring_samples + config.monitor_window_size - 1
        ) // config.monitor_window_size
        calibration = calibrate_monitor(
            pre_shift_train.scores,
            detection_threshold,
            config,
            pre_shift_val_scores=pre_shift_val.scores,
            threshold_quantile_ref=pre_shift_quantile,
            event_horizon_windows=horizon,
        )
        pre_shift_quantile = calibration.threshold_quantile_ref
        # Measure the pre-shift alert rate separately from the uninterrupted replay
        pre_shift_monitor = run_monitor_stream(
            pre_shift_test.scores,
            pre_shift_test.labels,
            calibration,
            segment="pre_shift",
            split="reference_test",
        )
        if condition == "cusum":
            # Preserve CUSUM state and window boundaries across the period boundary
            scores = torch.cat([pre_shift_test.scores, post_shift_stream.scores])
            labels = torch.cat([pre_shift_test.labels, post_shift_stream.labels])
            replay = run_monitor_stream(
                scores,
                labels,
                calibration,
                segment="pre_shift_to_post_shift",
                split="reference_test_target_stream",
            )
            rows = replay.rows
            first_alert_sample = first_alert_sample_position(
                replay,
                window_size=calibration.window_size,
                num_samples=scores.numel(),
            )
            adaptation_allowed = first_alert_is_after_boundary(
                first_alert_sample, post_shift_boundary=post_shift_boundary
            )
            alert_before_post_shift = (
                first_alert_sample is not None
                and first_alert_sample <= post_shift_boundary
            )
            detection_delay = (
                first_alert_sample - post_shift_boundary
                if adaptation_allowed and first_alert_sample is not None
                else None
            )
            post_shift_monitor = extract_post_shift_results(
                replay, post_shift_boundary=post_shift_boundary
            )
        else:
            # The known boundary starts collection without waiting for a CUSUM alert
            post_shift_monitor = run_monitor_stream(
                post_shift_stream.scores,
                post_shift_stream.labels,
                calibration,
                segment=SHIFT_TARGET_SEGMENT,
                split="target_stream",
                collect_from_start=True,
            )
            rows = pre_shift_monitor.rows + post_shift_monitor.rows
            adaptation_allowed = True

        if adaptation_allowed:
            selected_indices = limit_update_samples(
                post_shift_monitor.selected_indices,
                config.shift_adaptation_max_samples,
            )
            eligible_windows = post_shift_monitor.selected_windows

    # One update path: fine-tune on the selected flows, then refresh from their new scores
    adaptation = empty_adaptation_report()
    final_threshold = detection_threshold
    threshold_source = "reference"
    post_shift_test_final = post_shift_test_static
    if adaptation_allowed:
        adaptation = finetune_graph_encoder(
            model,
            post_shift_stream_graph,
            selected_indices,
            config,
            device,
        )
        if adaptation["optimizer_steps"] > 0:
            adapted_stream = collect_scores(
                model, post_shift_stream_graph, config, device
            )
            final_threshold = refresh_threshold(
                adapted_stream.scores[selected_indices],
                pre_shift_quantile,
                detection_threshold,
            )
            threshold_source = (
                "adapted_target" if pre_shift_quantile is not None else "reference"
            )
            post_shift_test_final = collect_scores(
                model, post_shift_dataset.test_graph, config, device
            )

    # Artifact keys retain reference/target for pre-shift/post-shift compatibility
    thresholds = {
        "study_version": SHIFT_STUDY_VERSION,
        "condition": condition,
        "checkpoint_threshold": checkpoint_threshold,
        "validation_detection_threshold": validation_threshold,
        "detection_threshold": detection_threshold,
        "final_detection_threshold": final_threshold,
        "final_threshold_source": threshold_source,
        "threshold_quantile_ref": pre_shift_quantile,
        "reference_scaler_path": pre_shift_dataset.scaler_path,
        "reference_processed_dir": pre_shift_dataset.processed_dir,
        "target_processed_dir": post_shift_dataset.processed_dir,
        "target_boundary_sample": post_shift_boundary,
        "runtime_hparams": {key: getattr(config, key) for key in RUNTIME_HPARAM_KEYS},
    }
    if calibration is not None:
        thresholds["monitor_calibration"] = asdict(calibration)
    summary: ShiftSummary = {
        "study_version": SHIFT_STUDY_VERSION,
        "condition": condition,
        "dataset": config.dataset,
        "seed": int(config.seed),
        "dataset_seed": int(pre_shift_dataset.seed),
        "reference_test": pre_shift_test.metrics(detection_threshold),
        "target_test_static": post_shift_test_static.metrics(detection_threshold),
        "target_test_final": post_shift_test_final.metrics(final_threshold),
        "first_alert_sample": first_alert_sample,
        "alert_before_target": alert_before_post_shift,
        "adaptation_trigger_valid": adaptation_allowed,
        "reference_false_alert_rate": pre_shift_monitor.alert_rate
        if pre_shift_monitor is not None
        else 0.0,
        "target_alert_rate": post_shift_monitor.alert_rate
        if post_shift_monitor is not None
        else 0.0,
        "detection_delay_samples": detection_delay,
        "num_eligible_windows": eligible_windows,
        "num_selected_samples": int(selected_indices.numel()),
        "adaptation": adaptation,
        "final_threshold_source": threshold_source,
        "runtime_overhead_seconds": time.perf_counter() - started_at,
    }
    _write_json(output_dir / "thresholds.json", thresholds)
    _write_window_csv(output_dir / "window_drift_summary.csv", rows)
    _write_json(output_dir / "summary.json", summary)
    return summary
