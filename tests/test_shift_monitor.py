from types import SimpleNamespace

import pytest
import torch

from models.graphids import GraphIDS
from utils.shift_adaptation import finetune_graph_encoder, limit_update_samples
from utils.shift_monitor import (
    MonitorCalibration,
    MonitorResult,
    calibrate_event_alert_threshold,
    calibrate_monitor,
    extract_post_shift_results,
    first_alert_sample_position,
    run_monitor_stream,
)
from utils.shift_protocol import combine_stream_graphs, first_alert_is_after_boundary
from utils.shift_scores import (
    find_mcc_threshold,
    refresh_threshold,
)


def _monitor_config(**overrides) -> SimpleNamespace:
    values = {
        "seed": 42,
        "monitor_window_size": 4,
        "monitor_score_gate_quantile": 1.0,
        "monitor_statistic": "mean",
        "monitor_cusum_kappa": 0.0,
        "monitor_cusum_max_skipped_windows": 0,
        "monitor_event_false_alarm_rate": 0.01,
        "monitor_event_horizon_windows": 8,
        "monitor_bootstrap_replicates": 100,
        "monitor_bootstrap_block_windows": 2,
        "monitor_bootstrap_seed": 42,
        "monitor_min_likely_benign_fraction": 0.5,
        "monitor_max_anomaly_rate": 1.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _calibration(
    *,
    alert_threshold: float = 0.5,
    detection_threshold: float = 1.0,
    max_anomaly_rate: float = 1.0,
) -> MonitorCalibration:
    return MonitorCalibration(
        detection_threshold=detection_threshold,
        threshold_quantile_ref=0.99,
        gate_threshold=1.0,
        center=0.0,
        scale=1.0,
        kappa=0.0,
        alert_threshold=alert_threshold,
        score_gate_quantile=1.0,
        statistic="mean",
        window_size=4,
        min_likely_benign=2,
        max_anomaly_rate=max_anomaly_rate,
        max_skipped_windows=0,
        reference_alert_rate=0.0,
        baseline_windows=2,
        alert_calibration_windows=2,
        event_false_alarm_rate=0.01,
        event_horizon_windows=8,
        bootstrap_replicates=100,
        bootstrap_block_windows=2,
        bootstrap_false_event_rate=0.0,
    )


def _model(dataset, seed: int) -> GraphIDS:
    torch.manual_seed(seed)
    return GraphIDS(
        ndim_in=dataset.num_node_features,
        edim_in=dataset.num_edge_features,
        edim_out=8,
        embed_dim=4,
        num_heads=2,
        num_layers=1,
        window_size=4,
        dropout=0.0,
        ae_dropout=0.0,
        positional_encoding="None",
        agg_type="mean",
        mask_ratio=0.0,
    )


def _adaptation_config(**overrides) -> SimpleNamespace:
    values = {
        "batch_size": 4,
        "ae_batch_size": 2,
        "fanout": -1,
        "window_size": 4,
        "step_percent": 1.0,
        "shift_num_workers": 0,
        "shift_adaptation_min_samples": 1,
        "shift_adaptation_max_samples": 100,
        "shift_adaptation_max_steps": 4,
        "shift_adaptation_learning_rate": 1e-3,
        "shift_adaptation_weight_decay": 0.0,
        "shift_adaptation_grad_clip": 1.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_find_mcc_threshold_separates_reference_validation_scores() -> None:
    scores = torch.tensor([0.1, 0.2, 0.8, 0.9])
    labels = torch.tensor([0, 0, 1, 1])

    threshold = find_mcc_threshold(scores, labels)

    assert 0.19 <= threshold <= 0.2


def test_continuous_trigger_requires_first_alert_after_boundary() -> None:
    assert not first_alert_is_after_boundary(None, post_shift_boundary=100)
    assert not first_alert_is_after_boundary(99, post_shift_boundary=100)
    assert not first_alert_is_after_boundary(100, post_shift_boundary=100)
    assert first_alert_is_after_boundary(101, post_shift_boundary=100)


@pytest.mark.parametrize(
    ("first_window", "num_samples", "expected"),
    [(None, 10, None), (0, 10, 4), (2, 10, 10)],
)
def test_first_alert_position_is_the_window_end(first_window, num_samples, expected):
    result = MonitorResult(
        rows=[],
        selected_indices=torch.empty(0, dtype=torch.long),
        alert_rate=0.0,
        first_alert_window=first_window,
        selected_windows=0,
    )
    assert (
        first_alert_sample_position(result, window_size=4, num_samples=num_samples)
        == expected
    )


def test_event_threshold_calibration_is_deterministic() -> None:
    window_stats = [0.0, 0.2, 0.4, None, 0.1, 0.3, 0.5, None]

    def calibrate() -> tuple[float, float]:
        return calibrate_event_alert_threshold(
            window_stats,
            center=0.2,
            scale=0.1,
            kappa=0.5,
            max_skipped_windows=0,
            false_event_rate=0.1,
            horizon_windows=24,
            block_windows=4,
            replicates=200,
            seed=42,
        )

    threshold, false_event_rate = calibrate()

    assert threshold > 0
    assert false_event_rate <= 0.1
    assert calibrate() == (threshold, false_event_rate)


def test_rejected_window_resets_cusum_but_keeps_collection_active() -> None:
    scores = torch.tensor([0.4] * 4 + [0.1, 0.2, 0.3, 1.1] + [0.1] * 4)
    result = run_monitor_stream(
        scores,
        labels=None,
        calibration=_calibration(alert_threshold=0.2, max_anomaly_rate=0.0),
        segment="post_shift",
        split="target_stream",
    )

    assert result.first_alert_window == 0
    _, rejected, later = result.rows
    assert rejected["trusted"] is False
    assert rejected["cusum_reset"] is True
    assert later["cusum_score"] == pytest.approx(0.1)
    assert later["final_alert"] is False
    assert result.selected_indices.tolist() == [0, 1, 2, 3, 8, 9, 10, 11]


def test_known_boundary_collects_without_fabricating_an_alert() -> None:
    scores = torch.tensor([0.1, 0.2, 0.3, 1.2])
    calibration = _calibration(alert_threshold=10.0)
    detected = run_monitor_stream(
        scores,
        None,
        calibration,
        segment="target",
        split="stream",
    )
    supplied = run_monitor_stream(
        scores,
        None,
        calibration,
        segment="target",
        split="stream",
        collect_from_start=True,
    )

    assert detected.rows == supplied.rows
    assert supplied.first_alert_window is None
    assert supplied.rows[0]["drift_active"] is False
    assert detected.selected_indices.numel() == 0
    assert supplied.selected_indices.tolist() == [0, 1, 2]
    assert supplied.selected_windows == 1


def test_update_sample_cap_is_deterministic_and_keeps_chronological_order() -> None:
    indices = torch.tensor([7, 0, 4, 2, 6, 1, 5, 3, 3])
    assert limit_update_samples(indices, 3).tolist() == [0, 4, 7]
    assert limit_update_samples(indices, 0).tolist() == list(range(8))


def test_labels_do_not_change_monitor_decisions() -> None:
    scores = torch.tensor([0.1, 0.2, 0.3, 0.4])
    calibration = _calibration(alert_threshold=0.2)
    unlabeled = run_monitor_stream(
        scores,
        labels=None,
        calibration=calibration,
        segment="target",
        split="stream",
    )
    labeled = run_monitor_stream(
        scores,
        labels=torch.tensor([1, 0, 1, 0]),
        calibration=calibration,
        segment="target",
        split="stream",
    )

    assert unlabeled.first_alert_window == labeled.first_alert_window
    assert torch.equal(unlabeled.selected_indices, labeled.selected_indices)
    assert unlabeled.rows[0]["num_malicious"] is None
    assert labeled.rows[0]["num_malicious"] == 2


def test_calibrated_monitor_uses_reference_train_and_validation() -> None:
    pre_shift_train = torch.tensor([0.10, 0.11, 0.12, 0.13, 0.10, 0.11, 0.12, 0.13])
    pre_shift_val = torch.tensor([0.10, 0.11, 0.12, 0.14, 0.10, 0.11, 0.12, 0.14])

    calibration = calibrate_monitor(
        pre_shift_train,
        detection_threshold=1.0,
        config=_monitor_config(),
        pre_shift_val_scores=pre_shift_val,
        threshold_quantile_ref=0.95,
        event_horizon_windows=8,
    )

    assert calibration.threshold_quantile_ref == 0.95
    assert calibration.baseline_windows == 2
    assert calibration.alert_calibration_windows == 2
    assert calibration.event_horizon_windows == 8


def test_threshold_refresh_uses_trusted_scores_or_fallback() -> None:
    trusted = torch.tensor([0.1, 0.2, 0.3, 0.4])

    assert refresh_threshold(trusted, 0.75, 9.0) == pytest.approx(0.325)
    assert refresh_threshold(torch.empty(0), 0.75, 9.0) == 9.0
    assert refresh_threshold(trusted, None, 9.0) == 9.0


def test_combined_graph_stream_is_sorted_by_timestamps() -> None:
    first = SimpleNamespace(
        x=torch.ones((2, 1)),
        edge_index=torch.tensor([[0, 0], [1, 1]]),
        edge_attr=torch.tensor([[30.0], [10.0]]),
        edge_labels=torch.tensor([0, 1]),
        edge_timestamps=torch.tensor([30, 10]),
        num_nodes=2,
    )
    second = SimpleNamespace(
        x=torch.ones((2, 1)),
        edge_index=torch.tensor([[0], [1]]),
        edge_attr=torch.tensor([[20.0]]),
        edge_labels=torch.tensor([0]),
        edge_timestamps=torch.tensor([20]),
        num_nodes=2,
    )

    combined = combine_stream_graphs(first, second)

    assert combined.edge_timestamps.tolist() == [10, 20, 30]
    assert combined.edge_attr is not None
    assert combined.edge_attr.flatten().tolist() == [10.0, 20.0, 30.0]
    assert combined.edge_labels.tolist() == [1, 0, 0]


def test_continuous_indices_are_mapped_to_target() -> None:
    result = MonitorResult(
        rows=[
            {
                "end_index": 4,
                "trusted": True,
                "drift_active": False,
                "final_alert": False,
            },
            {
                "end_index": 8,
                "trusted": True,
                "drift_active": True,
                "final_alert": True,
            },
        ],
        selected_indices=torch.tensor([3, 4, 7]),
        alert_rate=0.5,
        first_alert_window=1,
        selected_windows=1,
    )

    post_shift = extract_post_shift_results(result, post_shift_boundary=4)

    assert post_shift.selected_indices.tolist() == [0, 3]
    assert post_shift.selected_windows == 1
    assert post_shift.rows == result.rows[1:]
    assert post_shift.first_alert_window == result.first_alert_window


def test_fixed_budget_adaptation_updates_only_encoder(toy_dataset) -> None:
    dataset = toy_dataset["dataset"]
    model = _model(dataset, seed=9)
    selected = torch.arange(dataset.train_graph.edge_labels.numel())
    encoder_before = [
        parameter.detach().clone() for parameter in model.encoder.parameters()
    ]
    transformer_before = [
        parameter.detach().clone() for parameter in model.transformer.parameters()
    ]
    model.train()
    model.encoder.eval()
    model.transformer.train()

    report = finetune_graph_encoder(
        model,
        dataset.train_graph,
        selected,
        _adaptation_config(),
        device="cpu",
    )

    assert report["optimizer_steps"] == 4
    assert report["adapted_samples"] == selected.numel()
    assert report["trainable_parameter_count"] == sum(
        parameter.numel() for parameter in model.encoder.parameters()
    )
    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            encoder_before, model.encoder.parameters(), strict=True
        )
    )
    assert all(
        torch.equal(before, after)
        for before, after in zip(
            transformer_before, model.transformer.parameters(), strict=True
        )
    )
    assert model.training is True
    assert model.encoder.training is False
    assert model.transformer.training is True


def test_insufficient_update_samples_leave_model_unchanged(toy_dataset) -> None:
    dataset = toy_dataset["dataset"]
    model = _model(dataset, seed=9)
    before = {key: tensor.clone() for key, tensor in model.state_dict().items()}
    report = finetune_graph_encoder(
        model,
        dataset.train_graph,
        torch.tensor([0]),
        _adaptation_config(shift_adaptation_min_samples=2),
        device="cpu",
    )
    assert report["optimizer_steps"] == 0
    assert all(
        torch.equal(tensor, model.state_dict()[key]) for key, tensor in before.items()
    )


def test_continuous_window_straddling_boundary_preserves_target_selection() -> None:
    result = run_monitor_stream(
        torch.tensor([0.1, 0.2, 0.3, 0.4, 0.05, 0.1]),
        labels=None,
        calibration=_calibration(alert_threshold=0.2),
        segment="pre_shift_to_post_shift",
        split="stream",
    )

    post_shift = extract_post_shift_results(result, post_shift_boundary=2)

    assert [row["start_index"] for row in post_shift.rows] == [0, 4]
    assert post_shift.selected_indices.tolist() == [0, 1, 2, 3]
