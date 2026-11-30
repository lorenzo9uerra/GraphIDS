import json
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from torch_geometric.data import Data

import utils.shift_protocol as protocol
from utils.dataloaders import NetFlowDataset
from utils.parser import Parser
from utils.shift_adaptation import empty_adaptation_report
from utils.shift_scores import ScoreBundle


def _run_protocol(tmp_path, monkeypatch, case):
    condition = "static" if case == "static" else "cusum"
    if case in {"insufficient", "capped"}:
        condition = "known_boundary"
    config = Parser().parse_args(["--data_dir", str(tmp_path)])
    vars(config).update(
        dataset="NF-CSE-CIC-IDS2018-v3",
        seed=42,
        dataset_seed=42,
        split_mode="temporal_shift_aware",
        enable_shift_protocol=True,
        shift_output_dir=str(tmp_path),
        shift_condition=condition,
        shift_adaptation_min_samples=9 if case == "insufficient" else 1,
        shift_adaptation_max_samples=3 if case == "capped" else 100000,
        monitor_window_size=4,
        monitor_score_gate_quantile=1.0,
        monitor_statistic="mean",
        monitor_cusum_kappa=0.0,
        monitor_bootstrap_replicates=8,
        monitor_bootstrap_block_windows=2,
        monitor_min_likely_benign_fraction=0.5,
    )

    def graph(start=0):
        return Data(
            x=torch.ones(2, 1),
            edge_index=torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0]]),
            edge_attr=torch.zeros(4, 1),
            edge_labels=torch.zeros(4, dtype=torch.long),
            edge_timestamps=torch.arange(start, start + 4),
            num_nodes=2,
        )

    pre_shift = SimpleNamespace(
        train_graph=graph(),
        val_graph=graph(),
        test_graph=graph(),
        scaler_path="reference-scaler.pkl",
        processed_dir="reference-cache",
        seed=42,
    )
    post_shift = SimpleNamespace(
        train_graph=graph(),
        val_graph=graph(4),
        test_graph=graph(8),
        processed_dir="target-cache",
    )
    train = ScoreBundle(torch.tensor([0.1, 0.2, 0.3, 0.4]), torch.zeros(4).long())
    validation = ScoreBundle(
        torch.tensor([0.1, 0.1, 0.8, 0.9]), torch.tensor([0, 0, 1, 1])
    )
    earlier = ScoreBundle(
        torch.full((4,), 0.3 if case == "early" else 0.2),
        torch.tensor([0, 0, 1, 1]),
    )
    stream = ScoreBundle(
        torch.zeros(8) if case == "no_alert" else torch.tensor([0.3] * 4 + [0.35] * 4),
        torch.tensor([0, 0, 1, 1] * 2),
    )
    test = ScoreBundle(torch.tensor([0.15, 0.25, 0.6, 0.8]), torch.tensor([0, 0, 1, 1]))
    bundles = iter(
        [
            train,
            validation,
            earlier,
            stream,
            test,
            ScoreBundle(stream.scores / 2, stream.labels),
            ScoreBundle(test.scores / 2, test.labels),
        ]
    )
    scored_graphs = []
    events = []
    selected_pools = []
    refreshed_scores = []

    def collect(model, graph, config, device):
        events.append("score")
        scored_graphs.append(graph)
        return next(bundles)

    def adapt(model, graph, indices, config, device):
        events.append("adapt")
        assert graph is scored_graphs[3]
        assert graph is not post_shift.test_graph
        selected_pools.append(indices.tolist())
        if indices.numel() < config.shift_adaptation_min_samples:
            return empty_adaptation_report()
        return {
            "optimizer_steps": 20,
            "adapted_samples": indices.numel(),
            "trainable_parameter_count": 1,
            "trainable_tensor_count": 1,
        }

    original_refresh = protocol.refresh_threshold

    def refresh(scores, quantile, fallback):
        events.append("refresh")
        refreshed_scores.append(scores.tolist())
        return original_refresh(scores, quantile, fallback)

    monkeypatch.setattr(protocol, "build_post_shift_dataset", lambda *args: post_shift)
    monkeypatch.setattr(protocol, "collect_scores", collect)
    monkeypatch.setattr(protocol, "finetune_graph_encoder", adapt)
    monkeypatch.setattr(protocol, "refresh_threshold", refresh)
    summary = protocol.run_shift_protocol(
        model=object(),
        pre_shift_dataset=cast(NetFlowDataset, pre_shift),
        config=config,
        checkpoint_threshold=0.5,
        device="cpu",
    )
    assert all(
        actual is expected
        for actual, expected in zip(
            scored_graphs[:3],
            [pre_shift.train_graph, pre_shift.val_graph, pre_shift.test_graph],
            strict=True,
        )
    )
    assert scored_graphs[4] is post_shift.test_graph
    if summary["adaptation"]["optimizer_steps"]:
        assert scored_graphs[5] is scored_graphs[3]
        assert scored_graphs[6] is post_shift.test_graph
        # Refresh uses exactly the selected flows, rescored after the model update
        indices = torch.tensor(selected_pools[0])
        assert refreshed_scores == [(stream.scores[indices] / 2).tolist()]
    assert json.loads((tmp_path / "summary.json").read_text()) == summary
    return (
        summary,
        json.loads((tmp_path / "thresholds.json").read_text()),
        selected_pools,
        events,
    )


@pytest.mark.parametrize(
    "case",
    ["static", "early", "late", "no_alert", "insufficient", "capped"],
)
def test_protocol_has_one_post_adaptation_refresh(tmp_path, monkeypatch, case):
    summary, thresholds, pools, events = _run_protocol(tmp_path, monkeypatch, case)
    adapted = case in {"late", "capped"}
    assert summary["adaptation"]["optimizer_steps"] == (20 if adapted else 0)
    assert summary["study_version"] == "all_trusted_single_refresh_v1"
    if adapted:
        expected_pool = [0, 4, 7] if case == "capped" else list(range(8))
        assert pools == [expected_pool]
        assert summary["num_selected_samples"] == len(expected_pool)
        assert thresholds["final_detection_threshold"] == pytest.approx(0.175)
        assert events == ["score"] * 5 + ["adapt", "score", "refresh", "score"]
        assert summary["final_threshold_source"] == "adapted_target"
    else:
        assert (
            thresholds["final_detection_threshold"] == thresholds["detection_threshold"]
        )
        assert summary["target_test_final"] == summary["target_test_static"]
        assert "refresh" not in events
        assert events.count("score") == 5
    if case == "early":
        assert summary["alert_before_target"] is True
        assert summary["adaptation_trigger_valid"] is False
        assert summary["num_selected_samples"] == 0
    if case == "no_alert":
        assert summary["first_alert_sample"] is None
        assert summary["adaptation_trigger_valid"] is False
