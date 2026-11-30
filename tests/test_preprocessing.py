import csv
import pickle
from pathlib import Path

import torch

from utils.dataloaders import NetFlowDataset
from utils.shift_segments import MS_PER_DAY


def _write_nonfinite_netflow_csv(csv_path: Path) -> None:
    fieldnames = [
        "IPV4_SRC_ADDR",
        "IPV4_DST_ADDR",
        "Attack",
        "Label",
        "L4_SRC_PORT",
        "L4_DST_PORT",
        "IN_BYTES",
        "IN_PKTS",
    ]
    ips = [f"10.2.0.{idx}" for idx in range(1, 7)]
    rows: list[dict[str, str | int | float]] = []
    for idx in range(20):
        label = 1 if idx % 2 else 0
        in_bytes: float = 100.0 + idx
        in_pkts: float = 1.0 + idx
        if idx == 0:
            in_bytes = float("inf")
        elif idx == 1:
            in_bytes = float("-inf")
        elif idx == 2:
            in_bytes = float("nan")
        elif idx == 3:
            in_pkts = float("nan")
        rows.append(
            {
                "IPV4_SRC_ADDR": ips[idx % len(ips)],
                "IPV4_DST_ADDR": ips[(idx + 1) % len(ips)],
                "Attack": "Malicious" if label else "Benign",
                "Label": label,
                "L4_SRC_PORT": 30_000 + idx,
                "L4_DST_PORT": 40_000 + (idx % 4),
                "IN_BYTES": in_bytes,
                "IN_PKTS": in_pkts,
            }
        )
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_temporal_v3_netflow_csv(csv_path: Path) -> None:
    fieldnames = [
        "IPV4_SRC_ADDR",
        "IPV4_DST_ADDR",
        "Attack",
        "Label",
        "FLOW_START_MILLISECONDS",
        "FLOW_END_MILLISECONDS",
        "IN_BYTES",
        "IN_PKTS",
    ]
    timestamp_order = [
        9,
        0,
        5,
        1,
        8,
        2,
        7,
        3,
        6,
        4,
        15,
        10,
        14,
        11,
        13,
        12,
        19,
        16,
        18,
        17,
    ]
    rows: list[dict[str, str | int | float]] = []
    for idx, time_rank in enumerate(timestamp_order):
        label = 1 if time_rank >= 16 else 0
        start_ms = 1_700_000_000_000 + time_rank * 1_000
        rows.append(
            {
                "IPV4_SRC_ADDR": f"10.3.0.{idx % 4}",
                "IPV4_DST_ADDR": f"10.3.1.{(idx + 1) % 4}",
                "Attack": "Malicious" if label else "Benign",
                "Label": label,
                "FLOW_START_MILLISECONDS": start_ms,
                "FLOW_END_MILLISECONDS": start_ms + 500,
                "IN_BYTES": 100.0 + time_rank,
                "IN_PKTS": 1.0 + time_rank,
            }
        )
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_cse_shift_v3_netflow_csv(csv_path: Path) -> None:
    fieldnames = [
        "IPV4_SRC_ADDR",
        "IPV4_DST_ADDR",
        "Attack",
        "Label",
        "FLOW_START_MILLISECONDS",
        "FLOW_END_MILLISECONDS",
        "IN_BYTES",
        "IN_PKTS",
    ]
    day_labels = [
        (17576, [0, 0]),
        (17577, [0, 0]),
        (17578, [0, 0]),
        (17582, [0, 0]),
        (17583, [0, 0, 1, 1]),
        (17584, [1, 1]),
        (17585, [1, 1]),
        (17589, [1, 1, 1, 1, 1]),
        (17590, [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
    ]
    rows: list[dict[str, str | int | float]] = []
    for day_id, labels in day_labels:
        for idx, label in enumerate(labels):
            start_ms = day_id * MS_PER_DAY + idx * 1_000
            # Put one post-shift value beyond the reference scaler's clipping limit
            in_bytes = day_id + idx + (30 if (day_id, idx) == (17590, 0) else 0)
            rows.append(
                {
                    "IPV4_SRC_ADDR": f"10.4.{day_id % 100}.{idx}",
                    "IPV4_DST_ADDR": f"10.5.{day_id % 100}.{idx}",
                    "Attack": "Malicious" if label else "Benign",
                    "Label": label,
                    "FLOW_START_MILLISECONDS": start_ms,
                    "FLOW_END_MILLISECONDS": start_ms + 500,
                    "IN_BYTES": float(in_bytes),
                    "IN_PKTS": 1.0 + idx,
                }
            )
    rows.reverse()
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_preprocessing_pipeline_outputs_expected_graphs(toy_dataset) -> None:
    dataset = toy_dataset["dataset"]
    processed_dir = Path(dataset.processed_dir)
    scaler_path = processed_dir / "scaler.pkl"

    assert dataset.split_mode == "stratified"
    assert processed_dir.name == "ToyNF_data_benign_seed_7"
    assert dataset.train_graph.edge_labels.numel() == 8
    assert dataset.val_graph.edge_labels.numel() == 2
    assert dataset.test_graph.edge_labels.numel() == 2
    assert int(dataset.train_graph.edge_labels.sum().item()) == 0
    assert int(dataset.val_graph.edge_labels.sum().item()) == 1
    assert int(dataset.test_graph.edge_labels.sum().item()) == 1

    assert dataset.num_edge_features == 4
    assert dataset.num_node_features == 4
    assert dataset.num_nodes == 6
    assert dataset.train_graph.edge_attr.shape == (8, 4)
    assert torch.isfinite(dataset.train_graph.edge_attr).all()
    assert float(dataset.train_graph.edge_attr.min().item()) >= 0.0
    assert float(dataset.train_graph.edge_attr.max().item()) <= 1.000001
    assert torch.all(dataset.train_graph.x == 1)

    assert scaler_path.exists()
    assert (processed_dir / "train.pt").exists()
    assert (processed_dir / "val.pt").exists()
    assert (processed_dir / "test.pt").exists()
    assert (processed_dir / ".seed").read_text().strip() == "7"


def test_v3_preprocessing_excludes_timestamp_features_and_sorts_flows(
    toy_v3_dataset,
) -> None:
    dataset = toy_v3_dataset["dataset"]
    raw_csv = toy_v3_dataset["data_dir"] / "ToyNF-v3" / "ToyNF-v3.csv"
    first_feature = dataset.train_graph.edge_attr[:, 0]
    with raw_csv.open(newline="") as handle:
        raw_timestamps = [
            int(row["FLOW_START_MILLISECONDS"]) for row in csv.DictReader(handle)
        ]

    assert dataset.train_graph.edge_labels.numel() == 8
    assert dataset.val_graph.edge_labels.numel() == 2
    assert dataset.test_graph.edge_labels.numel() == 2
    assert dataset.num_edge_features == 2
    assert dataset.num_node_features == 2
    assert dataset.num_nodes == 4
    assert any(
        curr < prev
        for prev, curr in zip(raw_timestamps, raw_timestamps[1:], strict=False)
    )
    assert hasattr(dataset.train_graph, "edge_timestamps")
    assert torch.all(torch.diff(dataset.train_graph.edge_timestamps) >= 0)
    assert torch.all(torch.diff(dataset.val_graph.edge_timestamps) >= 0)
    assert torch.all(torch.diff(dataset.test_graph.edge_timestamps) >= 0)
    assert torch.isfinite(dataset.train_graph.edge_attr).all()
    assert torch.all(torch.diff(first_feature) >= -1e-6)


def test_mixed_preprocessing_keeps_attack_edges_in_training_split(
    dataset_builder,
) -> None:
    dataset = dataset_builder(data_type="mixed", root_name="toy_graphids_mixed")[
        "dataset"
    ]

    assert dataset.train_graph.edge_labels.numel() == 16
    assert dataset.val_graph.edge_labels.numel() == 2
    assert dataset.test_graph.edge_labels.numel() == 2
    assert int(dataset.train_graph.edge_labels.sum().item()) == 8
    assert int(dataset.val_graph.edge_labels.sum().item()) == 1
    assert int(dataset.test_graph.edge_labels.sum().item()) == 1


def test_temporal_split_uses_chronological_80_10_10(
    dataset_builder,
) -> None:
    dataset = dataset_builder(
        dataset_name="ToyNF-v3",
        csv_writer=_write_temporal_v3_netflow_csv,
        data_type="mixed",
        split_mode="temporal",
        root_name="toy_graphids_temporal",
    )["dataset"]

    assert Path(dataset.processed_dir).name == "ToyNF-v3_data_mixed_seed_7_temporal"
    assert dataset.train_graph.edge_labels.numel() == 16
    assert dataset.val_graph.edge_labels.numel() == 2
    assert dataset.test_graph.edge_labels.numel() == 2
    assert int(dataset.train_graph.edge_labels.sum().item()) == 0
    assert int(dataset.val_graph.edge_labels.sum().item()) == 2
    assert int(dataset.test_graph.edge_labels.sum().item()) == 2
    assert torch.all(torch.diff(dataset.train_graph.edge_attr[:, 0]) >= -1e-6)


def test_temporal_shift_aware_pre_shift_uses_curated_day_split(
    dataset_builder,
) -> None:
    dataset = dataset_builder(
        dataset_name="NF-CSE-CIC-IDS2018-v3",
        csv_writer=_write_cse_shift_v3_netflow_csv,
        data_type="mixed",
        split_mode="temporal_shift_aware",
        distribution_segment="pre_shift",
        root_name="toy_graphids_shift_aware",
    )["dataset"]

    assert Path(dataset.processed_dir).name == (
        "NF-CSE-CIC-IDS2018-v3_data_mixed_seed_7_temporal_shift_aware_pre_shift"
    )
    assert dataset.train_graph.edge_labels.numel() == 6
    assert dataset.val_graph.edge_labels.numel() == 4
    assert dataset.test_graph.edge_labels.numel() == 6
    assert int(dataset.train_graph.edge_labels.sum().item()) == 0
    assert int(dataset.val_graph.edge_labels.sum().item()) == 0
    assert int(dataset.test_graph.edge_labels.sum().item()) == 6


def test_fraction_sampling_creates_fraction_specific_cache_and_balanced_splits(
    dataset_builder,
) -> None:
    bundle = dataset_builder(
        data_type="mixed",
        fraction=0.8,
        root_name="toy_graphids_fraction",
    )
    dataset = bundle["dataset"]

    assert Path(dataset.processed_dir).name == "ToyNF_frac_0_8_data_mixed_seed_7"
    assert dataset.train_graph.edge_labels.numel() == 12
    assert dataset.val_graph.edge_labels.numel() == 2
    assert dataset.test_graph.edge_labels.numel() == 2
    assert int(dataset.train_graph.edge_labels.sum().item()) == 6
    assert int(dataset.val_graph.edge_labels.sum().item()) == 1
    assert int(dataset.test_graph.edge_labels.sum().item()) == 1


def test_seed_specific_cache_reprocesses_without_stale_reuse(
    dataset_builder,
    capsys,
) -> None:
    bundle = dataset_builder(root_name="toy_graphids_cache")
    dataset = bundle["dataset"]
    data_dir = bundle["data_dir"]

    capsys.readouterr()
    reloaded = NetFlowDataset(
        name="ToyNF",
        data_dir=str(data_dir),
        force_reload=False,
        data_type="benign",
        seed=11,
    )
    captured = capsys.readouterr()

    assert "Processing dataset ToyNF..." in captured.out
    assert Path(reloaded.processed_dir).name == "ToyNF_data_benign_seed_11"
    assert reloaded.processed_dir != dataset.processed_dir


def test_temporal_cache_rebuilds_graphs_without_timestamps(dataset_builder) -> None:
    original = dataset_builder(
        dataset_name="NF-CSE-CIC-IDS2018-v3",
        csv_writer=_write_cse_shift_v3_netflow_csv,
        split_mode="temporal_shift_aware",
        root_name="toy_graphids_temporal_cache",
    )["dataset"]
    legacy_graph = original.train_graph.clone()
    del legacy_graph.edge_timestamps
    torch.save([legacy_graph], Path(original.processed_dir) / "train.pt")
    rebuilt = NetFlowDataset(
        name=original.name,
        data_dir=original.data_dir,
        seed=original.seed,
        split_mode=original.split_mode,
    )
    assert torch.equal(
        rebuilt.train_graph.edge_timestamps, original.train_graph.edge_timestamps
    )
    assert rebuilt.train_graph.edge_attr is not None
    assert original.train_graph.edge_attr is not None
    assert torch.equal(rebuilt.train_graph.edge_attr, original.train_graph.edge_attr)


def test_corrupted_scaler_is_rebuilt_when_reprocessing(
    dataset_builder,
    capsys,
) -> None:
    bundle = dataset_builder(root_name="toy_graphids_scaler")
    dataset = bundle["dataset"]
    data_dir = bundle["data_dir"]
    processed_dir = Path(dataset.processed_dir)
    scaler_path = processed_dir / "scaler.pkl"
    train_cache = processed_dir / "train.pt"

    scaler_path.write_bytes(b"not a pickle")
    train_cache.unlink()

    capsys.readouterr()
    rebuilt = NetFlowDataset(
        name="ToyNF",
        data_dir=str(data_dir),
        force_reload=False,
        data_type="benign",
        seed=7,
    )
    captured = capsys.readouterr()

    assert "Failed to load scaler:" in captured.out
    assert "Processing dataset ToyNF..." in captured.out
    assert scaler_path.exists()
    with scaler_path.open("rb") as handle:
        scaler = pickle.load(handle)

    assert hasattr(scaler, "transform")
    assert rebuilt.train_graph.edge_labels.numel() == 8


def test_preprocessing_replaces_non_finite_values_before_scaling(
    dataset_builder,
) -> None:
    dataset = dataset_builder(
        csv_writer=_write_nonfinite_netflow_csv,
        root_name="toy_graphids_nonfinite",
    )["dataset"]

    assert torch.isfinite(dataset.train_graph.edge_attr).all()
    assert torch.isfinite(dataset.val_graph.edge_attr).all()
    assert torch.isfinite(dataset.test_graph.edge_attr).all()
    assert float(dataset.train_graph.edge_attr.min().item()) >= 0.0
    assert float(dataset.train_graph.edge_attr.max().item()) <= 1.000001
    assert float(dataset.val_graph.edge_attr.min().item()) >= -10.0
    assert float(dataset.val_graph.edge_attr.max().item()) <= 10.0
    assert float(dataset.test_graph.edge_attr.min().item()) >= -10.0
    assert float(dataset.test_graph.edge_attr.max().item()) <= 10.0


def test_post_shift_uses_reference_scaler_and_clips_outliers(
    dataset_builder,
) -> None:
    reference = dataset_builder(
        dataset_name="NF-CSE-CIC-IDS2018-v3",
        csv_writer=_write_cse_shift_v3_netflow_csv,
        split_mode="temporal_shift_aware",
        distribution_segment="pre_shift",
        root_name="toy_graphids_reference_scaler",
    )["dataset"]
    options = {
        "name": reference.name,
        "data_dir": reference.data_dir,
        "data_type": "mixed",
        "seed": reference.seed,
        "split_mode": "temporal_shift_aware",
        "distribution_segment": "post_shift",
    }
    locally_scaled = NetFlowDataset(**options)
    target = NetFlowDataset(**options, reference_scaler_path=reference.scaler_path)

    assert target.processed_dir != locally_scaled.processed_dir
    assert target.train_graph.edge_attr is not None
    # The scaler was fitted on [17576, 17579]; the first two values are 17620 and 17591
    expected = torch.tensor([[10.0, 0.0], [5.0, 1.0]])
    torch.testing.assert_close(target.train_graph.edge_attr[:2], expected)
