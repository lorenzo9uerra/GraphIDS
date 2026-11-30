from types import SimpleNamespace

import pytest

from main import (
    EXPERIMENT_CONFIG_KEYS,
    REQUIRED_CONFIG_KEYS,
    RUNTIME_CONFIG_KEYS,
    apply_cli_config,
    build_wandb_config,
    default_checkpoint_path,
    ensure_config_keys,
    main,
    resolve_checkpoint_path,
)
from utils.parser import Parser
from utils.shift_runtime import validate_shift_config


def _args(**overrides):
    values: dict[str, object] = {key: f"{key}_value" for key in REQUIRED_CONFIG_KEYS}
    values["config"] = None
    values.update(overrides)
    return SimpleNamespace(**values)


def test_build_wandb_config_keeps_wandb_yaml_config_path() -> None:
    args = _args(config="configs/NF-UNSW-NB15-v3.yaml")

    assert build_wandb_config(args) == "configs/NF-UNSW-NB15-v3.yaml"


def test_parser_defaults_transformer_feedforward_dim_to_256() -> None:
    args = Parser().parse_args(["--data_dir", "/tmp/data"])

    assert args.ae_feedforward_dim == 256


def test_parser_shift_protocol_defaults_are_disabled_and_match_final_policy() -> None:
    args = Parser().parse_args(["--data_dir", "/tmp/data"])

    assert args.enable_shift_protocol is False

    expected_defaults = {
        "dataset_seed": None,
        "shift_condition": "static",
        "shift_num_workers": 0,
        "shift_adaptation_min_samples": 4096,
        "shift_adaptation_max_samples": 100000,
        "shift_adaptation_max_steps": 20,
        "shift_adaptation_learning_rate": 3e-5,
        "shift_adaptation_weight_decay": 0.0,
        "shift_adaptation_grad_clip": 1.0,
        "monitor_window_size": 128,
        "monitor_score_gate_quantile": 0.995,
        "monitor_statistic": "q95",
        "monitor_cusum_kappa": 0.75,
        "monitor_cusum_max_skipped_windows": 0,
        "monitor_event_false_alarm_rate": 0.01,
        "monitor_event_horizon_windows": 0,
        "monitor_bootstrap_replicates": 2000,
        "monitor_bootstrap_block_windows": 512,
        "monitor_bootstrap_seed": None,
        "monitor_min_likely_benign_fraction": 0.80,
        "monitor_max_anomaly_rate": 0.0,
    }
    assert {
        name: getattr(args, name) for name in expected_defaults
    } == expected_defaults


def test_shift_protocol_accepts_only_the_pre_to_post_cse_setup() -> None:
    protocol_args = [
        "--data_dir",
        "/tmp/data",
        "--dataset",
        "NF-CSE-CIC-IDS2018-v3",
        "--split_mode",
        "temporal_shift_aware",
        "--enable_shift_protocol",
    ]
    args = Parser().parse_args(protocol_args)

    validate_shift_config(args)

    args.distribution_segment = "post_shift"
    with pytest.raises(ValueError, match="pre_shift"):
        validate_shift_config(args)


@pytest.mark.parametrize("condition", ["known_boundary", "cusum"])
def test_shift_conditions_require_explicit_protocol(condition) -> None:
    args = Parser().parse_args(
        ["--data_dir", "/tmp/data", "--shift_condition", condition]
    )
    with pytest.raises(ValueError, match="enable_shift_protocol"):
        validate_shift_config(args)


def test_shift_test_requires_a_checkpoint_before_loading_data(
    tmp_path, monkeypatch
) -> None:
    checkpoint = tmp_path / "missing.ckpt"
    args = Parser().parse_args(
        [
            "--data_dir",
            str(tmp_path),
            "--dataset",
            "NF-CSE-CIC-IDS2018-v3",
            "--split_mode",
            "temporal_shift_aware",
            "--enable_shift_protocol",
            "--test",
            "--checkpoint",
            str(checkpoint),
        ]
    )

    def unexpected_dataset(**kwargs):
        pytest.fail("Test-only evaluation tried to load data without a checkpoint")

    monkeypatch.setattr("main.NetFlowDataset", unexpected_dataset)
    monkeypatch.setattr("main.set_seed", lambda seed: None)
    with pytest.raises(
        FileNotFoundError, match="Shift evaluation requires a checkpoint"
    ):
        main(SimpleNamespace(config=args, name="shift-test"))


def test_build_wandb_config_uses_experiment_args_without_config_file() -> None:
    args = _args(config=None, dataset="NF-UNSW-NB15-v3", data_dir="/tmp/data")

    config = build_wandb_config(args)

    assert set(config) == set(EXPERIMENT_CONFIG_KEYS)
    assert config["dataset"] == "NF-UNSW-NB15-v3"
    assert "data_dir" not in config


def test_apply_cli_config_adds_runtime_values_and_missing_defaults() -> None:
    run_config = {"split_mode": "temporal"}
    args = _args(
        data_dir="/tmp/data",
        checkpoint=None,
        reload_dataset=True,
        test=True,
        save_curve=True,
        seed=123,
        wandb=False,
        split_mode="stratified",
        distribution_segment="post_shift",
        ae_feedforward_dim=256,
    )

    apply_cli_config(run_config, args)

    for key in RUNTIME_CONFIG_KEYS:
        assert run_config[key] == getattr(args, key)
    assert run_config["split_mode"] == "temporal"
    assert run_config["distribution_segment"] == "post_shift"
    assert run_config["ae_feedforward_dim"] == 256


def test_ensure_config_keys_reports_missing_values() -> None:
    complete_config = {key: f"{key}_value" for key in REQUIRED_CONFIG_KEYS}
    ensure_config_keys(complete_config)

    with pytest.raises(KeyError, match="dataset"):
        ensure_config_keys({"data_dir": "/tmp/data"})


def test_resolve_checkpoint_path_preserves_explicit_new_path() -> None:
    config = _args(
        checkpoint="checkpoints/custom_validation.ckpt",
        dataset="NF-UNSW-NB15-v3",
        seed=42,
        wandb=False,
        split_mode="stratified",
        distribution_segment="pre_shift",
    )

    assert resolve_checkpoint_path(config, run_name="ignored") == (
        "checkpoints/custom_validation.ckpt"
    )


def test_default_checkpoint_path_includes_non_default_split() -> None:
    config = _args(
        checkpoint=None,
        dataset="NF-CSE-CIC-IDS2018-v3",
        seed=42,
        wandb=False,
        split_mode="temporal_shift_aware",
        distribution_segment="post_shift",
    )

    assert default_checkpoint_path(config, run_name="ignored") == (
        "checkpoints/GraphIDS_NF-CSE-CIC-IDS2018-v3_"
        "temporal_shift_aware_post_shift_42.ckpt"
    )
