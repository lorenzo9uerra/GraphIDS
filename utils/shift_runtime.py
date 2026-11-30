"""CLI validation, checkpoint provenance, and shift-experiment logging."""

# Reference training is unchanged; the adaptation study has a separate version
SHIFT_CHECKPOINT_PROTOCOL_VERSION = "cusum_shift_oracle_diagnostic_v8"
SHIFT_STUDY_VERSION = "all_trusted_single_refresh_v1"
SHIFT_TARGET_SEGMENT = "post_shift"
SHIFT_CONFIG_PREFIXES = ("enable_shift_", "shift_", "monitor_")


def validate_shift_config(config) -> None:
    if config.shift_condition not in {"static", "known_boundary", "cusum"}:
        raise ValueError("Unknown shift_condition.")
    if not config.enable_shift_protocol:
        if config.shift_condition != "static":
            raise ValueError("Shift conditions require --enable_shift_protocol.")
        return

    required = {
        "dataset": ("NF-CSE-CIC-IDS2018-v3", "NF-CSE-CIC-IDS2018-v3"),
        "data_type": ("benign", "data_type=benign"),
        "split_mode": ("temporal_shift_aware", "split_mode=temporal_shift_aware"),
        "distribution_segment": ("pre_shift", "the pre_shift segment"),
    }
    for field, (expected, description) in required.items():
        if getattr(config, field) != expected:
            raise ValueError(f"CUSUM shift protocol requires {description}.")

    if config.monitor_window_size <= 0:
        raise ValueError("monitor_window_size must be positive.")
    if not 0.0 < config.monitor_min_likely_benign_fraction <= 1.0:
        raise ValueError("monitor_min_likely_benign_fraction must be in (0, 1].")


def build_checkpoint_metadata(config, dataset) -> dict[str, object]:
    metadata: dict[str, object] = {
        "dataset": config.dataset,
        "data_type": config.data_type,
        "fraction": None if config.fraction is None else float(config.fraction),
        "seed": int(config.seed),
        "split_mode": config.split_mode,
        "distribution_segment": config.distribution_segment,
        "num_node_features": int(dataset.num_node_features),
        "num_edge_features": int(dataset.num_edge_features),
        "edim_out": int(config.edim_out),
        "ae_embedding_dim": int(config.ae_embedding_dim),
        "ae_feedforward_dim": int(config.ae_feedforward_dim),
        "num_layers": int(config.num_layers),
        "window_size": int(config.window_size),
        "agg_type": config.agg_type,
        "mask_ratio": float(config.mask_ratio),
        "positional_encoding": config.positional_encoding,
    }
    if config.enable_shift_protocol:
        metadata.update(
            {
                "protocol": SHIFT_CHECKPOINT_PROTOCOL_VERSION,
                "shift_target_segment": SHIFT_TARGET_SEGMENT,
            }
        )
    if config.dataset_seed is not None:
        metadata["dataset_seed"] = int(config.dataset_seed)
    return metadata


def run_shift_experiment(
    *,
    model,
    dataset,
    config,
    checkpoint_threshold,
    device,
    run,
) -> dict[str, object]:
    from utils.shift_protocol import run_shift_protocol

    print("Running CUSUM shift protocol...")
    summary = run_shift_protocol(
        model=model,
        pre_shift_dataset=dataset,
        config=config,
        checkpoint_threshold=checkpoint_threshold,
        device=device,
    )
    run.log(
        {
            "shift_reference_mcc": summary["reference_test"]["mcc"],
            "shift_target_static_mcc": summary["target_test_static"]["mcc"],
            "shift_target_final_mcc": summary["target_test_final"]["mcc"],
            "shift_target_static_pr_auc": summary["target_test_static"]["pr_auc"],
            "shift_target_final_pr_auc": summary["target_test_final"]["pr_auc"],
            "shift_reference_false_alert_rate": summary["reference_false_alert_rate"],
            "shift_target_alert_rate": summary["target_alert_rate"],
        }
    )
    return {"shift_summary": summary}
