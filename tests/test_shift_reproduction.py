from argparse import Namespace

from scripts.run_shift_experiments import experiment_commands, run_suite


def test_suite_trains_reference_before_test_only_target_conditions(
    tmp_path, monkeypatch
):
    calls = []
    monkeypatch.setattr(
        "scripts.run_shift_experiments.subprocess.run",
        lambda command, **kwargs: calls.append((command, kwargs)),
    )
    run_suite(
        Namespace(
            seeds=[24],
            data_dir=tmp_path / "data",
            output_dir=tmp_path / "outputs",
            checkpoint_dir=tmp_path / "checkpoints",
            dry_run=False,
        )
    )

    assert len(calls) == 4
    reference, static, supplied, continuous = [command for command, _ in calls]
    assert "--test" not in reference
    for command, condition in (
        (static, "static"),
        (supplied, "known_boundary"),
        (continuous, "cusum"),
    ):
        assert "--test" in command
        assert command[command.index("--shift_condition") + 1] == condition
    for command, kwargs in calls:
        assert command[command.index("--distribution_segment") + 1] == "pre_shift"
        assert command[command.index("--dataset_seed") + 1] == "42"
        assert kwargs["env"]["PYTHONHASHSEED"] == "24"
        assert kwargs["check"] is True
    checkpoints = [command[command.index("--checkpoint") + 1] for command, _ in calls]
    assert len(set(checkpoints)) == 1


def test_existing_reference_is_reused_and_dry_run_does_not_launch(
    tmp_path, monkeypatch
):
    checkpoint = tmp_path / "cusum_shift_controlled_v10_data42_seed42.ckpt"
    checkpoint.touch()
    commands = experiment_commands(
        42, data_dir=tmp_path, output_dir=tmp_path / "results", checkpoint_dir=tmp_path
    )
    assert [name for name, _ in commands] == [
        "static",
        "known_boundary",
        "cusum",
    ]

    def unexpected_run(*args, **kwargs):
        raise AssertionError("Dry run launched an experiment")

    monkeypatch.setattr("scripts.run_shift_experiments.subprocess.run", unexpected_run)
    run_suite(
        Namespace(
            seeds=[42],
            data_dir=tmp_path,
            output_dir=tmp_path / "results",
            checkpoint_dir=tmp_path,
            dry_run=True,
        )
    )
    assert not (tmp_path / "results").exists()
