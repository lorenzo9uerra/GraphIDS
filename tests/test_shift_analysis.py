import numpy as np
import pandas as pd

from scripts import analyze_nfcse_shift
from scripts.analyze_nfcse_shift import (
    classifier_two_sample_auc,
    feature_psi,
    load_benign_daily_samples,
    psi_from_counts,
    update_reservoir,
)


def test_psi_is_zero_for_equal_counts() -> None:
    counts = np.array([10, 20, 30])
    assert psi_from_counts(counts, counts, epsilon=1e-4) == 0.0


def test_feature_psi_detects_a_categorical_shift() -> None:
    reference = np.array([0] * 90 + [1] * 10)
    target = np.array([0] * 10 + [1] * 90)

    psi, bins = feature_psi(
        reference,
        target,
        bins=10,
        categorical_limit=20,
        epsilon=1e-4,
    )

    assert bins == 2
    assert psi > 1.0


def test_reservoir_keeps_the_requested_number_of_rows() -> None:
    values = np.arange(20).reshape(10, 2)
    priorities = np.arange(10, dtype=float)[::-1]

    kept_priorities, kept_values = update_reservoir(None, priorities, values, limit=4)

    assert len(kept_priorities) == 4
    assert set(kept_values[:, 0]) == {12, 14, 16, 18}


def test_daily_sample_order_does_not_depend_on_partition_order(
    tmp_path, monkeypatch
) -> None:
    frame = pd.DataFrame(
        {
            "FLOW_START_MILLISECONDS": np.arange(20),
            "Label": np.zeros(20, dtype=int),
            "feature": np.arange(20, dtype=float),
        }
    )
    monkeypatch.setattr(
        pd, "read_csv", lambda *args, **kwargs: [frame[:10], frame[10:]]
    )
    expected, counts = load_benign_daily_samples(
        tmp_path / "flows.csv", ["feature"], limit=4, seeds=(24, 42)
    )
    update = analyze_nfcse_shift.update_reservoir

    def reverse_partition(*args, **kwargs):
        priorities, values = update(*args, **kwargs)
        return priorities[::-1], values[::-1]

    monkeypatch.setattr(analyze_nfcse_shift, "update_reservoir", reverse_partition)
    actual, actual_counts = load_benign_daily_samples(
        tmp_path / "flows.csv", ["feature"], limit=4, seeds=(24, 42)
    )

    assert actual_counts == counts == {0: 20}
    for seed in (24, 42):
        np.testing.assert_array_equal(actual[seed][0], expected[seed][0])


def test_classifier_test_detects_joint_shift_with_stable_marginals() -> None:
    generator = np.random.default_rng(7)
    reference_x = generator.normal(size=5_000)
    target_x = generator.normal(size=5_000)
    reference = np.column_stack(
        (reference_x, reference_x + generator.normal(scale=0.1, size=5_000))
    )
    target = np.column_stack(
        (target_x, -target_x + generator.normal(scale=0.1, size=5_000))
    )

    auc, sample_size = classifier_two_sample_auc(
        reference,
        target,
        max_samples_per_domain=4_000,
        seed=42,
        max_iter=50,
    )

    assert sample_size == 4_000
    assert auc > 0.9


def test_classifier_test_stays_near_chance_for_equal_distributions() -> None:
    generator = np.random.default_rng(1)
    reference = generator.normal(size=(5_000, 4))
    target = generator.normal(size=(5_000, 4))

    auc, _ = classifier_two_sample_auc(
        reference,
        target,
        max_samples_per_domain=4_000,
        seed=42,
        max_iter=50,
    )

    assert 0.45 < auc < 0.55
