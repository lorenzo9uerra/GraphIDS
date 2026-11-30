"""Compare benign daily reservoirs with the training reference and adjacent days.

PSI uses the retained daily samples. Classifier comparisons subsample those same
reservoirs, with a separate held-out split for each period comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

DAY_MS = 86_400_000
TIMESTAMP = "FLOW_START_MILLISECONDS"
TRAINING_DATES = ("2018-02-14", "2018-02-15", "2018-02-16")
DEFAULT_SEEDS = (24, 42, 123, 456, 789)
EXCLUDED_COLUMNS = {
    TIMESTAMP,
    "FLOW_END_MILLISECONDS",
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "Label",
    "Attack",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare benign daily feature distributions with the GraphIDS "
            "training regime using PSI and a classifier two-sample test."
        )
    )
    parser.add_argument("csv", type=Path, help="Path to the NF-CSE v3 CSV")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/nfcse_shift_analysis"),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--max-samples-per-day", type=int, default=50_000)
    parser.add_argument("--psi-bins", type=int, default=10)
    parser.add_argument("--categorical-limit", type=int, default=20)
    parser.add_argument("--epsilon", type=float, default=1e-4)
    parser.add_argument("--c2st-samples-per-domain", type=int, default=10_000)
    parser.add_argument("--c2st-max-iter", type=int, default=50)
    return parser.parse_args()


def day_id(date: str) -> int:
    timestamp = pd.Timestamp(date, tz="UTC")
    return int(timestamp.timestamp() * 1_000) // DAY_MS


def date_for_day(day: int) -> str:
    return str(pd.Timestamp(day * DAY_MS, unit="ms", tz="UTC").date())


def feature_names_from_csv(csv_path: Path) -> list[str]:
    columns = pd.read_csv(csv_path, nrows=0).columns
    required = {TIMESTAMP, "Label"}
    if missing := required.difference(columns):
        raise ValueError(f"Missing required CSV columns: {sorted(missing)}")
    return [column for column in columns if column not in EXCLUDED_COLUMNS]


def update_reservoir(
    current: tuple[np.ndarray, np.ndarray] | None,
    priorities: np.ndarray,
    values: np.ndarray,
    limit: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep a uniform sample by retaining the smallest independent random keys."""
    if current is not None:
        priorities = np.concatenate((current[0], priorities))
        values = np.concatenate((current[1], values))
    if len(priorities) > limit:
        keep = np.argpartition(priorities, limit - 1)[:limit]
        priorities = priorities[keep]
        values = values[keep]
    return priorities, values


def load_benign_daily_samples(
    csv_path: Path,
    feature_names: list[str],
    *,
    limit: int,
    seeds: tuple[int, ...],
) -> tuple[dict[int, dict[int, np.ndarray]], dict[int, int]]:
    """Collect independent, bounded uniform samples for each day and seed."""
    if limit <= 0:
        raise ValueError("max_samples_per_day must be positive")
    if not seeds:
        raise ValueError("At least one seed is required")

    generators = {seed: np.random.default_rng(seed) for seed in seeds}
    reservoirs: dict[int, dict[int, tuple[np.ndarray, np.ndarray]]] = {
        seed: {} for seed in seeds
    }
    counts: dict[int, int] = {}
    columns = pd.Index([TIMESTAMP, "Label", *feature_names])

    for chunk in pd.read_csv(csv_path, usecols=columns, chunksize=250_000):
        chunk = chunk.loc[chunk["Label"] == 0]
        if chunk.empty:
            continue
        days = chunk[TIMESTAMP].to_numpy(np.int64) // DAY_MS
        values = (
            chunk[feature_names]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
            .to_numpy(np.float32)
        )

        for day_value in np.unique(days):
            day = int(day_value)
            day_values = values[days == day]
            counts[day] = counts.get(day, 0) + len(day_values)
            for seed, generator in generators.items():
                reservoirs[seed][day] = update_reservoir(
                    reservoirs[seed].get(day),
                    generator.random(len(day_values)),
                    day_values,
                    limit,
                )

    samples = {
        seed: {
            # Partition order is unspecified; fix it before index-based sampling.
            day: values[np.argsort(priorities, kind="stable")]
            for day, (priorities, values) in daily.items()
        }
        for seed, daily in reservoirs.items()
    }
    return samples, counts


def normalized_counts(counts: np.ndarray, epsilon: float) -> np.ndarray:
    proportions = counts.astype(np.float64) / counts.sum()
    proportions = np.maximum(proportions, epsilon)
    return proportions / proportions.sum()


def psi_from_counts(
    reference_counts: np.ndarray,
    target_counts: np.ndarray,
    epsilon: float,
) -> float:
    reference = normalized_counts(reference_counts, epsilon)
    target = normalized_counts(target_counts, epsilon)
    return float(np.sum((target - reference) * np.log(target / reference)))


def feature_psi(
    reference: np.ndarray,
    target: np.ndarray,
    *,
    bins: int,
    categorical_limit: int,
    epsilon: float,
) -> tuple[float, int]:
    categories = np.union1d(reference, target)
    if len(categories) <= categorical_limit:
        # Share categorical support, including values seen only in the target.
        reference_counts = np.bincount(
            np.searchsorted(categories, reference), minlength=len(categories)
        )
        target_counts = np.bincount(
            np.searchsorted(categories, target), minlength=len(categories)
        )
        return (
            psi_from_counts(reference_counts, target_counts, epsilon),
            len(categories),
        )

    # Fit numerical bins on the reference; merge ties and keep both tails open.
    quantiles = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges = np.concatenate(([-np.inf], np.unique(quantiles[1:-1]), [np.inf]))
    reference_counts = np.histogram(reference, bins=edges)[0]
    target_counts = np.histogram(target, bins=edges)[0]
    return psi_from_counts(reference_counts, target_counts, epsilon), len(edges) - 1


def compare_features(
    reference: np.ndarray,
    target: np.ndarray,
    feature_names: list[str],
    *,
    bins: int,
    categorical_limit: int,
    epsilon: float,
) -> pd.DataFrame:
    rows = []
    for index, feature in enumerate(feature_names):
        psi, effective_bins = feature_psi(
            reference[:, index],
            target[:, index],
            bins=bins,
            categorical_limit=categorical_limit,
            epsilon=epsilon,
        )
        rows.append({"feature": feature, "psi": psi, "effective_bins": effective_bins})
    return pd.DataFrame(rows).sort_values("psi", ascending=False)


def summarize_psi(result: pd.DataFrame) -> dict[str, float | int]:
    return {
        "median_psi": float(result["psi"].median()),
        "mean_psi": float(result["psi"].mean()),
        "max_psi": float(result["psi"].max()),
        "features_ge_0_1": int((result["psi"] >= 0.1).sum()),
    }


def classifier_two_sample_auc(
    reference: np.ndarray,
    target: np.ndarray,
    *,
    max_samples_per_domain: int,
    seed: int,
    max_iter: int,
) -> tuple[float, int]:
    """Subsample the supplied reservoirs and measure held-out period ROC-AUC."""
    sample_size = min(max_samples_per_domain, len(reference), len(target))
    if sample_size < 100:
        return float("nan"), sample_size

    generator = np.random.default_rng(seed)
    reference = reference[
        generator.choice(len(reference), size=sample_size, replace=False)
    ]
    target = target[generator.choice(len(target), size=sample_size, replace=False)]
    features = np.concatenate((reference, target))
    domains = np.concatenate(
        (np.zeros(sample_size, dtype=np.int8), np.ones(sample_size, dtype=np.int8))
    )
    model_seed = int(generator.integers(np.iinfo(np.int32).max))
    train_x, test_x, train_y, test_y = train_test_split(
        features,
        domains,
        test_size=0.3,
        random_state=model_seed,
        stratify=domains,
    )
    classifier = HistGradientBoostingClassifier(
        learning_rate=0.1,
        max_iter=max_iter,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        early_stopping="auto",
        validation_fraction=0.1,
        n_iter_no_change=10,
        tol=1e-7,
        random_state=model_seed,
    )
    classifier.fit(train_x, train_y)
    probabilities = classifier.predict_proba(test_x)[:, 1]
    return float(roc_auc_score(test_y, probabilities)), sample_size


def compare_samples(
    reference: np.ndarray,
    target: np.ndarray,
    feature_names: list[str],
    args: argparse.Namespace,
    *,
    classifier_seed: int | None,
) -> tuple[pd.DataFrame, dict[str, float | int | None]]:
    """Compute PSI and, when eligible, the classifier diagnostic for one pair."""
    psi = compare_features(
        reference,
        target,
        feature_names,
        bins=args.psi_bins,
        categorical_limit=args.categorical_limit,
        epsilon=args.epsilon,
    )
    auc, sample_size = float("nan"), 0
    if classifier_seed is not None:
        auc, sample_size = classifier_two_sample_auc(
            reference,
            target,
            max_samples_per_domain=args.c2st_samples_per_domain,
            seed=classifier_seed,
            max_iter=args.c2st_max_iter,
        )
    return psi, {
        **summarize_psi(psi),
        "c2st_auc": auc,
        "c2st_samples_per_domain": sample_size,
        "c2st_seed": classifier_seed,
    }


def c2st_seed(seed: int, left_day: int, right_day: int) -> int:
    sequence = np.random.SeedSequence((seed, left_day, right_day))
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def aggregate_daily(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.groupby("date", as_index=False).agg(
        benign_rows=("benign_rows", "first"),
        supported=("supported", "first"),
        median_psi_mean=("median_psi", "mean"),
        median_psi_sd=("median_psi", "std"),
        features_ge_0_1_mean=("features_ge_0_1", "mean"),
        c2st_auc_mean=("c2st_auc", "mean"),
        c2st_auc_sd=("c2st_auc", "std"),
    )


def aggregate_adjacent(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.groupby(["from_date", "to_date"], as_index=False).agg(
        median_psi_mean=("median_psi", "mean"),
        median_psi_sd=("median_psi", "std"),
        c2st_auc_mean=("c2st_auc", "mean"),
        c2st_auc_sd=("c2st_auc", "std"),
    )


def run_analysis(args: argparse.Namespace) -> None:
    seeds = tuple(dict.fromkeys(args.seeds))
    feature_names = feature_names_from_csv(args.csv)
    print(f"Sampling benign flows for {len(seeds)} seeds...", flush=True)
    samples_by_seed, counts = load_benign_daily_samples(
        args.csv,
        feature_names,
        limit=args.max_samples_per_day,
        seeds=seeds,
    )
    training_days = tuple(day_id(date) for date in TRAINING_DATES)
    missing_days = set(training_days).difference(counts)
    if missing_days:
        missing_dates = [date_for_day(day) for day in sorted(missing_days)]
        raise ValueError(f"Training days are absent from the CSV: {missing_dates}")

    daily_rows: list[dict[str, object]] = []
    adjacent_rows: list[dict[str, object]] = []
    feature_rows: list[pd.DataFrame] = []
    supported_days = sorted(
        day for day, count in counts.items() if count >= args.max_samples_per_day
    )

    print("Computing PSI and classifier two-sample statistics...", flush=True)
    for seed, daily_samples in samples_by_seed.items():
        baseline = np.concatenate([daily_samples[day] for day in training_days])
        for day, target in sorted(daily_samples.items()):
            supported = day in supported_days
            comparison_seed = (
                c2st_seed(seed, training_days[0], day)
                if supported and day not in training_days
                else None
            )
            psi, diagnostics = compare_samples(
                baseline, target, feature_names, args, classifier_seed=comparison_seed
            )
            daily_rows.append(
                {
                    "seed": seed,
                    "date": date_for_day(day),
                    "benign_rows": counts[day],
                    "sample_rows": len(target),
                    "supported": supported,
                    **diagnostics,
                }
            )
            psi.insert(0, "date", date_for_day(day))
            psi.insert(0, "seed", seed)
            feature_rows.append(psi)

        for left, right in zip(supported_days, supported_days[1:], strict=False):
            left_sample = daily_samples[left]
            right_sample = daily_samples[right]
            _, diagnostics = compare_samples(
                left_sample,
                right_sample,
                feature_names,
                args,
                classifier_seed=c2st_seed(seed, left, right),
            )
            adjacent_rows.append(
                {
                    "seed": seed,
                    "from_date": date_for_day(left),
                    "to_date": date_for_day(right),
                    **diagnostics,
                }
            )

    daily_by_seed = pd.DataFrame(daily_rows)
    daily_by_seed["c2st_seed"] = daily_by_seed["c2st_seed"].astype("Int64")
    adjacent_by_seed = pd.DataFrame(adjacent_rows)
    feature_by_seed = pd.concat(feature_rows, ignore_index=True)
    daily_summary = aggregate_daily(daily_by_seed)
    adjacent_summary = aggregate_adjacent(adjacent_by_seed)
    feature_summary = feature_by_seed.groupby(["date", "feature"], as_index=False).agg(
        psi_mean=("psi", "mean"), psi_sd=("psi", "std")
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    daily_by_seed.to_csv(args.output_dir / "daily_by_seed.csv", index=False)
    daily_summary.to_csv(args.output_dir / "daily_summary.csv", index=False)
    adjacent_by_seed.to_csv(args.output_dir / "adjacent_by_seed.csv", index=False)
    adjacent_summary.to_csv(args.output_dir / "adjacent_summary.csv", index=False)
    feature_by_seed.to_csv(args.output_dir / "feature_psi_by_seed.csv", index=False)
    feature_summary.to_csv(args.output_dir / "feature_psi_summary.csv", index=False)
    metadata = {
        "csv": str(args.csv.resolve()),
        "csv_sha256": file_sha256(args.csv),
        "script_sha256": file_sha256(Path(__file__)),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "sample_order": "ascending reservoir priority",
        "sample_sha256": {
            str(seed): {
                date_for_day(day): hashlib.sha256(values.tobytes()).hexdigest()
                for day, values in sorted(daily.items())
            }
            for seed, daily in samples_by_seed.items()
        },
        "label_filter": "Label == 0",
        "training_dates": TRAINING_DATES,
        "feature_names": feature_names,
        "seeds": seeds,
        "max_samples_per_day": args.max_samples_per_day,
        "psi_bins": args.psi_bins,
        "categorical_limit": args.categorical_limit,
        "epsilon": args.epsilon,
        "c2st": {
            "classifier": "HistGradientBoostingClassifier",
            "daily_reference": "pooled training dates",
            "training_dates_evaluated": False,
            "samples_per_domain": args.c2st_samples_per_domain,
            "test_fraction": 0.3,
            "max_iter": args.c2st_max_iter,
            "max_leaf_nodes": 15,
            "learning_rate": 0.1,
            "l2_regularization": 1.0,
            "early_stopping": "auto",
            "validation_fraction": 0.1,
            "n_iter_no_change": 10,
            "tol": 1e-7,
        },
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )

    columns = [
        "date",
        "benign_rows",
        "supported",
        "median_psi_mean",
        "median_psi_sd",
        "features_ge_0_1_mean",
        "c2st_auc_mean",
        "c2st_auc_sd",
    ]
    print(daily_summary[columns].to_string(index=False, float_format="%.4f"))
    print(f"\nWrote analysis artifacts to {args.output_dir}")


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main() -> None:
    run_analysis(parse_args())


if __name__ == "__main__":
    main()
