import argparse


class Parser(argparse.ArgumentParser):
    def __init__(self):
        super().__init__(description="GraphIDS")
        self.add_argument(
            "--config",
            type=str,
            default=None,
            help="Path to the config file",
        )
        self.add_argument(
            "--data_dir",
            type=str,
            required=True,
            help="Path to the data directory containing the datasets directories",
        )
        self.add_argument(
            "--checkpoint",
            type=str,
            default=None,
            help="Path to the checkpoint file",
        )
        self.add_argument(
            "--seed",
            type=int,
            default=24,
            help="Seed for reproducibility",
        )
        self.add_argument(
            "--dataset_seed",
            type=int,
            default=None,
            help=(
                "Optional seed used only for dataset subsampling and caches; "
                "defaults to --seed"
            ),
        )
        self.add_argument(
            "--dataset",
            type=str,
            default="NF-UNSW-NB15-v3",
            choices=[
                "NF-UNSW-NB15-v3",
                "NF-CSE-CIC-IDS2018-v3",
                "NF-UNSW-NB15-v2",
                "NF-CSE-CIC-IDS2018-v2",
            ],
            help="Dataset to use for training, validation and testing",
        )
        self.add_argument(
            "--fanout",
            type=int,
            default=-1,
            help="The number of edges to be sampled for each node",
        )
        self.add_argument(
            "--edim_out",
            type=int,
            default=64,
            help="Output dimension of the edges features for the encoder",
        )
        self.add_argument(
            "--ae_embedding_dim",
            type=int,
            default=32,
            help="Dimension of the embeddings for the Transformer",
        )
        self.add_argument(
            "--ae_feedforward_dim",
            type=int,
            default=256,
            help="Dimension of the Transformer feedforward network",
        )
        self.add_argument(
            "--dropout",
            type=float,
            default=0.0,
            help="Dropout rate for the GNN",
        )
        self.add_argument(
            "--ae_dropout",
            type=float,
            default=0.0,
            help="Dropout rate for the Transformer",
        )
        self.add_argument(
            "--learning_rate",
            "-lr",
            type=float,
            default=5e-4,
            help="Learning rate for the optimizer",
        )
        self.add_argument(
            "--weight_decay",
            type=float,
            default=0.7,
            help="Weight decay for the GNN encoder",
        )
        self.add_argument(
            "--ae_weight_decay",
            type=float,
            default=1e-2,
            help="Weight decay for the Transformer",
        )
        self.add_argument(
            "--num_epochs", type=int, default=100, help="Number of epochs to train for"
        )
        self.add_argument(
            "--fraction",
            type=float,
            default=None,
            help="Fraction of the dataset to use for training and testing",
        )
        self.add_argument(
            "--split_mode",
            type=str,
            default="stratified",
            choices=["stratified", "temporal", "temporal_shift_aware"],
            help="Dataset split protocol to use",
        )
        self.add_argument(
            "--distribution_segment",
            type=str,
            default="pre_shift",
            choices=["pre_shift", "post_shift"],
            help=(
                "Distribution segment for temporal_shift_aware splits "
                "(currently defined for NF-CSE-CIC-IDS2018-v3)"
            ),
        )
        self.add_argument(
            "--patience",
            type=int,
            default=30,
            help="Patience for early stopping of the GNN",
        )
        self.add_argument(
            "--positional_encoding",
            "-pe",
            type=str,
            default="None",
            choices=["None", "learnable", "sinusoidal"],
            help="Use positional encoding for the Transformer",
        )
        self.add_argument(
            "--agg_type",
            type=str,
            default="mean",
            choices=["mean"],
            help="Type of aggregation to use for the GNN",
        )
        self.add_argument(
            "--num_layers",
            type=int,
            default=1,
            help="Number of layers for Transformer",
        )
        self.add_argument(
            "--mask_ratio",
            type=float,
            default=0.0,
            help="Mask ratio for the Transformer",
        )
        self.add_argument(
            "--step_percent",
            type=float,
            default=1.0,
            help="Step percent for the Transformer",
        )
        self.add_argument(
            "--data_type",
            type=str,
            default="benign",
            choices=["benign", "mixed"],
            help="Type of training data to use (either 'benign' or 'mixed')",
        )
        self.add_argument(
            "--test", action="store_true", help="If true, don't train the model"
        )
        self.add_argument(
            "--reload_dataset",
            action="store_true",
            help="If true, force reload the dataset",
        )
        self.add_argument(
            "--batch_size",
            type=int,
            default=16384,
            help="Batch size for training the encoder",
        )
        self.add_argument(
            "--ae_batch_size",
            type=int,
            default=64,
            help="Batch size for the Transformer",
        )
        self.add_argument(
            "--wandb",
            action="store_true",
            help="If true, enable wandb online logging",
        )
        self.add_argument(
            "--save_curve",
            action="store_true",
            help="If true, compute and store the precision-recall curve",
        )
        self.add_argument(
            "--metrics_output",
            type=str,
            default=None,
            help="Optional path for a JSON summary of final test metrics",
        )
        self.add_argument(
            "--window_size",
            type=int,
            default=512,
            help="Window size for the anomaly detection algorithm",
        )
        self.add_argument(
            "--enable_shift_protocol",
            action="store_true",
            help="Run the distribution-shift study after baseline testing",
        )
        self.add_argument(
            "--shift_condition",
            choices=["static", "known_boundary", "cusum"],
            default="static",
            help="Keep the model static or adapt after the known boundary or a CUSUM alert",
        )
        self.add_argument(
            "--shift_output_dir",
            type=str,
            default="outputs/cusum_shift_all_trusted",
            help="Directory where CUSUM shift-protocol artifacts are written",
        )
        self.add_argument(
            "--shift_num_workers",
            type=int,
            default=0,
            help="Worker processes used by shift-protocol graph loaders",
        )
        self.add_argument(
            "--shift_adaptation_min_samples",
            type=int,
            default=4096,
            help="Minimum trusted samples required before adaptation is attempted",
        )
        self.add_argument(
            "--shift_adaptation_max_samples",
            type=int,
            default=100000,
            help=(
                "Deterministic cap on the shared update and calibration pool; zero keeps "
                "the full selected pool"
            ),
        )
        self.add_argument(
            "--shift_adaptation_max_steps",
            type=int,
            default=20,
            help="Exact optimizer-step budget for fixed-budget adaptation",
        )
        self.add_argument(
            "--shift_adaptation_learning_rate",
            type=float,
            default=3e-5,
            help="Learning rate for trusted encoder fine-tuning",
        )
        self.add_argument(
            "--shift_adaptation_weight_decay",
            type=float,
            default=0.0,
            help=("Encoder weight decay used for post-shift fine-tuning"),
        )
        self.add_argument(
            "--shift_adaptation_grad_clip",
            type=float,
            default=1.0,
            help="Gradient clipping norm for trusted post-shift fine-tuning",
        )
        self.add_argument(
            "--monitor_window_size",
            type=int,
            default=128,
            help="Number of chronological anomaly scores per CUSUM window",
        )
        self.add_argument(
            "--monitor_score_gate_quantile",
            type=float,
            default=0.995,
            help="Reference score quantile used as the likely-benign gate",
        )
        self.add_argument(
            "--monitor_statistic",
            type=str,
            default="q95",
            choices=["mean", "q50", "q90", "q95"],
            help="Likely-benign window statistic used by the upper-sided CUSUM",
        )
        self.add_argument(
            "--monitor_cusum_kappa",
            type=float,
            default=0.75,
            help="Slack parameter subtracted at each upper-sided CUSUM step",
        )
        self.add_argument(
            "--monitor_cusum_max_skipped_windows",
            type=int,
            default=0,
            help=(
                "Discarded windows tolerated before resetting CUSUM; "
                "use -1 to preserve it indefinitely"
            ),
        )
        self.add_argument(
            "--monitor_event_false_alarm_rate",
            type=float,
            default=0.01,
            help="Target probability of any false drift event over one horizon",
        )
        self.add_argument(
            "--monitor_event_horizon_windows",
            type=int,
            default=0,
            help="Calibration horizon in windows (0 uses the replay length)",
        )
        self.add_argument(
            "--monitor_bootstrap_replicates",
            type=int,
            default=2000,
            help="Moving-block bootstrap trajectories used for event calibration",
        )
        self.add_argument(
            "--monitor_bootstrap_block_windows",
            type=int,
            default=512,
            help="Consecutive validation windows retained in each bootstrap block",
        )
        self.add_argument(
            "--monitor_bootstrap_seed",
            type=int,
            default=None,
            help="Optional bootstrap seed (defaults to the model seed)",
        )
        self.add_argument(
            "--monitor_min_likely_benign_fraction",
            type=float,
            default=0.80,
            help="Minimum fraction of a window that must pass the benign gate",
        )
        self.add_argument(
            "--monitor_max_anomaly_rate",
            type=float,
            default=0.0,
            help="Maximum predicted anomaly rate allowed for a trusted window",
        )
