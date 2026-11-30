"""Graph scoring and anomaly-threshold calibration for the shift study."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef
from torch.utils.data import DataLoader
from torch_geometric.loader import LinkNeighborLoader

from utils.dataloaders import SequentialDataset, collate_fn
from utils.trainers import calculate_errors


@dataclass
class ScoreBundle:
    """Aligned flow scores and labels; evaluation never changes the scores."""

    scores: torch.Tensor
    labels: torch.Tensor

    def metrics(self, threshold: float) -> ScoreMetrics:
        return evaluate_scores(self.scores, self.labels, threshold)


class ScoreMetrics(TypedDict):
    mcc: float
    macro_f1: float
    pr_auc: float
    threshold: float


def make_shift_loader(
    graph,
    config,
    device,
    *,
    edge_indices: torch.Tensor | None = None,
):
    """Visit selected edges in order, keeping the full graph as neighbor context."""
    num_workers = max(0, int(config.shift_num_workers))
    if edge_indices is None:
        edge_label_index = graph.edge_index
        edge_label = graph.edge_labels
    else:
        edge_indices = edge_indices.detach().cpu().long()
        edge_label_index = graph.edge_index[:, edge_indices]
        edge_label = graph.edge_labels[edge_indices]
    return LinkNeighborLoader(
        data=graph,
        num_neighbors=[config.fanout],
        edge_label_index=edge_label_index,
        edge_label=edge_label,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device == "cuda",
        persistent_workers=num_workers > 0,
        drop_last=False,
    )


def collect_scores(model, graph, config, device) -> ScoreBundle:
    """Score a complete partition graph, preserving its flow order.

    This is offline graph inference. The monitor subsequently replays these
    scores in timestamp order. Labels stay aligned for pre-shift calibration
    and retrospective evaluation.
    """
    model.eval()
    scores = []
    labels = []
    with torch.inference_mode():
        for batch in make_shift_loader(graph, config, device):
            batch.batch_edge_couples = batch.edge_label_index.t()
            batch = batch.to(device)
            embeddings = model.encoder(
                batch.edge_index,
                batch.edge_attr,
                batch.batch_edge_couples,
                batch.num_nodes,
            )
            labels.append(batch.edge_label.cpu())
            sequence_loader = DataLoader(
                SequentialDataset(
                    embeddings,
                    window=config.window_size,
                    step=config.window_size,
                    device=device,
                ),
                batch_size=config.ae_batch_size,
                collate_fn=collate_fn,
            )
            for sequence, mask in sequence_loader:
                reconstruction = model.transformer(sequence, mask)
                scores.append(calculate_errors(reconstruction, sequence, mask).cpu())

    collected_scores = torch.cat(scores).float()
    collected_labels = torch.cat(labels).long()
    if collected_scores.numel() != collected_labels.numel():
        raise RuntimeError("Anomaly scores and labels lost alignment.")
    return ScoreBundle(scores=collected_scores, labels=collected_labels)


def _to_numpy(tensor: torch.Tensor, dtype) -> np.ndarray:
    return tensor.detach().cpu().numpy().astype(dtype, copy=False)


def _supervised_quantile_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    benign_scores = scores[labels == 0]
    if benign_scores.size == 0:
        return float(np.quantile(scores, 0.99))
    candidate_quantiles = np.unique(
        np.concatenate(
            [
                np.linspace(0.90, 0.99, 19, dtype=np.float64),
                np.array(
                    [
                        0.9925,
                        0.995,
                        0.996,
                        0.997,
                        0.998,
                        0.9985,
                        0.999,
                        0.99925,
                        0.9995,
                        0.99975,
                        0.9999,
                    ]
                ),
            ]
        )
    )
    thresholds = np.unique(np.quantile(benign_scores, candidate_quantiles))
    best_threshold = float(thresholds[0])
    best_mcc = -float("inf")
    for threshold in thresholds:
        predictions = (scores > threshold).astype(np.int32, copy=False)
        mcc = matthews_corrcoef(labels, predictions)
        if mcc > best_mcc:
            best_mcc = mcc
            best_threshold = float(threshold)
    return best_threshold


def find_mcc_threshold(scores: torch.Tensor, labels: torch.Tensor) -> float:
    score_values = _to_numpy(scores.float(), np.float64)
    label_values = _to_numpy(labels.long(), np.int64)
    if score_values.size == 0:
        raise ValueError("Cannot calibrate a threshold from empty scores.")
    if np.unique(label_values).size < 2:
        return float(np.quantile(score_values, 0.99))
    return _supervised_quantile_threshold(score_values, label_values)


def calibrate_pre_shift_threshold(
    train_scores: torch.Tensor,
    train_labels: torch.Tensor,
    val_scores: torch.Tensor,
    val_labels: torch.Tensor,
) -> tuple[float, float | None, float]:
    """Choose by validation MCC, then transfer the benign percentile to train+val."""
    validation_threshold = find_mcc_threshold(val_scores, val_labels)
    val_scores_np = _to_numpy(val_scores.float(), np.float64)
    val_labels_np = _to_numpy(val_labels.long(), np.int64)
    val_benign = val_scores_np[val_labels_np == 0]
    if val_benign.size == 0:
        return validation_threshold, None, validation_threshold

    benign_quantile = float(np.mean(val_benign <= validation_threshold))
    train_scores_np = _to_numpy(train_scores.float(), np.float64)
    train_labels_np = _to_numpy(train_labels.long(), np.int64)
    train_benign = train_scores_np[train_labels_np == 0]
    pre_shift_benign = (
        np.concatenate([train_benign, val_benign]) if train_benign.size else val_benign
    )
    deployed_threshold = float(np.quantile(pre_shift_benign, benign_quantile))
    return deployed_threshold, benign_quantile, validation_threshold


def evaluate_scores(
    scores: torch.Tensor,
    labels: torch.Tensor,
    threshold: float,
) -> ScoreMetrics:
    labels_np = labels.detach().cpu().long().numpy()
    scores_np = scores.detach().cpu().float().numpy()
    predictions = (scores_np > threshold).astype(int)
    pr_auc = (
        float(average_precision_score(labels_np, scores_np))
        if len(np.unique(labels_np)) >= 2
        else float("nan")
    )
    return {
        "mcc": float(matthews_corrcoef(labels_np, predictions)),
        "macro_f1": float(
            f1_score(labels_np, predictions, average="macro", zero_division=0)
        ),
        "pr_auc": pr_auc,
        "threshold": float(threshold),
    }


def score_quantile(scores: torch.Tensor, quantile: float) -> float:
    if scores.numel() == 0:
        return float("nan")
    return float(torch.quantile(scores.float(), quantile).item())


def refresh_threshold(
    trusted_scores: torch.Tensor,
    threshold_quantile_ref: float | None,
    fallback_threshold: float,
) -> float:
    """Transfer the reference benign percentile to unlabeled target scores."""
    if trusted_scores.numel() == 0 or threshold_quantile_ref is None:
        return float(fallback_threshold)
    quantile = float(np.clip(threshold_quantile_ref, 0.0, 1.0))
    return score_quantile(trusted_scores, quantile)
