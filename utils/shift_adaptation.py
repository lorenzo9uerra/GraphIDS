"""Fixed-budget encoder adaptation for trusted post-shift samples."""

from dataclasses import dataclass
from typing import TypedDict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.dataloaders import SequentialDataset, collate_fn
from utils.shift_scores import make_shift_loader


class AdaptationReport(TypedDict):
    adapted_samples: int
    optimizer_steps: int
    trainable_parameter_count: int
    trainable_tensor_count: int


@dataclass
class _TrainingState:
    model_training: bool
    encoder_training: bool
    transformer_training: bool
    requires_grad: list[tuple[torch.nn.Parameter, bool]]


def empty_adaptation_report() -> AdaptationReport:
    return {
        "adapted_samples": 0,
        "optimizer_steps": 0,
        "trainable_parameter_count": 0,
        "trainable_tensor_count": 0,
    }


def _enable_graph_encoder_only(model) -> _TrainingState:
    state = _TrainingState(
        model_training=model.training,
        encoder_training=model.encoder.training,
        transformer_training=model.transformer.training,
        requires_grad=[
            (parameter, parameter.requires_grad) for parameter in model.parameters()
        ],
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(True)
    return state


def _restore_training_state(model, state: _TrainingState) -> None:
    for parameter, requires_grad in state.requires_grad:
        parameter.requires_grad_(requires_grad)
    model.train(state.model_training)
    model.encoder.train(state.encoder_training)
    model.transformer.train(state.transformer_training)


def limit_update_samples(indices: torch.Tensor, max_count: int) -> torch.Tensor:
    """Keep a deterministic, evenly spaced subset of the chronological pool."""
    selected = torch.unique(indices.detach().cpu().long(), sorted=True)
    if max_count <= 0 or selected.numel() <= max_count:
        return selected
    positions = torch.linspace(
        0,
        selected.numel() - 1,
        steps=max_count,
        dtype=torch.float64,
    ).round()
    return selected[torch.unique(positions.long(), sorted=True)]


def _adaptation_step(model, batch, config, device) -> torch.Tensor | None:
    batch.batch_edge_couples = batch.edge_label_index.t()
    batch = batch.to(device)
    embeddings = model.encoder(
        batch.edge_index,
        batch.edge_attr,
        batch.batch_edge_couples,
        batch.num_nodes,
    )
    sequence_loader = DataLoader(
        SequentialDataset(
            embeddings,
            window=config.window_size,
            step=max(1, int(config.window_size * config.step_percent)),
            device=device,
        ),
        batch_size=config.ae_batch_size,
        collate_fn=collate_fn,
    )
    criterion = nn.MSELoss(reduction="none")
    accumulated_loss = torch.tensor(0.0, device=device)
    sequence_count = 0
    for sequence, mask in sequence_loader:
        reconstruction = model.transformer(sequence, mask)
        # Both reconstruction and target remain connected to the encoder.
        loss = criterion(reconstruction, sequence)
        accumulated_loss += torch.sum(loss * mask) / torch.clamp(torch.sum(mask), min=1)
        sequence_count += 1
    if sequence_count == 0:
        return None
    return accumulated_loss / sequence_count


def finetune_graph_encoder(
    model,
    graph,
    selected_indices: torch.Tensor,
    config,
    device,
) -> AdaptationReport:
    """Update E-GraphSAGE on selected flows within the full post-shift graph.

    Neighbor context can include unselected flows. Labels are unused, and the
    Transformer stays frozen while its input gradients update the encoder.
    The caller caps the pool once so training and threshold refresh share it.
    """
    if selected_indices.numel() < int(config.shift_adaptation_min_samples):
        return empty_adaptation_report()

    max_steps = max(0, int(config.shift_adaptation_max_steps))
    if max_steps == 0:
        return empty_adaptation_report()

    previous_state = _enable_graph_encoder_only(model)
    trainable_parameters = list(model.encoder.parameters())
    optimizer_steps = 0

    try:
        optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=float(config.shift_adaptation_learning_rate),
            weight_decay=float(config.shift_adaptation_weight_decay),
        )
        optimizer.zero_grad(set_to_none=True)
        model.train()
        # Disable Transformer dropout without disabling gradients through it.
        model.transformer.eval()
        while optimizer_steps < max_steps:
            steps_before_pass = optimizer_steps
            loader = make_shift_loader(
                graph,
                config,
                device,
                edge_indices=selected_indices,
            )
            for batch in loader:
                loss = _adaptation_step(model, batch, config, device)
                if loss is None:
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters,
                    float(config.shift_adaptation_grad_clip),
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
                if optimizer_steps >= max_steps:
                    break
            if optimizer_steps == steps_before_pass:
                break
    finally:
        _restore_training_state(model, previous_state)

    return {
        "adapted_samples": int(selected_indices.numel()),
        "optimizer_steps": optimizer_steps,
        "trainable_parameter_count": int(
            sum(parameter.numel() for parameter in trainable_parameters)
        ),
        "trainable_tensor_count": len(trainable_parameters),
    }
