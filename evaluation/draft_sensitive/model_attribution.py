"""Feature attribution for trained Whisper Leak classifiers.

Computes per-position importance using:
  1. Attention weights from the trained LSTM
  2. Gradient saliency (|d output / d input|)
  3. Perturbation importance (output change when zeroing a position)

Supports cross-referencing with Qwen draft-probability scores.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model_and_norm(model_path: str, norm_path: str):
    """Load a trained AttentionBiLSTM model and its normalization params."""
    from core.classifiers.attention_bi_lstm_classifier import AttentionBiLSTMClassifier

    with open(norm_path) as f:
        norm_data = json.load(f)

    norm_params = norm_data["normalization_params"]
    args = norm_data.get("args", {})

    model = AttentionBiLSTMClassifier(
        norm=norm_params,
        hidden_size=args.get("hidden_size", 128),
        num_layers=args.get("num_layers", 2),
        dropout_rate=args.get("dropout_rate", 0.3),
        embedding_dim=args.get("embedding_dim", 32),
        fc_dims=args.get("fc_dims", [128, 64]),
        bidirectional=args.get("bidirectional", True),
        attention_dim=args.get("attention_dim", 128),
    )

    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt)
    model.eval()
    model.to(_resolve_device())

    return model, norm_data


def _normalize_value(value: float, value_map: Dict[str, float]) -> float:
    key = str(float(value))
    if key in value_map:
        return value_map[key]
    keys = sorted(float(k) for k in value_map)
    if value <= keys[0]:
        return value_map[str(keys[0])]
    if value >= keys[-1]:
        return value_map[str(keys[-1])]
    for i in range(len(keys) - 1):
        if keys[i] <= value <= keys[i + 1]:
            low_key = str(keys[i])
            high_key = str(keys[i + 1])
            t = (value - keys[i]) / (keys[i + 1] - keys[i])
            return value_map[low_key] * (1 - t) + value_map[high_key] * t
    return 0.0


def make_input_tensor(
    time_diffs: Sequence[float],
    data_lengths: Sequence[float],
    norm_data: dict,
) -> torch.Tensor:
    """Normalize time_diffs and data_lengths and produce (1, 2, max_len) tensor."""
    norm_params = norm_data["normalization_params"]
    max_len = norm_params["max_len"]
    time_map = norm_params["time_value_map"]
    size_map = norm_params["size_value_map"]

    seq_len = min(len(time_diffs), len(data_lengths), max_len)
    time_norm = [_normalize_value(float(time_diffs[i]), time_map) for i in range(seq_len)]
    size_norm = [_normalize_value(float(data_lengths[i]), size_map) for i in range(seq_len)]

    time_padded = time_norm + [0.0] * (max_len - seq_len)
    size_padded = size_norm + [0.0] * (max_len - seq_len)

    tensor = torch.tensor(
        [[time_padded], [size_padded]],
        dtype=torch.float32,
        device=_resolve_device(),
    ).permute(1, 0, 2)

    return tensor, seq_len


class AttributionResult:
    def __init__(
        self,
        position_importance_time: np.ndarray,
        position_importance_size: np.ndarray,
        attention_weights: Optional[np.ndarray] = None,
        gradient_saliency: Optional[np.ndarray] = None,
        perturbation_importance: Optional[np.ndarray] = None,
    ):
        self.position_importance_time = position_importance_time
        self.position_importance_size = position_importance_size
        self.attention_weights = attention_weights
        self.gradient_saliency = gradient_saliency
        self.perturbation_importance = perturbation_importance


def compute_attribution(
    model,
    norm_data: dict,
    time_diffs: Sequence[float],
    data_lengths: Sequence[float],
    methods: Sequence[str] = ("attention", "gradient", "perturbation"),
) -> AttributionResult:
    """Compute per-position importance for a single input sequence.

    Args:
        model: Trained AttentionBiLSTMClassifier
        norm_data: Loaded normalization params dict
        time_diffs, data_lengths: Raw input sequences
        methods: Which attribution methods to use

    Returns:
        AttributionResult with per-position importance arrays
    """
    max_len = norm_data["normalization_params"]["max_len"]
    input_tensor, seq_len = make_input_tensor(time_diffs, data_lengths, norm_data)
    input_tensor.requires_grad_(True)
    device = _resolve_device()

    attn_weights = None
    grad_saliency = None
    perturb_importance = None

    # --- Attention weights ---
    if "attention" in methods:
        with torch.no_grad():
            _forward_with_attention(model, input_tensor, seq_len)
            attn_weights = model._last_attention.squeeze().cpu().numpy()
            if attn_weights.ndim == 2:
                attn_weights = attn_weights[:, 0]

    # --- Gradient saliency ---
    if "gradient" in methods:
        input_tensor.grad = None
        with torch.backends.cudnn.flags(enabled=False):
            output = model(input_tensor)
            output.backward()
        grad = input_tensor.grad.detach().cpu().numpy()
        grad_saliency_t = np.abs(grad[0, 0, :])
        grad_saliency_s = np.abs(grad[0, 1, :])
        grad_saliency = grad_saliency_t + grad_saliency_s

    # --- Perturbation importance ---
    if "perturbation" in methods:
        with torch.no_grad():
            base_output = model(input_tensor).item()
        perturb_importance = np.zeros(max_len)
        for pos in range(seq_len):
            perturbed = input_tensor.clone()
            perturbed[0, 0, pos] = 0.0
            perturbed[0, 1, pos] = 0.0
            with torch.no_grad():
                perturbed_output = model(perturbed).item()
            perturb_importance[pos] = abs(base_output - perturbed_output)

    # --- Combined position importance ---
    pos_imp_time = np.zeros(max_len)
    pos_imp_size = np.zeros(max_len)

    if attn_weights is not None:
        pos_imp_time += attn_weights / max(attn_weights.sum(), 1e-8)
        pos_imp_size += attn_weights / max(attn_weights.sum(), 1e-8)

    if grad_saliency is not None:
        pos_imp_time += grad_saliency_t / max(grad_saliency_t.sum(), 1e-8)
        pos_imp_size += grad_saliency_s / max(grad_saliency_s.sum(), 1e-8)

    if perturb_importance is not None:
        pos_imp_time += perturb_importance / max(perturb_importance.sum(), 1e-8)
        pos_imp_size += perturb_importance / max(perturb_importance.sum(), 1e-8)

    return AttributionResult(
        position_importance_time=pos_imp_time,
        position_importance_size=pos_imp_size,
        attention_weights=attn_weights,
        gradient_saliency=grad_saliency,
        perturbation_importance=perturb_importance,
    )


def _forward_with_attention(model, input_tensor, seq_len):
    """Forward pass that stores attention weights on model._last_attention."""
    batch_size = input_tensor.size(0)
    mask = (input_tensor.sum(dim=1) != 0).float()

    result = []
    for i, embedding in enumerate(model.input_embeddings):
        result.append(embedding(input_tensor[:, i, :].unsqueeze(2)))
    embedded = torch.cat(result, dim=2)

    packed_embedded = torch.nn.utils.rnn.pack_padded_sequence(
        embedded,
        lengths=mask.sum(dim=1).cpu().int(),
        batch_first=True,
        enforce_sorted=False,
    )
    packed_output, _ = model.lstm(packed_embedded)
    lstm_output, _ = torch.nn.utils.rnn.pad_packed_sequence(
        packed_output,
        batch_first=True,
        total_length=model.max_len,
    )

    attn_scores = model.attention(lstm_output)
    if mask is not None:
        attn_scores = attn_scores.masked_fill(
            mask.unsqueeze(2) == 0, float("-inf")
        )
    attention_weights = torch.softmax(attn_scores, dim=1)
    model._last_attention = attention_weights
    context_vector = torch.sum(attention_weights * lstm_output, dim=1)
    output = model.fc_layers(context_vector)
    return output


def aggregate_attributions(
    model,
    norm_data: dict,
    samples: List[Tuple[List[float], List[float]]],
) -> AttributionResult:
    """Aggregate attribution across multiple input samples."""
    max_len = norm_data["normalization_params"]["max_len"]
    agg_time = np.zeros(max_len)
    agg_size = np.zeros(max_len)
    agg_attn = np.zeros(max_len)
    agg_grad = np.zeros(max_len)
    agg_pert = np.zeros(max_len)

    n = len(samples)
    for time_diffs, data_lengths in samples:
        result = compute_attribution(model, norm_data, time_diffs, data_lengths)
        agg_time += result.position_importance_time
        agg_size += result.position_importance_size
        if result.attention_weights is not None:
            agg_attn += result.attention_weights / max(result.attention_weights.sum(), 1e-8)
        if result.gradient_saliency is not None:
            agg_grad += result.gradient_saliency / max(result.gradient_saliency.sum(), 1e-8)
        if result.perturbation_importance is not None:
            agg_pert += result.perturbation_importance / max(result.perturbation_importance.sum(), 1e-8)

    return AttributionResult(
        position_importance_time=agg_time / n,
        position_importance_size=agg_size / n,
        attention_weights=agg_attn / n if agg_attn.sum() > 0 else None,
        gradient_saliency=agg_grad / n if agg_grad.sum() > 0 else None,
        perturbation_importance=agg_pert / n if agg_pert.sum() > 0 else None,
    )


def top_k_positions(importance: np.ndarray, k: int = 20) -> List[Tuple[int, float]]:
    """Return the top-k positions and their importance scores."""
    indices = np.argsort(importance)[::-1][:k]
    return [(int(i), float(importance[i])) for i in indices]


def summarize_attribution(result: AttributionResult, seq_len: int) -> str:
    """Produce a human-readable summary of attribution results."""
    lines = ["=== Position Importance Report ===", ""]

    top_time = top_k_positions(result.position_importance_time[:seq_len], 10)
    top_size = top_k_positions(result.position_importance_size[:seq_len], 10)

    lines.append("Top-10 positions by TIME feature importance:")
    for pos, score in top_time:
        lines.append(f"  pos={pos:4d}  score={score:.6f}")
    lines.append("")
    lines.append("Top-10 positions by SIZE feature importance:")
    for pos, score in top_size:
        lines.append(f"  pos={pos:4d}  score={score:.6f}")

    return "\n".join(lines)
