from __future__ import annotations

import torch
import torch.nn.functional as F

SUPPORTED_LOSS_MODES = {"balanced_softmax", "weighted_cross_entropy", "cross_entropy"}


def classification_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    loss_mode: str,
    class_counts: torch.Tensor | None = None,
    class_weights: torch.Tensor | None = None,
    training: bool = True,
) -> torch.Tensor:
    """Compute the configured classification loss without altering inference logits."""
    if loss_mode not in SUPPORTED_LOSS_MODES:
        raise ValueError(
            f"Unknown loss_mode {loss_mode!r}; expected one of {sorted(SUPPORTED_LOSS_MODES)}."
        )

    if not training:
        return F.cross_entropy(logits, labels)

    if loss_mode == "balanced_softmax":
        if class_counts is None:
            raise ValueError("class_counts are required for balanced_softmax.")
        if class_counts.numel() != logits.shape[-1]:
            raise ValueError(
                f"class_counts has {class_counts.numel()} entries, but logits has {logits.shape[-1]} classes."
            )
        if (class_counts <= 0).any():
            missing = torch.nonzero(class_counts <= 0, as_tuple=False).flatten().tolist()
            raise ValueError(
                f"Balanced Softmax requires positive training counts for every class; missing={missing}."
            )
        # Adding log(n_c) to class c implements the training prior in Balanced Softmax.
        # Keep the raw logits intact for validation and checkpoint selection.
        adjusted_logits = logits + torch.log(
            class_counts.to(device=logits.device, dtype=logits.dtype)
        ).unsqueeze(0)
        return F.cross_entropy(adjusted_logits, labels)

    if loss_mode == "weighted_cross_entropy":
        if class_weights is None:
            raise ValueError("class_weights are required for weighted_cross_entropy.")
        return F.cross_entropy(logits, labels, weight=class_weights)

    if loss_mode == "cross_entropy":
        return F.cross_entropy(logits, labels)

    raise AssertionError(f"Unhandled loss_mode: {loss_mode}")
