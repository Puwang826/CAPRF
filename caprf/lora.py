"""Configure low-rank adaptation for CAPRF encoders."""

from typing import Any

import torch

from caprf.config import Config


def _resolve_lora_targets(
    module: torch.nn.Module,
    preferred: tuple[str, ...],
    candidates: list[tuple[str, ...]],
) -> tuple[str, ...]:
    if preferred:
        return preferred
    names = {name.split(".")[-1] for name, _ in module.named_modules() if name}
    for candidate in candidates:
        if any(target in names for target in candidate):
            return candidate
    return ()


def maybe_apply_lora(cfg: Config, model: torch.nn.Module) -> None:
    """Attach adapters before the optimizer collects trainable parameters."""
    if not (cfg.lora_bert or cfg.lora_siglip):
        return

    try:
        from peft import LoraConfig, get_peft_model
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("LoRA enabled but peft is not installed.") from exc

    if cfg.lora_bert:
        bert = model.poi_encoder.bert
        targets = _resolve_lora_targets(
            bert,
            cfg.lora_target_bert,
            candidates=[
                ("query", "key", "value"),
                ("q_proj", "k_proj", "v_proj"),
                ("qkv",),
            ],
        )
        if not targets:
            raise RuntimeError("No matching LoRA target modules found for BERT.")
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=list(targets),
            bias="none",
            task_type="FEATURE_EXTRACTION",
        )
        model.poi_encoder.bert = get_peft_model(bert, lora_cfg)
        # The frozen backbone still needs a gradient path to its LoRA adapters.
        model.poi_encoder.enable_grad()

    if cfg.lora_siglip:
        vision = model.img_encoder.vision
        targets = _resolve_lora_targets(
            vision,
            cfg.lora_target_siglip,
            candidates=[
                ("qkv",),
                ("q_proj", "k_proj", "v_proj"),
                ("query", "key", "value"),
            ],
        )
        if not targets:
            raise RuntimeError("No matching LoRA target modules found for SigLIP.")
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=list(targets),
            bias="none",
            task_type="FEATURE_EXTRACTION",
        )
        peft_vision = get_peft_model(vision, lora_cfg)
        base_forward = peft_vision.base_model.forward

        def _strip_forward(*args: Any, **kwargs: Any):
            # PEFT's feature-extraction wrapper also passes text-only arguments.
            for key in (
                "input_ids",
                "attention_mask",
                "inputs_embeds",
                "token_type_ids",
                "position_ids",
            ):
                kwargs.pop(key, None)
            return base_forward(*args, **kwargs)

        peft_vision.base_model.forward = _strip_forward
        model.img_encoder.vision = peft_vision
        model.img_encoder.enable_grad()
