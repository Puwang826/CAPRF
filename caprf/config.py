"""CAPRF model settings and JSON configuration loader."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

MAX_FEATURE_DIM = 24


@dataclass
class Config:
    """Training settings for parcel images, POIs and numeric features."""

    # Resolve paths relative to the JSON file so the checkout can move.
    train_jsonl: str = "train.jsonl"
    val_jsonl: str = "val.jsonl"
    images_root: str = "."
    label_map_path: str = ""
    out_dir: str = "runs/train"
    resume_path: str = ""

    # Optimization and model selection
    seed: int = 42
    num_workers: int = 0
    batch_size: int = 12
    eval_batch_size: int = 16
    epochs: int = 24
    lr: float = 5e-5
    weight_decay: float = 1e-2
    grad_clip_norm: float = 1.0
    grad_accum: int = 1
    log_every: int = 20
    eval_every: int = 1
    amp: bool = True

    lambda_attn_div: float = 1e-2

    # The query diversity term complements the classification loss.
    # Classification loss: balanced_softmax, weighted_cross_entropy, or cross_entropy.
    loss_mode: str = "balanced_softmax"

    # Only used when loss_mode is weighted_cross_entropy.
    class_weight_mode: str = "sqrt_bucket"
    class_weight_min: float = 1.0
    class_weight_max: float = 2.0

    # Embedding widths for POIs, numeric features and imagery.
    de: int = 256
    d_stm: int = 128
    dv: int = 256

    # Input layer width. The dataset determines which features occupy these columns.
    stm_dim: int = MAX_FEATURE_DIM
    max_poi_items: int = 256
    max_poi_token_len: int = 32
    freeze_bert: bool = True
    freeze_siglip: bool = True

    # Parcel-specific conditional queries and shared global queries
    d_model: int = 256
    ctx_dim: int = 256
    use_conditional_queries: bool = True
    use_global_queries: bool = True
    num_cond_queries: int = 4
    num_global_queries: int = 4

    # Cross-attention over POI categories
    poi_latent_layers: int = 2
    poi_num_heads: int = 4
    poi_dropout: float = 0.1

    # Transformer fusion and classification
    fusion_num_layers: int = 2
    fusion_num_heads: int = 4
    fusion_dropout: float = 0.1

    # Multi-view image encoding
    image_size: int = 384
    tile_size: int = 384
    tile_overlap: int = 0
    max_tiles: int = 16
    use_tiles: bool = True
    tile_include_global: bool = True
    vision_perceiver: bool = True
    perceiver_num_latents: int = 8
    perceiver_num_layers: int = 1
    perceiver_num_heads: int = 8
    perceiver_dropout: float = 0.0

    # Low-rank adapters
    lora_bert: bool = True
    lora_siglip: bool = False
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_bert: tuple[str, ...] = ()
    lora_target_siglip: tuple[str, ...] = ()
    lora_lr: float = 1e-4
    lora_weight_decay: float = 0.0

    # Pretrained encoders
    bert_name: str = "pretrained/bert-base-chinese"
    siglip_name: str = "pretrained/siglip-so400m-patch14-384"
    hf_offline: bool = True
    hf_local_files_only: bool = True

    # Optional experiment tracking
    swan_project: str = "CAPRF"
    swan_experiment: str = "parcel-classification"
    swanlab_mode: str = "disabled"


PATH_FIELDS = {
    "train_jsonl",
    "val_jsonl",
    "images_root",
    "label_map_path",
    "out_dir",
    "resume_path",
}


def load_config(path: str | Path) -> Config:
    """Resolve local inputs once and leave remote model identifiers intact."""
    config_path = Path(path).resolve()
    data = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Configuration must be a JSON object")
    allowed = {field.name for field in fields(Config)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    cfg = Config(**data)
    if type(cfg.stm_dim) is not int or not 1 <= cfg.stm_dim <= MAX_FEATURE_DIM:
        raise ValueError(f"stm_dim must be an integer from 1 to {MAX_FEATURE_DIM}")
    for key in PATH_FIELDS:
        value = getattr(cfg, key)
        if not value:
            continue
        candidate = Path(value)
        if not candidate.is_absolute():
            setattr(cfg, key, str((config_path.parent / candidate).resolve()))
    for key in ("bert_name", "siglip_name"):
        value = getattr(cfg, key)
        candidate = Path(value)
        local = config_path.parent / candidate
        if (
            candidate.is_absolute()
            or value.startswith((".", "pretrained/", "pretrained\\"))
            or local.exists()
        ):
            setattr(
                cfg, key, str(local.resolve()) if not candidate.is_absolute() else str(candidate)
            )
    return cfg
