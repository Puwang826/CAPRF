"""Train CAPRF and select the checkpoint with the highest validation accuracy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

try:
    import swanlab
except ImportError:
    swanlab = None

from caprf.collate import ParcelCollator
from caprf.config import Config, load_config
from caprf.dataset import ParcelDataset
from caprf.lora import maybe_apply_lora
from caprf.model import CAPRF
from caprf.utils import build_label_map, load_label_map, set_seed

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    tqdm = None


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_param_groups(cfg: Config, model: torch.nn.Module) -> list[dict[str, Any]]:
    # Adapter parameters use a separate learning rate and weight decay.
    lora_params: list[torch.nn.Parameter] = []
    base_params: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in name:
            lora_params.append(p)
        else:
            base_params.append(p)

    if not lora_params:
        return [{"params": base_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay}]

    return [
        {"params": base_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
        {"params": lora_params, "lr": cfg.lora_lr, "weight_decay": cfg.lora_weight_decay},
    ]


def _bucket_class_weights(raw_weights: torch.Tensor) -> torch.Tensor:
    weights = torch.ones_like(raw_weights)
    weights = torch.where(
        raw_weights >= 1.25, raw_weights.new_full(raw_weights.shape, 1.5), weights
    )
    weights = torch.where(
        raw_weights >= 1.75, raw_weights.new_full(raw_weights.shape, 2.0), weights
    )
    weights = torch.where(
        raw_weights >= 2.25, raw_weights.new_full(raw_weights.shape, 2.5), weights
    )
    weights = torch.where(
        raw_weights >= 2.75, raw_weights.new_full(raw_weights.shape, 3.0), weights
    )
    return weights


def _build_class_weights(
    cfg: Config,
    train_ds: ParcelDataset,
    num_classes: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    # Only training labels determine class priors, even when splits share a label map.
    counts = torch.zeros(num_classes, dtype=torch.float32)
    for obj in train_ds.records:
        label = (obj.get("label") or "").strip()
        label_id = train_ds.label2id[label]
        counts[label_id] += 1

    loss_mode = cfg.loss_mode
    if loss_mode != "weighted_cross_entropy":
        return None, counts

    mode = cfg.class_weight_mode
    if mode != "sqrt_bucket":
        raise ValueError(f"Unknown class_weight_mode: {mode}")

    safe_counts = counts.clamp(min=1.0)
    raw_weights = torch.sqrt(safe_counts.max() / safe_counts)
    raw_weights = raw_weights.clamp(
        min=float(cfg.class_weight_min),
        max=float(cfg.class_weight_max),
    )
    weights = _bucket_class_weights(raw_weights)
    weights = weights.clamp(
        min=float(cfg.class_weight_min),
        max=float(cfg.class_weight_max),
    )
    return weights, counts


def ddp_is_on() -> bool:
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ


def get_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def get_world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def is_rank0() -> bool:
    return get_rank() == 0


def init_distributed() -> None:
    if not ddp_is_on():
        return

    backend = "nccl" if (torch.cuda.is_available() and os.name != "nt") else "gloo"
    dist.init_process_group(backend=backend, init_method="env://")


def cleanup_distributed() -> None:
    if ddp_is_on() and dist.is_initialized():
        dist.destroy_process_group()


def ddp_allreduce_sum(x: torch.Tensor) -> torch.Tensor:
    if ddp_is_on() and dist.is_initialized():
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
    return x


@torch.no_grad()
def accuracy_top1(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    pred = logits.argmax(dim=-1)
    return (pred == labels).float().mean()


@torch.no_grad()
def validate(
    model: torch.nn.Module, val_loader: DataLoader, device: torch.device
) -> dict[str, float]:
    # Validation shards can have different lengths. Bypass DDP forward hooks so
    # workers synchronize only when reducing the final sample counts and scores.
    if isinstance(model, DDP):
        model = model.module
    model.eval()
    loss_sum = torch.zeros(1, device=device)
    acc_sum = torch.zeros(1, device=device)
    n_sum = torch.zeros(1, device=device)

    val_iter = val_loader
    if is_rank0() and tqdm is not None:
        val_iter = tqdm(val_loader, desc="Val", leave=False, dynamic_ncols=True)

    for batch in val_iter:
        batch = move_batch_to_device(batch, device)
        out = model(batch)
        bsz = batch["labels"].shape[0]
        loss_sum += out.loss_cls * bsz
        acc_sum += accuracy_top1(out.logits.detach(), batch["labels"]) * bsz
        n_sum += bsz

    ddp_allreduce_sum(loss_sum)
    ddp_allreduce_sum(acc_sum)
    ddp_allreduce_sum(n_sum)

    loss = (loss_sum / n_sum.clamp(min=1)).item()
    acc = (acc_sum / n_sum.clamp(min=1)).item()
    return {"val/loss": loss, "val/acc": acc}


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    for k in ["images", "stm", "labels", "poi_counts", "poi_mask", "tile_mask"]:
        if k in batch:
            batch[k] = batch[k].to(device, non_blocking=True)
    return batch


def save_ckpt(
    ckpt_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    epoch: int,
    global_step: int,
    best_val_acc: float,
    cfg: Config,
):
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    state_dict = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
    # Keep the two STM dimensions readable by the separate inference loader.
    checkpoint_cfg = {**asdict(cfg), "pop_len": cfg.stm_dim, "dp": cfg.d_stm}
    obj = {
        "model": state_dict,
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "global_step": global_step,
        "best_val_acc": best_val_acc,
        "cfg": checkpoint_cfg,
    }
    torch.save(obj, ckpt_path)


def load_ckpt(
    ckpt_path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    map_location: str = "cpu",
):
    ckpt = torch.load(str(ckpt_path), map_location=map_location, weights_only=True)
    state_dict = ckpt["model"]
    if isinstance(model, DDP):
        model.module.load_state_dict(state_dict, strict=True)
    else:
        model.load_state_dict(state_dict, strict=True)
    optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt.get("epoch", 0), ckpt.get("global_step", 0), ckpt.get("best_val_acc", 0.0)


def run(cfg: Config) -> None:
    for input_path in (cfg.train_jsonl, cfg.val_jsonl):
        if not Path(input_path).is_file():
            raise FileNotFoundError(f"Dataset not found: {input_path}")
    if not Path(cfg.images_root).is_dir():
        raise FileNotFoundError(f"Images directory not found: {cfg.images_root}")
    if cfg.epochs < 1 or cfg.batch_size < 1 or cfg.eval_batch_size < 1 or cfg.num_workers < 0:
        raise ValueError("epochs and batch sizes must be positive; num_workers cannot be negative")

    if cfg.hf_offline:
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
    if cfg.swanlab_mode:
        os.environ["SWANLAB_MODE"] = str(cfg.swanlab_mode)

    seed = cfg.seed
    epochs = cfg.epochs
    batch_size = cfg.batch_size
    eval_batch_size = cfg.eval_batch_size
    num_workers = cfg.num_workers
    lr = cfg.lr
    weight_decay = cfg.weight_decay
    grad_accum = max(1, cfg.grad_accum)
    log_every = max(1, cfg.log_every)
    eval_every = max(1, cfg.eval_every)
    amp = cfg.amp
    grad_clip_norm = cfg.grad_clip_norm

    out_dir = Path(cfg.out_dir)
    if not cfg.label_map_path:
        cfg.label_map_path = str(out_dir / "label_map.json")
    ckpt_dir = out_dir / "checkpoints"
    log_dir = out_dir / "logs"
    if is_rank0():
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "resolved_config.json").write_text(
            json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (out_dir / "run_manifest.json").write_text(
            json.dumps(
                {
                    "python": sys.version.split()[0],
                    "platform": platform.platform(),
                    "torch": torch.__version__,
                    "train_sha256": _sha256(cfg.train_jsonl),
                    "val_sha256": _sha256(cfg.val_jsonl),
                    "seed": cfg.seed,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    init_distributed()
    rank = get_rank()
    local_rank = get_local_rank()
    world_size = get_world_size()
    set_seed(seed + rank)

    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    if is_rank0():
        build_label_map(cfg.train_jsonl, cfg.val_jsonl, cfg.label_map_path)
    if ddp_is_on() and dist.is_initialized():
        dist.barrier()

    lm = load_label_map(cfg.label_map_path)
    num_classes = len(lm["label2id"])

    train_ds = ParcelDataset(
        cfg.train_jsonl, cfg.images_root, cfg.label_map_path, stm_dim=cfg.stm_dim
    )
    val_ds = ParcelDataset(cfg.val_jsonl, cfg.images_root, cfg.label_map_path, stm_dim=cfg.stm_dim)
    class_weights, class_counts = _build_class_weights(cfg, train_ds, num_classes)
    if cfg.loss_mode == "balanced_softmax" and (class_counts <= 0).any():
        missing = [
            lm["id2label"][str(index)]
            for index in torch.nonzero(class_counts <= 0).flatten().tolist()
        ]
        raise ValueError(f"Balanced Softmax requires training samples for every class: {missing}")

    if is_rank0() and class_counts is not None:
        id2label = {int(k): v for k, v in lm["id2label"].items()}
        print(f"[classification loss] mode={cfg.loss_mode}")
        for label_id in range(num_classes):
            weight_text = (
                f", weight={class_weights[label_id].item():.2f}"
                if class_weights is not None
                else ""
            )
            print(
                f"  {label_id:02d} {id2label.get(label_id, str(label_id))}: "
                f"count={int(class_counts[label_id].item())}{weight_text}"
            )

    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True)
        if ddp_is_on()
        else None
    )
    # A strided validation split counts every parcel once, including the final
    # incomplete group when the number of parcels is not divisible by world_size.
    val_sampler = range(rank, len(val_ds), world_size) if ddp_is_on() else None

    collate_fn = ParcelCollator(cfg)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        sampler=val_sampler,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        collate_fn=collate_fn,
    )

    model = CAPRF(
        num_classes=num_classes,
        bert_name=cfg.bert_name,
        siglip_name=cfg.siglip_name,
        stm_dim=cfg.stm_dim,
        de=cfg.de,
        d_stm=cfg.d_stm,
        dv=cfg.dv,
        lambda_attn_div=cfg.lambda_attn_div,
        max_poi_token_len=cfg.max_poi_token_len,
        freeze_bert=cfg.freeze_bert,
        freeze_siglip=cfg.freeze_siglip,
        local_files_only=cfg.hf_local_files_only,
        vision_perceiver=cfg.vision_perceiver,
        perceiver_num_latents=cfg.perceiver_num_latents,
        perceiver_num_layers=cfg.perceiver_num_layers,
        perceiver_num_heads=cfg.perceiver_num_heads,
        perceiver_dropout=cfg.perceiver_dropout,
        d_model=cfg.d_model,
        ctx_dim=cfg.ctx_dim,
        use_conditional_queries=cfg.use_conditional_queries,
        use_global_queries=cfg.use_global_queries,
        num_cond_queries=cfg.num_cond_queries,
        num_global_queries=cfg.num_global_queries,
        poi_latent_layers=cfg.poi_latent_layers,
        poi_num_heads=cfg.poi_num_heads,
        poi_dropout=cfg.poi_dropout,
        fusion_num_layers=cfg.fusion_num_layers,
        fusion_num_heads=cfg.fusion_num_heads,
        fusion_dropout=cfg.fusion_dropout,
        loss_mode=cfg.loss_mode,
        class_counts=class_counts,
        class_weights=class_weights,
    ).to(device)

    maybe_apply_lora(cfg, model)

    if ddp_is_on():
        # A batch without POIs bypasses the text encoder and cross-attention layers.
        model = DDP(
            model,
            device_ids=[local_rank] if torch.cuda.is_available() else None,
            find_unused_parameters=True,
        )

    params = [p for p in model.parameters() if p.requires_grad]
    param_groups = _build_param_groups(cfg, model)
    optimizer = torch.optim.AdamW(param_groups)

    scaler = torch.amp.GradScaler("cuda", enabled=(amp and torch.cuda.is_available()))

    use_swanlab = is_rank0() and swanlab is not None and cfg.swanlab_mode != "disabled"
    if use_swanlab:
        log_dir.mkdir(parents=True, exist_ok=True)
        try:
            swanlab.init(
                project=cfg.swan_project,
                experiment_name=cfg.swan_experiment,
                config={
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "eval_batch_size": eval_batch_size,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "grad_accum": grad_accum,
                    "lambda_attn_div": cfg.lambda_attn_div,
                    "loss_mode": cfg.loss_mode,
                    "class_weight_mode": cfg.class_weight_mode,
                    "class_weight_min": cfg.class_weight_min,
                    "class_weight_max": cfg.class_weight_max,
                    "bert_name": cfg.bert_name,
                    "siglip_name": cfg.siglip_name,
                    "stm_dim": cfg.stm_dim,
                    "d_model": cfg.d_model,
                    "use_conditional_queries": cfg.use_conditional_queries,
                    "use_global_queries": cfg.use_global_queries,
                    "num_cond_queries": cfg.num_cond_queries,
                    "num_global_queries": cfg.num_global_queries,
                    "poi_latent_layers": cfg.poi_latent_layers,
                    "fusion_num_layers": cfg.fusion_num_layers,
                    "image_size": cfg.image_size,
                    "ddp_world_size": world_size,
                    "amp": amp,
                    "offline_hf": cfg.hf_offline,
                    "swanlab_mode": cfg.swanlab_mode,
                },
                logdir=str(log_dir),
            )
        except ImportError as e:
            use_swanlab = False
            print(f"[warn] swanlab disabled: {e}")

    global_step = 0
    start_epoch = 0
    best_val_acc = -1.0
    resume_path = cfg.resume_path
    if resume_path:
        if is_rank0():
            print(f"[resume] loading: {resume_path}")
        start_epoch, global_step, best_val_acc = load_ckpt(
            Path(resume_path), model, optimizer, scaler, map_location="cpu"
        )
        if ddp_is_on() and dist.is_initialized():
            dist.barrier()

    if is_rank0():
        print(
            f"[train] device={device}, world_size={world_size}, amp={scaler.is_enabled()}, "
            f"steps/epoch={len(train_loader)}"
        )

    for epoch in range(start_epoch, epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        model.train()
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        running_items = 0

        train_iter = train_loader
        if is_rank0() and tqdm is not None:
            train_iter = tqdm(
                train_loader,
                total=len(train_loader),
                desc=f"Epoch {epoch + 1}/{epochs}",
                leave=False,
                dynamic_ncols=True,
            )

        for it, batch in enumerate(train_iter):
            batch = move_batch_to_device(batch, device)
            # A partial final window must average only the batches that remain.
            window_size = min(grad_accum, len(train_loader) - (it // grad_accum) * grad_accum)

            with torch.autocast(device_type="cuda", enabled=scaler.is_enabled()):
                out = model(batch)
                loss = out.loss / window_size

            scaler.scale(loss).backward()
            running_loss += out.loss.detach().item()
            running_items += 1

            if (it + 1) % grad_accum == 0 or (it + 1) == len(train_loader):
                if grad_clip_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(params, grad_clip_norm)

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if is_rank0() and tqdm is not None and running_items > 0:
                    base_lr = optimizer.param_groups[0]["lr"]
                    lora_lr = (
                        optimizer.param_groups[1]["lr"] if len(optimizer.param_groups) > 1 else None
                    )
                    lr_str = f"{base_lr:.2e}" if lora_lr is None else f"{base_lr:.2e}/{lora_lr:.2e}"
                    train_iter.set_postfix(
                        loss=f"{running_loss / running_items:.4f}",
                        lr=lr_str,
                        step=global_step,
                    )

                if use_swanlab and (global_step % log_every == 0):
                    swanlab.log(
                        {
                            "train/loss": out.loss.detach().item(),
                            "train/loss_cls": out.loss_cls.detach().item(),
                            "train/loss_attn_div": out.loss_attn_div.detach().item(),
                            "train/lr_base": optimizer.param_groups[0]["lr"],
                            **(
                                {"train/lr_lora": optimizer.param_groups[1]["lr"]}
                                if len(optimizer.param_groups) > 1
                                else {}
                            ),
                        },
                        step=global_step,
                    )

        if is_rank0():
            dt = time.time() - t0
            mean_loss = running_loss / max(1, running_items)
            print(
                f"[epoch {epoch + 1}] time={dt:.1f}s mean_loss={mean_loss:.4f} global_step={global_step}"
            )

        # Select the best checkpoint by overall accuracy on the validation split.
        if (epoch + 1) % eval_every == 0:
            metrics = validate(model, val_loader, device)
            if is_rank0():
                if use_swanlab:
                    swanlab.log(metrics, step=global_step)
                print(
                    f"[val] epoch={epoch + 1} loss={metrics['val/loss']:.4f} acc={metrics['val/acc']:.4f}"
                )
                with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(
                        json.dumps({"epoch": epoch + 1, "global_step": global_step, **metrics})
                        + "\n"
                    )
                if metrics["val/acc"] > best_val_acc:
                    best_val_acc = metrics["val/acc"]
                    save_ckpt(
                        ckpt_dir / "best.pt",
                        model=model,
                        optimizer=optimizer,
                        scaler=scaler,
                        epoch=epoch + 1,
                        global_step=global_step,
                        best_val_acc=best_val_acc,
                        cfg=cfg,
                    )

        if is_rank0():
            save_ckpt(
                ckpt_dir / "last.pt",
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch + 1,
                global_step=global_step,
                best_val_acc=best_val_acc,
                cfg=cfg,
            )

        if ddp_is_on() and dist.is_initialized():
            dist.barrier()

    if is_rank0():
        print(f"[done] best_val_acc={best_val_acc:.4f}")
    cleanup_distributed()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the CAPRF model from a JSON configuration.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, help="Override the output directory")
    parser.add_argument("--resume", type=Path, help="Resume from a training checkpoint")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.out_dir is not None:
        cfg.out_dir = str(args.out_dir.resolve())
    if args.resume is not None:
        cfg.resume_path = str(args.resume.resolve())
    run(cfg)


if __name__ == "__main__":
    main()
