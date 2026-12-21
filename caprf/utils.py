"""Shared utilities for reproducible training and parcel metadata."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_image_path(images_root: str | Path, image_path: str) -> str:
    raw = image_path.strip().replace("\\", "/")
    if not raw:
        raise ValueError("image_path is empty")
    absolute = Path(raw)
    if absolute.is_absolute():
        return str(absolute)

    relative = raw
    for prefix in ("data/images/", "data/image/", "images/", "image/"):
        if relative.startswith(prefix):
            relative = relative[len(prefix) :]
            break
    candidates = [Path(images_root) / name for name in dict.fromkeys((relative, raw))]
    return str(next((candidate for candidate in candidates if candidate.is_file()), candidates[0]))


def parse_poi(poi_str: str) -> tuple[list[str], list[int]]:
    """Keep the input order and split only the last hyphen in a category-count pair."""
    poi_str = (poi_str or "").strip()
    if not poi_str:
        return [], []

    items = [x.strip() for x in poi_str.split(";") if x.strip()]
    texts, counts = [], []

    for it in items:
        if "-" not in it:
            texts.append(it)
            counts.append(1)
            continue

        name, cnt = it.rsplit("-", 1)
        name = name.strip()
        try:
            c = int(cnt.strip())
        except ValueError:
            c = 1

        texts.append(name)
        counts.append(c)

    return texts, counts


def build_label_map(train_jsonl: str, val_jsonl: str, out_path: str) -> dict[str, dict]:
    # Both splits must use the same deterministic mapping from names to class IDs.
    labels = set()
    for jp in [train_jsonl, val_jsonl]:
        with open(jp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                lab = (obj.get("label") or "").strip()
                if lab:
                    labels.add(lab)

    labels = sorted(labels)
    label2id = {lab: i for i, lab in enumerate(labels)}
    id2label = {str(i): lab for lab, i in label2id.items()}

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump({"label2id": label2id, "id2label": id2label}, f, ensure_ascii=False, indent=2)

    return {"label2id": label2id, "id2label": id2label}


def load_label_map(path: str) -> dict[str, dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
