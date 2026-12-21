"""Load images, POI counts and numeric features for labeled parcels."""

import json
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import Dataset

from caprf.config import MAX_FEATURE_DIM
from caprf.sample import Sample
from caprf.utils import load_label_map, parse_poi, resolve_image_path


def parse_stm(row: dict, stm_dim: int) -> np.ndarray:
    """Right-pad a parcel feature vector to the input width of the numeric branch."""
    # The Changzhou experiment uses STM here. Other datasets can supply their own features.
    values = row.get("stm", row.get("pop"))
    error = f"Parcel {row.get('id')}: expected a vector of 1 to {stm_dim} finite numbers in 'stm'"
    try:
        if isinstance(values, str):
            values = json.loads(values)
        if not isinstance(values, list) or not 1 <= len(values) <= stm_dim:
            raise ValueError(error)
        if any(type(value) not in (int, float) for value in values):
            raise ValueError(error)
        with np.errstate(over="ignore"):
            features = np.asarray(values, dtype=np.float32)
    except (json.JSONDecodeError, OverflowError) as exc:
        raise ValueError(error) from exc
    if not np.isfinite(features).all():
        raise ValueError(error)
    return np.pad(features, (0, stm_dim - features.size))


class ParcelDataset(Dataset):
    """Load metadata once and defer image decoding to the batch collator."""

    def __init__(
        self,
        jsonl_path: str,
        images_root: str,
        label_map_path: str,
        stm_dim: int = MAX_FEATURE_DIM,
    ):
        self.jsonl_path = jsonl_path
        self.images_root = images_root
        self.stm_dim = stm_dim

        lm = load_label_map(label_map_path)
        self.label2id: dict[str, int] = lm["label2id"]

        self.records: list[dict[str, Any]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.records.append(json.loads(line))

        if len(self.records) == 0:
            raise ValueError(f"Empty jsonl: {jsonl_path}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Sample:
        obj = self.records[idx]

        sid = int(obj.get("id"))
        rel_img_path = obj.get("image_path", "")
        abs_img_path = resolve_image_path(self.images_root, rel_img_path)
        if not Path(abs_img_path).is_file():
            raise FileNotFoundError(f"Image not found for id={sid}: {abs_img_path}")

        poi_texts, poi_counts = parse_poi(obj["poi"])
        stm = parse_stm(obj, self.stm_dim)

        label_str = (obj.get("label") or "").strip()
        if label_str not in self.label2id:
            raise KeyError(
                f"Label not in label_map: '{label_str}'. "
                f"Check label_map.json or data. (sample id={sid})"
            )
        label_id = int(self.label2id[label_str])

        return Sample(
            id=sid,
            image_path=abs_img_path,
            poi_texts=poi_texts,
            poi_counts=poi_counts,
            stm=stm,
            label_id=label_id,
        )
