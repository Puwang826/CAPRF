"""Record exchanged between data readers and the batch collator."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Sample:
    """One parcel with aligned POI names, counts and a numeric feature vector."""

    id: int
    image_path: str
    poi_texts: list[str]
    poi_counts: list[int]
    stm: np.ndarray
    label_id: int
