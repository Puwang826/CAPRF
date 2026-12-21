from typing import Any

import torch
from PIL import Image
from torchvision import transforms

from caprf.config import Config
from caprf.sample import Sample


class ParcelCollator:
    """Batch a variable number of image views and POI categories per parcel."""

    def __init__(self, cfg: Config):
        self.max_poi_items = cfg.max_poi_items
        self.use_tiles = cfg.use_tiles
        self.tile_size = cfg.tile_size
        self.tile_overlap = cfg.tile_overlap
        self.max_tiles = cfg.max_tiles
        self.tile_include_global = cfg.tile_include_global

        self.img_tf = transforms.Compose(
            [
                transforms.Resize((cfg.image_size, cfg.image_size), interpolation=Image.BICUBIC),
                transforms.ToTensor(),  # [0,1]
            ]
        )
        self.tile_tf = transforms.Compose(
            [
                transforms.Resize((self.tile_size, self.tile_size), interpolation=Image.BICUBIC),
                transforms.ToTensor(),
            ]
        )

    def _positions(self, size: int, tile: int, stride: int) -> list[int]:
        if size <= tile:
            return [0]
        positions = list(range(0, size - tile + 1, stride))
        last = size - tile
        # Anchor the final window to the far edge to cover partial strides.
        if positions[-1] != last:
            positions.append(last)
        return positions

    def _even_select(self, items: list[torch.Tensor], k: int) -> list[torch.Tensor]:
        n = len(items)
        if k >= n:
            return items
        if k == 1:
            return [items[n // 2]]
        picks = []
        for i in range(k):
            idx = int(i * (n - 1) / (k - 1))
            picks.append(items[idx])
        return picks

    def _extract_tiles(self, img: Image.Image) -> list[torch.Tensor]:
        w, h = img.size
        tiles: list[torch.Tensor] = []

        if self.tile_include_global:
            tiles.append(self.tile_tf(img))

        if w <= self.tile_size and h <= self.tile_size:
            if not self.tile_include_global:
                tiles.append(self.tile_tf(img))
            return tiles

        stride = max(1, self.tile_size - self.tile_overlap)
        xs = self._positions(w, self.tile_size, stride)
        ys = self._positions(h, self.tile_size, stride)

        for y in ys:
            for x in xs:
                tile = img.crop((x, y, x + self.tile_size, y + self.tile_size))
                tiles.append(self.tile_tf(tile))

        # Reserve the global view, then sample local windows uniformly in scan order.
        if len(tiles) > self.max_tiles:
            if self.tile_include_global:
                keep = max(0, self.max_tiles - 1)
                if keep == 0:
                    return tiles[:1]
                tiles = [tiles[0]] + self._even_select(tiles[1:], keep)
            else:
                tiles = self._even_select(tiles, self.max_tiles)

        return tiles

    def __call__(self, batch: list[Sample]) -> dict[str, Any]:
        B = len(batch)

        # True marks a real view. Padding is excluded by the Vision Perceiver.
        if self.use_tiles:
            tiles_batch: list[list[torch.Tensor]] = []
            for s in batch:
                img = Image.open(s.image_path).convert("RGB")
                tiles_batch.append(self._extract_tiles(img))

            max_t = max((len(t) for t in tiles_batch), default=0)
            images = torch.zeros((B, max_t, 3, self.tile_size, self.tile_size), dtype=torch.float32)
            tile_mask = torch.zeros((B, max_t), dtype=torch.bool)
            for i, tiles in enumerate(tiles_batch):
                for j, t in enumerate(tiles):
                    images[i, j] = t
                    tile_mask[i, j] = True
        else:
            images = []
            for s in batch:
                img = Image.open(s.image_path).convert("RGB")
                images.append(self.img_tf(img))
            images = torch.stack(images, dim=0)
            tile_mask = None

        stm = torch.stack([torch.from_numpy(s.stm) for s in batch])

        labels = torch.tensor([s.label_id for s in batch], dtype=torch.long)  # (B,)

        # Truncate names and counts together before padding to this batch's maximum.

        poi_texts_list = []
        poi_counts_list = []
        poi_lens = []

        for s in batch:
            texts = s.poi_texts[: self.max_poi_items]
            counts = s.poi_counts[: self.max_poi_items]
            poi_texts_list.append(texts)
            poi_counts_list.append(counts)
            poi_lens.append(len(texts))

        max_len = max(poi_lens) if poi_lens else 0
        max_len = min(max_len, self.max_poi_items)

        poi_counts = torch.zeros((B, max_len), dtype=torch.float32)
        poi_mask = torch.zeros((B, max_len), dtype=torch.bool)
        for i in range(B):
            L = min(poi_lens[i], max_len)
            if L == 0:
                continue
            poi_counts[i, :L] = torch.tensor(poi_counts_list[i][:L], dtype=torch.float32)
            poi_mask[i, :L] = True

        return {
            "images": images,
            **({"tile_mask": tile_mask} if tile_mask is not None else {}),
            "stm": stm,
            "labels": labels,
            "poi_texts": poi_texts_list,
            "poi_counts": poi_counts,
            "poi_mask": poi_mask,
            "ids": [s.id for s in batch],
            "image_paths": [s.image_path for s in batch],
        }
