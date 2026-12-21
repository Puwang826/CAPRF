"""CAPRF encoders for POI categories, numeric parcel features and imagery."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class PoiBertEncoder(nn.Module):
    """Combine each POI category's Chinese BERT embedding with its facility count.

    The output has shape (B, N, de), with one token per category and zeros
    at padded positions. Each parcel may have a different number of categories.
    """

    def __init__(
        self,
        bert_name: str,
        de: int,
        max_token_len: int = 32,
        freeze: bool = True,
        local_files_only: bool = False,
    ):
        super().__init__()

        # Delay Hub initialization until training has applied the offline settings.
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(bert_name, local_files_only=local_files_only)

        self.bert = AutoModel.from_pretrained(bert_name, local_files_only=local_files_only)

        self.max_token_len = max_token_len
        self.freeze = freeze

        self.force_grad = False

        db = self.bert.config.hidden_size

        self.count_proj = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 64),
        )

        self.proj = nn.Sequential(
            nn.Linear(db + 64, de),
            nn.ReLU(inplace=True),
            nn.Linear(de, de),
        )

        if freeze:
            for p in self.bert.parameters():
                p.requires_grad = False

            self.bert.eval()

    def _encode_texts_flat(self, texts_flat: list[str], device: torch.device) -> torch.Tensor:
        if len(texts_flat) == 0:
            return torch.empty((0, self.bert.config.hidden_size), device=device)

        toks = self.tokenizer(
            texts_flat,
            padding=True,
            truncation=True,
            max_length=self.max_token_len,
            return_tensors="pt",
        )

        toks = {k: v.to(device) for k, v in toks.items()}

        out = self.bert(**toks)

        # The [CLS] token represents the complete category name.
        return out.last_hidden_state[:, 0, :]

    def enable_grad(self) -> None:
        """Allow gradients through LoRA adapters while the BERT weights stay frozen."""
        self.force_grad = True

    def forward(
        self,
        poi_texts: list[list[str]],
        poi_counts: torch.Tensor,
        poi_mask: torch.Tensor,
    ) -> torch.Tensor:
        device = poi_counts.device
        bsz, nmax = poi_counts.shape

        # Batch only valid names through BERT. Keep their original positions
        # so each embedding can be paired with its own count after encoding.
        flat_texts: list[str] = []
        index_map: list[tuple[int, int]] = []
        for b in range(bsz):
            texts_b = poi_texts[b]

            limit = min(len(texts_b), nmax)
            for j in range(limit):
                if poi_mask[b, j]:
                    flat_texts.append(texts_b[j])
                    index_map.append((b, j))

        if self.freeze and not self.force_grad:
            with torch.no_grad():
                flat_emb = self._encode_texts_flat(flat_texts, device=device)
        else:
            flat_emb = self._encode_texts_flat(flat_texts, device=device)

        db = self.bert.config.hidden_size
        bert_grid = torch.zeros((bsz, nmax, db), device=device)
        for k, (b, j) in enumerate(index_map):
            bert_grid[b, j] = flat_emb[k]

        # log(1 + count) compresses large counts and maps zero to zero.
        cnt = torch.log1p(torch.clamp(poi_counts, min=0.0)).unsqueeze(-1)  # (B, N, 1)
        cnt_feat = self.count_proj(cnt)  # (B, N, 64)

        x = torch.cat([bert_grid, cnt_feat], dim=-1)  # (B, N, db+64)
        e = self.proj(x)  # (B, N, de)

        # Mask after projection because layer biases can make padded tokens nonzero.
        return e * poi_mask.unsqueeze(-1).to(e.dtype)


class STMEncoder(nn.Module):
    """Encode a numeric parcel vector, such as spectral–temporal metrics, with an MLP."""

    def __init__(self, stm_dim: int, d_stm: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(stm_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, d_stm),
        )

    def forward(self, stm: torch.Tensor) -> torch.Tensor:
        """Map (B, stm_dim) inputs to (B, d_stm) embeddings for queries and fusion."""
        return self.mlp(stm)


class PerceiverBlock(nn.Module):
    """Update visual latents by attending to the parcel's valid image views."""

    def __init__(self, dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(dim)

        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)

        self.ln_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )

    def forward(
        self,
        latents: torch.Tensor,
        tokens: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        q = self.ln_q(latents)
        kv = self.ln_kv(tokens)

        attn_out, _ = self.attn(
            q,
            kv,
            kv,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )

        latents = latents + attn_out

        latents = latents + self.ff(self.ln_ff(latents))
        return latents


class VisionPerceiver(nn.Module):
    """Aggregate a variable number of views into a fixed set of visual latents."""

    def __init__(
        self,
        dim: int,
        num_latents: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
    ):
        super().__init__()

        self.latents = nn.Parameter(torch.randn(num_latents, dim) * 0.02)

        self.layers = nn.ModuleList(
            [
                PerceiverBlock(dim=dim, num_heads=num_heads, dropout=dropout)
                for _ in range(num_layers)
            ]
        )

    def forward(self, tokens: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        bsz = tokens.shape[0]

        # Each parcel starts with the same learned queries and supplies its own views.
        latents = self.latents.unsqueeze(0).expand(bsz, -1, -1)

        key_padding_mask = None
        if mask is not None:
            # The collator marks valid views True. PyTorch masks positions marked True.
            key_padding_mask = ~mask

        for layer in self.layers:
            latents = layer(latents, tokens, key_padding_mask)

        return latents


class ImgSiglipEncoder(nn.Module):
    """Encode RGB imagery into one visual embedding per parcel.

    A batch contains either a single image per parcel (B, 3, H, W) or
    multiple views (B, T, 3, H, W) with a validity mask of shape (B, T).
    """

    def __init__(
        self,
        siglip_name: str,
        dv: int,
        freeze: bool = True,
        local_files_only: bool = False,
        vision_perceiver: bool = False,
        perceiver_num_latents: int = 8,
        perceiver_num_layers: int = 1,
        perceiver_num_heads: int = 8,
        perceiver_dropout: float = 0.0,
    ):
        super().__init__()

        from transformers import SiglipImageProcessor, SiglipVisionModel

        self.image_processor = SiglipImageProcessor.from_pretrained(
            siglip_name,
            local_files_only=local_files_only,
        )
        self.vision = SiglipVisionModel.from_pretrained(
            siglip_name,
            local_files_only=local_files_only,
        )

        self.freeze = freeze
        self.force_grad = False

        hv = self.vision.config.hidden_size
        self.proj = nn.Sequential(
            nn.Linear(hv, dv),
            nn.ReLU(inplace=True),
            nn.Linear(dv, dv),
        )

        self.perceiver = (
            VisionPerceiver(
                dim=dv,
                num_latents=perceiver_num_latents,
                num_layers=perceiver_num_layers,
                num_heads=perceiver_num_heads,
                dropout=perceiver_dropout,
            )
            if vision_perceiver
            else None
        )

        if freeze:
            for p in self.vision.parameters():
                p.requires_grad = False
            self.vision.eval()

    def enable_grad(self) -> None:
        """Allow gradients through LoRA adapters on the visual backbone."""
        self.force_grad = True

    def forward(
        self, images: torch.Tensor, tile_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        device = images.device

        # The collator has already resized each view and scaled RGB values to [0, 1].
        mean = torch.tensor(self.image_processor.image_mean, device=device).view(1, 3, 1, 1)
        std = torch.tensor(self.image_processor.image_std, device=device).view(1, 3, 1, 1)

        if images.dim() == 4:
            x = (images - mean) / std

            if self.freeze and not self.force_grad:
                with torch.no_grad():
                    out = self.vision(pixel_values=x)
                    hs = out.last_hidden_state  # (B, Lt, hv)
                    pooled = hs.mean(dim=1)  # (B, hv)
            else:
                out = self.vision(pixel_values=x)
                hs = out.last_hidden_state
                pooled = hs.mean(dim=1)

            return self.proj(pooled)  # (B, dv)

        if images.dim() != 5:
            raise ValueError(f"Expected images with 4 or 5 dims, got {images.shape}")

        bsz, nt, _, h, w = images.shape

        # Encode views independently, then average SigLIP patch tokens within each view.
        x = images.view(bsz * nt, 3, h, w)
        x = (x - mean) / std

        if self.freeze and not self.force_grad:
            with torch.no_grad():
                out = self.vision(pixel_values=x)
                hs = out.last_hidden_state  # (B*Nt, Lt, hv)
                pooled = hs.mean(dim=1)  # (B*Nt, hv)
        else:
            out = self.vision(pixel_values=x)
            hs = out.last_hidden_state
            pooled = hs.mean(dim=1)

        tokens = self.proj(pooled).view(bsz, nt, -1)  # (B, Nt, dv)

        if tile_mask is None:
            tile_mask = torch.ones((bsz, nt), device=tokens.device, dtype=torch.bool)

        # Aggregate across views only after restoring the parcel dimension.
        if self.perceiver is not None:
            latents = self.perceiver(tokens, tile_mask)
            return latents.mean(dim=1)

        mask = tile_mask.to(tokens.dtype).unsqueeze(-1)  # (B, Nt, 1)
        denom = mask.sum(dim=1).clamp(min=1)
        return (tokens * mask).sum(dim=1) / denom
