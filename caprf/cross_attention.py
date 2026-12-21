"""Parcel-specific and shared queries for context-aware POI aggregation in CAPRF."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class CrossAttentionBlock(nn.Module):
    """Update queries using the same POI category tokens as both keys and values."""

    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ln_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        q_norm = self.ln_q(q)  # (B, Lq, d_model)
        kv_norm = self.ln_kv(kv)  # (B, Nk, d_model)

        attn_out, attn_weights = self.attn(
            q_norm,
            kv_norm,
            kv_norm,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            average_attn_weights=True,
        )
        q = q + attn_out  # (B, Lq, d_model)
        q = q + self.ff(self.ln_ff(q))  # (B, Lq, d_model)

        if need_weights:
            return q, attn_weights  # (B, Lq, Nk)
        return q


class HybridQueryPoiExtractor(nn.Module):
    """Summarize N POI categories with K latent tokens per parcel.

    Conditional queries depend on the parcel's numeric and visual embeddings.
    Global queries are learned across parcels. Both attend to the parcel's
    own POI sequence, so the fusion Transformer always receives K POI tokens.
    """

    def __init__(
        self,
        d_model: int,
        d_stm: int,
        dv: int,
        de: int,
        ctx_dim: int = 256,
        num_cond_queries: int = 4,
        num_global_queries: int = 4,
        poi_num_heads: int = 4,
        poi_latent_layers: int = 2,
        poi_dropout: float = 0.1,
        use_conditional_queries: bool = True,
        use_global_queries: bool = True,
    ):
        super().__init__()

        if not use_conditional_queries and not use_global_queries:
            raise ValueError("At least one query type must be enabled.")
        if use_conditional_queries and num_cond_queries <= 0:
            raise ValueError(
                "num_cond_queries must be positive when conditional queries are enabled."
            )
        if use_global_queries and num_global_queries <= 0:
            raise ValueError("num_global_queries must be positive when global queries are enabled.")
        if poi_latent_layers <= 0:
            raise ValueError("poi_latent_layers must be positive.")

        self.d_model = d_model
        self.num_cond_queries = num_cond_queries
        self.num_global_queries = num_global_queries
        self.use_conditional_queries = use_conditional_queries
        self.use_global_queries = use_global_queries

        # e: (B, N, de) -> e_tokens: (B, N, d_model)
        self.e_proj = nn.Linear(de, d_model)

        self.ctx_proj = nn.Sequential(
            nn.Linear(d_stm + dv, ctx_dim),
            nn.GELU(),
            nn.Dropout(poi_dropout),
            nn.Linear(ctx_dim, ctx_dim),
        )
        # ctx: (B, ctx_dim) -> (B, Kc * d_model)
        self.cond_query_proj = nn.Linear(ctx_dim, num_cond_queries * d_model)

        self.global_queries = nn.Parameter(torch.randn(num_global_queries, d_model) * 0.02)

        self.layers = nn.ModuleList(
            [
                CrossAttentionBlock(
                    d_model=d_model,
                    num_heads=poi_num_heads,
                    dropout=poi_dropout,
                )
                for _ in range(poi_latent_layers)
            ]
        )

    def _build_queries(self, stm: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Place parcel-specific queries before global queries in the token sequence."""
        bsz = stm.shape[0]
        queries = []

        if self.use_conditional_queries:
            # The context projection expects numeric features first, then visual features.
            ctx = self.ctx_proj(torch.cat([stm, v], dim=-1))
            cond_queries = self.cond_query_proj(ctx).view(bsz, self.num_cond_queries, self.d_model)
            queries.append(cond_queries)

        if self.use_global_queries:
            # Expand one shared parameter matrix across the batch.
            global_queries = self.global_queries.unsqueeze(0).expand(bsz, -1, -1)
            queries.append(global_queries)

        if not queries:
            raise ValueError("No query type is enabled.")
        return torch.cat(queries, dim=1)  # (B, K, d_model)

    def _build_key_padding_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """Convert the valid-category mask to PyTorch's padding convention."""
        key_padding_mask = ~mask  # (B, N)

        if key_padding_mask.numel() > 0:
            empty_rows = key_padding_mask.all(dim=1)
            if empty_rows.any():
                # In mixed batches, expose one zero token for parcels without POIs
                # to avoid an all-masked softmax. Its reported weight is zeroed below.
                key_padding_mask = key_padding_mask.clone()
                key_padding_mask[empty_rows, 0] = False
        return key_padding_mask

    def forward(
        self,
        e: torch.Tensor,
        stm: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor,
        return_query_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Attend to POI embeddings e of shape (B, N, de) with valid entries in mask.

        Return latent tokens (B, K, d_model) and mean attention per category
        (B, N). The optional per-query weights (B, K, N) feed the diversity loss.
        """

        if e.dim() != 3:
            raise ValueError(f"Expected e with shape (B, N, de), got {tuple(e.shape)}")
        if mask.dim() != 2:
            raise ValueError(f"Expected mask with shape (B, N), got {tuple(mask.shape)}")

        queries = self._build_queries(stm, v)

        if e.shape[1] == 0:
            # No parcel in this batch has POIs. Pass the initial queries to fusion.
            empty_summary = e.new_zeros((e.shape[0], 0))
            if return_query_attn:
                empty_query_attn = e.new_zeros((e.shape[0], queries.shape[1], 0))
                return queries, empty_summary, empty_query_attn
            return queries, empty_summary

        # Keep the POI memory fixed as each block refines the latent tokens.
        e_tokens = self.e_proj(e)
        e_tokens = e_tokens * mask.unsqueeze(-1).to(e_tokens.dtype)
        key_padding_mask = self._build_key_padding_mask(mask)  # (B, N)

        latents = queries  # (B, K, d_model)
        attn_weights = None
        for layer_idx, layer in enumerate(self.layers):
            # Only the last block supplies head-averaged weights for the diversity loss.
            is_last = layer_idx == len(self.layers) - 1
            if is_last:
                latents, attn_weights = layer(
                    latents,
                    e_tokens,
                    key_padding_mask=key_padding_mask,
                    need_weights=True,
                )
            else:
                latents = layer(
                    latents,
                    e_tokens,
                    key_padding_mask=key_padding_mask,
                    need_weights=False,
                )

        if attn_weights is None:
            raise RuntimeError("The final cross-attention layer returned no attention weights.")

        # attn_weights: (B, K, N) -> poi_attn_summary: (B, N)
        poi_attn_summary = attn_weights.mean(dim=1)
        poi_attn_summary = poi_attn_summary * mask.to(poi_attn_summary.dtype)
        if return_query_attn:
            query_attn = attn_weights * mask.unsqueeze(1).to(attn_weights.dtype)
            return latents, poi_attn_summary, query_attn
        return latents, poi_attn_summary
