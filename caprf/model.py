"""CAPRF model, multimodal fusion and query diversity regularization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from caprf.cross_attention import HybridQueryPoiExtractor
from caprf.encoders import ImgSiglipEncoder, PoiBertEncoder, STMEncoder
from caprf.losses import classification_loss


@dataclass
class ModelOutputs:
    """Raw class scores, differentiable total loss and detached diagnostics."""

    logits: torch.Tensor
    loss: torch.Tensor
    loss_cls: torch.Tensor
    loss_attn_div: torch.Tensor
    poi_weights: torch.Tensor


class CAPRF(nn.Module):
    """Context-Aware POI Representation Framework for parcel classification.

    Image and numeric feature embeddings condition the POI queries. The
    fusion Transformer also receives both embeddings directly, so it can
    combine physical cues with the facilities selected by cross-attention.
    """

    def __init__(
        self,
        num_classes: int,
        bert_name: str,
        siglip_name: str,
        stm_dim: int,
        lambda_attn_div: float = 0.01,
        de: int = 256,
        d_stm: int = 128,
        dv: int = 256,
        max_poi_token_len: int = 32,
        freeze_bert: bool = True,
        freeze_siglip: bool = True,
        local_files_only: bool = False,
        vision_perceiver: bool = True,
        perceiver_num_latents: int = 8,
        perceiver_num_layers: int = 1,
        perceiver_num_heads: int = 8,
        perceiver_dropout: float = 0.0,
        d_model: int = 256,
        ctx_dim: int = 256,
        use_conditional_queries: bool = True,
        use_global_queries: bool = True,
        num_cond_queries: int = 4,
        num_global_queries: int = 4,
        poi_latent_layers: int = 2,
        poi_num_heads: int = 4,
        poi_dropout: float = 0.1,
        fusion_num_layers: int = 2,
        fusion_num_heads: int = 4,
        fusion_dropout: float = 0.1,
        loss_mode: str = "balanced_softmax",
        class_counts: torch.Tensor | None = None,
        class_weights: torch.Tensor | None = None,
    ):
        super().__init__()

        if not use_conditional_queries and not use_global_queries:
            raise ValueError("At least one query type must be enabled.")
        if fusion_num_layers <= 0:
            raise ValueError("fusion_num_layers must be positive.")

        self.lambda_attn_div = lambda_attn_div
        self.loss_mode = loss_mode
        self.register_buffer("class_counts", class_counts, persistent=False)
        self.register_buffer("class_weights", class_weights, persistent=False)

        self.max_num_queries = num_cond_queries + num_global_queries

        self.poi_encoder = PoiBertEncoder(
            bert_name=bert_name,
            de=de,
            max_token_len=max_poi_token_len,
            freeze=freeze_bert,
            local_files_only=local_files_only,
        )
        # The checkpoint stores the STM branch under pop_encoder and p_proj.
        # Keep these two parameter prefixes stable for strict weight loading.
        self.pop_encoder = STMEncoder(stm_dim=stm_dim, d_stm=d_stm)
        self.img_encoder = ImgSiglipEncoder(
            siglip_name=siglip_name,
            dv=dv,
            freeze=freeze_siglip,
            local_files_only=local_files_only,
            vision_perceiver=vision_perceiver,
            perceiver_num_latents=perceiver_num_latents,
            perceiver_num_layers=perceiver_num_layers,
            perceiver_num_heads=perceiver_num_heads,
            perceiver_dropout=perceiver_dropout,
        )

        self.poi_extractor = HybridQueryPoiExtractor(
            d_model=d_model,
            d_stm=d_stm,
            dv=dv,
            de=de,
            ctx_dim=ctx_dim,
            num_cond_queries=num_cond_queries,
            num_global_queries=num_global_queries,
            poi_num_heads=poi_num_heads,
            poi_latent_layers=poi_latent_layers,
            poi_dropout=poi_dropout,
            use_conditional_queries=use_conditional_queries,
            use_global_queries=use_global_queries,
        )

        self.p_proj = nn.Linear(d_stm, d_model)
        self.v_proj = nn.Linear(dv, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.fusion_pos_embed = nn.Parameter(
            torch.randn(1, self.max_num_queries + 3, d_model) * 0.02
        )

        fusion_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=fusion_num_heads,
            dim_feedforward=d_model * 4,
            dropout=fusion_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion_transformer = nn.TransformerEncoder(
            encoder_layer=fusion_layer,
            num_layers=fusion_num_layers,
        )
        self.head_norm = nn.LayerNorm(d_model)
        self.head_fc = nn.Linear(d_model, num_classes)

    @staticmethod
    def _attention_similarity_penalty(
        query_attn: torch.Tensor, poi_mask: torch.Tensor
    ) -> torch.Tensor:
        """Average cosine overlap between distinct queries in the final POI layer."""
        if query_attn.dim() != 3:
            raise ValueError(
                f"Expected query_attn with shape (B, K, N), got {tuple(query_attn.shape)}"
            )

        _, num_queries, num_pois = query_attn.shape
        if num_queries <= 1 or num_pois == 0:
            return query_attn.new_zeros(())

        # A parcel with fewer than two categories offers no choice of POI focus.
        valid_samples = poi_mask.sum(dim=1) >= 2
        if not valid_samples.any():
            return query_attn.new_zeros(())

        attn = query_attn[valid_samples]  # (Bv, K, N)
        attn = attn / attn.norm(dim=-1, keepdim=True).clamp(min=1e-6)

        sim = torch.matmul(attn, attn.transpose(1, 2))  # (Bv, K, K)
        # Both triangles have the same mean. Exclude each query's similarity to itself.
        eye = torch.eye(num_queries, device=sim.device, dtype=torch.bool).unsqueeze(0)
        off_diag = sim.masked_select(~eye)
        if off_diag.numel() == 0:
            return sim.new_zeros(())
        return off_diag.mean()

    def forward(self, batch: dict[str, Any]) -> ModelOutputs:
        images = batch["images"]
        tile_mask = batch.get("tile_mask")
        stm = batch["stm"]
        labels = batch["labels"]
        poi_texts: list[list[str]] = batch["poi_texts"]
        poi_counts = batch["poi_counts"]
        poi_mask = batch["poi_mask"]

        stm_embedding = self.pop_encoder(stm)  # (B, d_stm)
        visual = self.img_encoder(images, tile_mask=tile_mask)  # (B, dv)
        poi_tokens = self.poi_encoder(poi_texts, poi_counts, poi_mask)  # (B, N, de)

        poi_latents, poi_attn, query_attn = self.poi_extractor(
            poi_tokens,
            stm_embedding,
            visual,
            poi_mask,
            return_query_attn=True,
        )
        # K queries compress N categories into K tokens, even when N varies.
        # The learned positions correspond to [CLS, numeric, image, POI_1, ..., POI_K].
        stm_token = self.p_proj(stm_embedding).unsqueeze(1)
        visual_token = self.v_proj(visual).unsqueeze(1)
        cls = self.cls_token.expand(stm_embedding.shape[0], -1, -1)
        fusion_tokens = torch.cat([cls, stm_token, visual_token, poi_latents], dim=1)

        if fusion_tokens.size(1) > self.fusion_pos_embed.size(1):
            raise ValueError(
                f"Fusion token count {fusion_tokens.size(1)} exceeds positional capacity {self.fusion_pos_embed.size(1)}."
            )

        pos_embed = self.fusion_pos_embed[:, : fusion_tokens.size(1), :]  # (1, K+3, d_model)
        fusion_tokens = fusion_tokens + pos_embed
        h = self.fusion_transformer(fusion_tokens)  # (B, K+3, d_model)

        logits = self.head_fc(self.head_norm(h[:, 0]))  # (B, num_classes)

        loss_cls = classification_loss(
            logits,
            labels,
            loss_mode=self.loss_mode,
            class_counts=self.class_counts,
            class_weights=self.class_weights,
            training=self.training,
        )
        loss_attn_div = self._attention_similarity_penalty(query_attn, poi_mask)
        loss = loss_cls + self.lambda_attn_div * loss_attn_div

        return ModelOutputs(
            logits=logits,
            loss=loss,
            loss_cls=loss_cls.detach(),
            loss_attn_div=loss_attn_div.detach(),
            poi_weights=poi_attn.detach(),
        )
