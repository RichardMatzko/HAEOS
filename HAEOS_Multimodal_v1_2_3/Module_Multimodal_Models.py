from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn


class MLPBlock(nn.Module):
    def __init__(
        self,
        dim_input: int,
        dim_hidden: int,
        dim_output: int,
        num_layers: int,
        dropout: float,
        *,
        final_activation: bool = False,
    ) -> None:
        super().__init__()
        num_layers = max(1, int(num_layers))
        layers: list[nn.Module] = []
        in_dim = dim_input
        for _ in range(num_layers - 1):
            layers.extend(
                [
                    nn.Linear(in_dim, dim_hidden),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            in_dim = dim_hidden
        layers.append(nn.Linear(in_dim, dim_output))
        if final_activation:
            layers.extend([nn.ReLU(), nn.Dropout(dropout)])
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class VisionTransformerAggregator(nn.Module):
    """Small MIL ViT using the STAMP-style default dimensions supplied by the user."""

    def __init__(
        self,
        *,
        dim_input: int,
        dim_model: int = 512,
        dim_feedforward: int = 512,
        n_heads: int = 8,
        n_layers: int = 2,
        dropout: float = 0.25,
        use_alibi: bool = False,
    ) -> None:
        super().__init__()
        if dim_model % n_heads != 0:
            raise ValueError("dim_model must be divisible by n_heads")
        self.input_projection = nn.Linear(dim_input, dim_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(dim_model)
        self.output_dim = dim_model
        self.use_alibi = bool(use_alibi)

    def forward(
        self, x: torch.Tensor, bag_sizes: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = self.input_projection(x)
        batch_size, n_tokens, _ = x.shape
        cls = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls, x], dim=1)
        padding_mask = None
        if bag_sizes is not None:
            token_positions = torch.arange(n_tokens, device=x.device).unsqueeze(0)
            tile_mask = token_positions >= bag_sizes.unsqueeze(1)
            cls_mask = torch.zeros((batch_size, 1), dtype=torch.bool, device=x.device)
            padding_mask = torch.cat([cls_mask, tile_mask], dim=1)
        x = self.encoder(x, src_key_padding_mask=padding_mask)
        return self.norm(x[:, 0])


class PPEG(nn.Module):
    def __init__(self, dim: int = 512) -> None:
        super().__init__()
        self.proj7 = nn.Conv2d(dim, dim, 7, 1, 3, groups=dim)
        self.proj5 = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim)
        self.proj3 = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        cls_token, feat_token = x[:, :1], x[:, 1:]
        batch, _, dim = feat_token.shape
        grid = feat_token.transpose(1, 2).reshape(batch, dim, height, width)
        grid = grid + self.proj7(grid) + self.proj5(grid) + self.proj3(grid)
        tokens = grid.flatten(2).transpose(1, 2)
        return torch.cat([cls_token, tokens], dim=1)


class TransMILAggregator(nn.Module):
    """Compact TransMIL-style aggregator with PPEG and two transformer blocks.

    It retains the important TransMIL sequence: input projection, class token,
    transformer, PPEG, transformer, class-token pooling. It uses PyTorch's native
    attention instead of the optional Nystrom dependency, keeping this standalone.
    """

    def __init__(
        self,
        *,
        dim_input: int,
        dim_hidden: int = 512,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(dim_input, dim_hidden), nn.ReLU())
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim_hidden) * 0.02)
        layer1 = nn.TransformerEncoderLayer(
            d_model=dim_hidden,
            nhead=8,
            dim_feedforward=dim_hidden * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        layer2 = nn.TransformerEncoderLayer(
            d_model=dim_hidden,
            nhead=8,
            dim_feedforward=dim_hidden * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.layer1 = nn.TransformerEncoder(layer1, num_layers=1)
        self.layer2 = nn.TransformerEncoder(layer2, num_layers=1)
        self.ppeg = PPEG(dim_hidden)
        self.norm = nn.LayerNorm(dim_hidden)
        self.output_dim = dim_hidden

    def forward(
        self, x: torch.Tensor, bag_sizes: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = self.projection(x)
        batch, n_tiles, _ = x.shape
        side = int(math.ceil(math.sqrt(n_tiles)))
        target_tiles = side * side
        if target_tiles > n_tiles:
            extra = target_tiles - n_tiles
            # Repeat valid early tokens as in the common TransMIL implementation.
            x = torch.cat([x, x[:, :extra]], dim=1)
        cls = self.cls_token.expand(batch, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.layer1(x)
        x = self.ppeg(x, side, side)
        x = self.layer2(x)
        return self.norm(x)[:, 0]


class SlideMLPEncoder(nn.Module):
    def __init__(
        self,
        *,
        dim_input: int,
        dim_hidden: int = 512,
        num_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        num_layers = max(1, int(num_layers))
        layers: list[nn.Module] = []
        in_dim = dim_input
        for _ in range(num_layers):
            layers.extend(
                [nn.Linear(in_dim, dim_hidden), nn.ReLU(), nn.Dropout(dropout)]
            )
            in_dim = dim_hidden
        self.encoder = nn.Sequential(*layers)
        self.output_dim = dim_hidden

    def forward(
        self, x: torch.Tensor, bag_sizes: torch.Tensor | None = None
    ) -> torch.Tensor:
        if x.ndim == 3:
            x = x.mean(dim=1)
        return self.encoder(x)


class ClinicalEncoder(nn.Module):
    def __init__(
        self,
        *,
        dim_input: int,
        dim_hidden: int = 128,
        num_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.encoder = MLPBlock(
            dim_input=dim_input,
            dim_hidden=dim_hidden,
            dim_output=dim_hidden,
            num_layers=num_layers,
            dropout=dropout,
            final_activation=True,
        )
        self.output_dim = dim_hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class MultiSourceImageEncoder(nn.Module):
    def __init__(
        self,
        *,
        source_specs: dict[str, dict[str, Any]],
        source_dims: dict[str, int],
        model_cfg: dict[str, Any],
        projection_dim: int = 256,
    ) -> None:
        super().__init__()
        self.source_ids = list(source_specs)
        encoders: dict[str, nn.Module] = {}
        output_dims: list[int] = []
        for source_id in self.source_ids:
            spec = source_specs[source_id]
            aggregation = spec.get("aggregation")
            dim_input = source_dims[source_id]
            if aggregation == "vit":
                encoder = VisionTransformerAggregator(
                    dim_input=dim_input, **model_cfg["vit"]
                )
            elif aggregation == "trans_mil":
                encoder = TransMILAggregator(
                    dim_input=dim_input, **model_cfg["trans_mil"]
                )
            elif aggregation == "mlp":
                encoder = SlideMLPEncoder(
                    dim_input=dim_input, **model_cfg["mlp"]
                )
            else:
                raise ValueError(
                    f"Unsupported aggregation '{aggregation}' for source '{source_id}'"
                )
            encoders[source_id] = encoder
            output_dims.append(int(encoder.output_dim))
        self.encoders = nn.ModuleDict(encoders)
        total_dim = int(sum(output_dims))
        if len(output_dims) == 1 and total_dim == projection_dim:
            self.projection = nn.Identity()
        else:
            self.projection = nn.Sequential(
                nn.Linear(total_dim, projection_dim), nn.ReLU(), nn.Dropout(0.25)
            )
        self.output_dim = projection_dim

    def forward(
        self,
        sources: dict[str, torch.Tensor],
        bag_sizes: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        representations = []
        for source_id in self.source_ids:
            representations.append(
                self.encoders[source_id](sources[source_id], bag_sizes.get(source_id))
            )
        return self.projection(torch.cat(representations, dim=1))


class MultimodalClassifier(nn.Module):
    def __init__(
        self,
        *,
        arm: str,
        n_classes: int,
        source_specs: dict[str, dict[str, Any]],
        source_dims: dict[str, int],
        clinical_dim: int,
        model_cfg: dict[str, Any],
        fusion_method: str = "concat",
    ) -> None:
        super().__init__()
        self.arm = arm
        self.fusion_method = fusion_method
        fusion_cfg = model_cfg["fusion"]
        projection_dim = int(fusion_cfg.get("projection_dim", 256))

        self.image_encoder: MultiSourceImageEncoder | None = None
        self.clinical_encoder: ClinicalEncoder | None = None
        if arm in {"image_only", "fused"}:
            self.image_encoder = MultiSourceImageEncoder(
                source_specs=source_specs,
                source_dims=source_dims,
                model_cfg=model_cfg,
                projection_dim=projection_dim,
            )
        if arm in {"clinical_only", "fused"}:
            self.clinical_encoder = ClinicalEncoder(
                dim_input=clinical_dim, **model_cfg["clinical"]
            )

        hidden = int(fusion_cfg.get("dim_hidden", 256))
        num_layers = int(fusion_cfg.get("num_layers", 2))
        dropout = float(fusion_cfg.get("dropout", 0.25))
        if arm == "image_only":
            assert self.image_encoder is not None
            input_dim = self.image_encoder.output_dim
            self.classifier = MLPBlock(
                input_dim, hidden, n_classes, num_layers, dropout
            )
        elif arm == "clinical_only":
            assert self.clinical_encoder is not None
            input_dim = self.clinical_encoder.output_dim
            self.classifier = MLPBlock(
                input_dim, hidden, n_classes, num_layers, dropout
            )
        elif arm == "fused":
            assert self.image_encoder is not None and self.clinical_encoder is not None
            image_dim = self.image_encoder.output_dim
            clinical_out = self.clinical_encoder.output_dim
            if fusion_method == "concat":
                self.classifier = MLPBlock(
                    image_dim + clinical_out,
                    hidden,
                    n_classes,
                    num_layers,
                    dropout,
                )
            elif fusion_method == "gated":
                gate_dim = projection_dim
                self.image_gate_projection = nn.Linear(image_dim, gate_dim)
                self.clinical_gate_projection = nn.Linear(clinical_out, gate_dim)
                self.gate = nn.Linear(gate_dim * 2, gate_dim)
                self.classifier = MLPBlock(
                    gate_dim, hidden, n_classes, num_layers, dropout
                )
            else:
                raise ValueError(f"Unsupported learned fusion method: {fusion_method}")
        else:
            raise ValueError(f"Unknown model arm: {arm}")

    def forward(
        self,
        *,
        sources: dict[str, torch.Tensor],
        bag_sizes: dict[str, torch.Tensor],
        clinical: torch.Tensor,
    ) -> torch.Tensor:
        if self.arm == "image_only":
            assert self.image_encoder is not None
            rep = self.image_encoder(sources, bag_sizes)
        elif self.arm == "clinical_only":
            assert self.clinical_encoder is not None
            rep = self.clinical_encoder(clinical)
        else:
            assert self.image_encoder is not None and self.clinical_encoder is not None
            image_rep = self.image_encoder(sources, bag_sizes)
            clinical_rep = self.clinical_encoder(clinical)
            if self.fusion_method == "concat":
                rep = torch.cat([image_rep, clinical_rep], dim=1)
            else:
                image_proj = torch.tanh(self.image_gate_projection(image_rep))
                clinical_proj = torch.tanh(self.clinical_gate_projection(clinical_rep))
                gate = torch.sigmoid(self.gate(torch.cat([image_proj, clinical_proj], dim=1)))
                rep = gate * image_proj + (1.0 - gate) * clinical_proj
        return self.classifier(rep)


def count_trainable_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
