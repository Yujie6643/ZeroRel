from __future__ import annotations

import math
from typing import Any

from torch import Tensor
from torch.nn import LayerNorm, Linear, Module, ReLU, Sequential

import torch_frame
from torch_frame import TensorFrame, stype
from torch_frame.data.stats import StatType
from torch_frame.nn.encoder.stype_encoder import (
    EmbeddingEncoder,
    LinearEncoder,
    StypeEncoder,
)
from torch_frame.nn.encoder.stypewise_encoder import StypeWiseFeatureEncoder


class FCResidualBlock(Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ) -> None:
        super().__init__()
        self.lin1 = Linear(in_channels, out_channels)
        self.lin2 = Linear(out_channels, out_channels)
        self.relu = ReLU()
        self.norm1 = LayerNorm(out_channels)
        self.norm2 = LayerNorm(out_channels)
        self.shortcut: Linear | None
        if in_channels != out_channels:
            self.shortcut = Linear(in_channels, out_channels)
        else:
            self.shortcut = None

    def forward(self, x: Tensor) -> Tensor:
        out = self.lin1(x)
        out = self.norm1(out)
        out = self.relu(out)
        out = self.lin2(out)
        out = self.norm2(out)
        out = self.relu(out)
        if self.shortcut is not None:
            x = self.shortcut(x)
        out = out + x
        return out


class ResNet(Module):
    def __init__(
        self,
        channels: int,
        out_channels: int,
        num_layers: int,
        col_stats: dict[str, dict[StatType, Any]],
        col_names_dict: dict[torch_frame.stype, list[str]],
        stype_encoder_dict: dict[torch_frame.stype, StypeEncoder] | None = None,
    ) -> None:
        super().__init__()
        if stype_encoder_dict is None:
            stype_encoder_dict = {
                stype.categorical: EmbeddingEncoder(),
                stype.numerical: LinearEncoder(),
            }
        self.encoder = StypeWiseFeatureEncoder(
            out_channels=channels,
            col_stats=col_stats,
            col_names_dict=col_names_dict,
            stype_encoder_dict=stype_encoder_dict,
        )
        num_cols = sum([len(col_names) for col_names in col_names_dict.values()])
        in_channels = channels * num_cols
        self.backbone = Sequential(
            *[
                FCResidualBlock(
                    in_channels if i == 0 else channels,
                    channels,
                )
                for i in range(num_layers)
            ]
        )
        self.decoder = Sequential(LayerNorm(channels), ReLU(), Linear(channels, out_channels))

    def forward(self, tf: TensorFrame) -> Tensor:
        x, _ = self.encoder(tf)
        x = x.view(x.size(0), math.prod(x.shape[1:]))
        x = self.backbone(x)
        out = self.decoder(x)
        return out
