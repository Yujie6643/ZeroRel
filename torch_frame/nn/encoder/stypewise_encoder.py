from __future__ import annotations

from typing import Any

import torch
from torch.nn import ModuleDict

import torch_frame
from torch_frame import TensorFrame
from torch_frame.data.stats import StatType
from torch_frame.nn.encoder import FeatureEncoder
from torch_frame.nn.encoder.stype_encoder import StypeEncoder


class StypeWiseFeatureEncoder(FeatureEncoder):
    def __init__(
        self,
        out_channels: int,
        col_stats: dict[str, dict[StatType, Any]],
        col_names_dict: dict[torch_frame.stype, list[str]],
        stype_encoder_dict: dict[torch_frame.stype, StypeEncoder],
    ) -> None:
        super().__init__()
        self.col_stats = col_stats
        self.col_names_dict = col_names_dict
        self.encoder_dict = ModuleDict()
        for stype, stype_encoder in stype_encoder_dict.items():
            if stype != stype.parent:
                if stype.parent in stype_encoder_dict:
                    msg = f"You can delete this {stype} directly since encoder for parent stype {stype.parent} is already declared."
                else:
                    msg = f"To resolve the issue, you can change the key from {stype} to {stype.parent}."
                raise ValueError(
                    f"{stype} is an invalid stype to use in the stype_encoder_dcit. {msg}"
                )
            if stype not in stype_encoder.supported_stypes:
                raise ValueError(f"{stype_encoder} does not support encoding {stype}.")
            if stype in col_names_dict:
                stats_list = [self.col_stats[col_name] for col_name in self.col_names_dict[stype]]
                stype_encoder.stype = stype
                stype_encoder.out_channels = out_channels
                stype_encoder.stats_list = stats_list
                self.encoder_dict[stype.value] = stype_encoder

    def forward(self, tf: TensorFrame) -> tuple[torch.Tensor, list[str]]:
        all_col_names = []
        xs = []
        for stype in tf.stypes:
            feat = tf.feat_dict[stype]
            col_names = self.col_names_dict[stype]
            x = self.encoder_dict[stype.value](feat, col_names)
            xs.append(x)
            all_col_names.extend(col_names)
        x = torch.cat(xs, dim=1)
        return (x, all_col_names)
