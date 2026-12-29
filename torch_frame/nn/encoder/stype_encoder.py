from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
from torch import Tensor
from torch.nn import (
    Embedding,
    EmbeddingBag,
    ModuleList,
    Parameter,
    ParameterList,
)

from torch_frame import NAStrategy, stype
from torch_frame.data.mapper import TimestampTensorMapper
from torch_frame.data.multi_embedding_tensor import MultiEmbeddingTensor
from torch_frame.data.multi_nested_tensor import MultiNestedTensor
from torch_frame.data.multi_tensor import _MultiTensor
from torch_frame.data.stats import StatType
from torch_frame.nn.base import Module
from torch_frame.nn.encoding import CyclicEncoding, PositionalEncoding
from torch_frame.typing import TensorData


def get_na_mask(tensor: Tensor) -> Tensor:
    if tensor.is_floating_point():
        na_mask = torch.isnan(tensor)
    else:
        na_mask = tensor == -1
    return na_mask


class StypeEncoder(Module, ABC):
    supported_stypes: set[stype] = {}
    LAZY_ATTRS = {"out_channels", "stats_list", "stype"}

    def __init__(
        self,
        out_channels: int | None = None,
        stats_list: list[dict[StatType, Any]] | None = None,
        stype: stype | None = None,
        post_module: torch.nn.Module | None = None,
        na_strategy: NAStrategy | None = None,
    ):
        super().__init__(out_channels, stats_list, stype, post_module, na_strategy)

    def init_modules(self):
        if self.na_strategy is not None:
            if self.stype == stype.numerical and (not self.na_strategy.is_numerical_strategy):
                raise ValueError(f"{self.na_strategy} cannot be used on numerical columns.")
            if self.stype == stype.categorical and (not self.na_strategy.is_categorical_strategy):
                raise ValueError(f"{self.na_strategy} cannot be used on categorical columns.")
            if self.stype == stype.multicategorical and (
                not self.na_strategy.is_multicategorical_strategy
            ):
                raise ValueError(f"{self.na_strategy} cannot be used on multicategorical columns.")
            if self.stype == stype.timestamp and (not self.na_strategy.is_timestamp_strategy):
                raise ValueError(f"{self.na_strategy} cannot be used on timestamp columns.")
            elif self.stype == stype.embedding:
                raise ValueError(
                    f"Only the default `na_strategy` (None) can be used on {self.stype} columns, but {self.na_strategy} is given."
                )
            fill_values = []
            for col in range(len(self.stats_list)):
                if self.na_strategy == NAStrategy.MOST_FREQUENT:
                    fill_value = 0
                elif self.na_strategy == NAStrategy.MEAN:
                    fill_value = self.stats_list[col][StatType.MEAN]
                elif self.na_strategy == NAStrategy.ZEROS:
                    fill_value = 0
                elif self.na_strategy == NAStrategy.NEWEST_TIMESTAMP:
                    fill_value = self.stats_list[col][StatType.NEWEST_TIME]
                elif self.na_strategy == NAStrategy.OLDEST_TIMESTAMP:
                    fill_value = self.stats_list[col][StatType.OLDEST_TIME]
                elif self.na_strategy == NAStrategy.MEDIAN_TIMESTAMP:
                    fill_value = self.stats_list[col][StatType.MEDIAN_TIME]
                else:
                    raise ValueError(f"Unsupported NA strategy {self.na_strategy}")
                fill_values.append(fill_value)
            if isinstance(fill_values[0], Tensor) and fill_values[0].size(0) > 1:
                fill_values = torch.stack(fill_values)
            else:
                fill_values = torch.tensor(fill_values)
            self.register_buffer("fill_values", fill_values)

    def forward(self, feat: TensorData, col_names: list[str] | None = None) -> Tensor:
        if col_names is not None:
            if isinstance(feat, dict):
                num_cols = next(iter(feat.values())).shape[1]
            else:
                num_cols = feat.shape[1]
            if num_cols != len(col_names):
                raise ValueError(
                    f"The number of columns in feat and the length of col_names must match (got {num_cols} and {len(col_names)}, respectively.)"
                )
        feat = self.na_forward(feat)
        x = self.encode_forward(feat, col_names)
        x = torch.nan_to_num(x, nan=0)
        return self.post_forward(x)

    @abstractmethod
    def encode_forward(self, feat: TensorData, col_names: list[str] | None = None) -> Tensor:
        raise NotImplementedError

    def post_forward(self, out: Tensor) -> Tensor:
        if self.post_module is not None:
            shape_before = out.shape
            out = self.post_module(out)
            if out.shape != shape_before:
                raise RuntimeError(
                    f"post_module must not alter the shape of the tensor, but it changed the shape from {shape_before} to {out.shape}."
                )
        return out

    def na_forward(self, feat: TensorData) -> TensorData:
        if self.na_strategy is None:
            return feat
        if isinstance(feat, Tensor):
            na_mask = get_na_mask(feat)
            feat = feat.clone()
        elif isinstance(feat, MultiEmbeddingTensor):
            feat = MultiEmbeddingTensor(
                num_rows=feat.num_rows,
                num_cols=feat.num_cols,
                values=feat.values.clone(),
                offset=feat.offset,
            )
        elif isinstance(feat, MultiNestedTensor):
            feat = MultiNestedTensor(
                num_rows=feat.num_rows,
                num_cols=feat.num_cols,
                values=feat.values.clone(),
                offset=feat.offset,
            )
        else:
            raise ValueError(f"Unrecognized type {type(feat)} in na_forward.")
        if isinstance(feat, _MultiTensor):
            for col, fill_value in enumerate(self.fill_values):
                feat.fillna_col(col, fill_value)
        elif na_mask.ndim == 3:
            for col, fill_value in enumerate(self.fill_values):
                col_data = feat[:, col]
                col_na_mask = na_mask[:, col].any(dim=-1)
                col_data[col_na_mask] = fill_value
        else:
            assert feat.size(-1) == self.fill_values.size(-1)
            feat = torch.where(na_mask, self.fill_values, feat)
        return feat


class EmbeddingEncoder(StypeEncoder):
    supported_stypes = {stype.categorical}

    def __init__(
        self,
        out_channels: int | None = None,
        stats_list: list[dict[StatType, Any]] | None = None,
        stype: stype | None = None,
        post_module: torch.nn.Module | None = None,
        na_strategy: NAStrategy | None = None,
    ) -> None:
        super().__init__(out_channels, stats_list, stype, post_module, na_strategy)

    def init_modules(self):
        super().init_modules()
        num_categories_list = [0]
        for stats in self.stats_list:
            num_categories = len(stats[StatType.COUNT][0])
            num_categories_list.append(num_categories)
        self.emb = Embedding(sum(num_categories_list) + 1, self.out_channels, padding_idx=0)
        self.register_buffer(
            "offset", torch.cumsum(torch.tensor(num_categories_list[:-1], dtype=torch.long), dim=0)
        )

    def encode_forward(self, feat: Tensor, col_names: list[str] | None = None) -> Tensor:
        na_mask = feat < 0
        feat = feat + self.offset + 1
        feat[na_mask] = 0
        return self.emb(feat)


class MultiCategoricalEmbeddingEncoder(StypeEncoder):
    supported_stypes = {stype.multicategorical}

    def __init__(
        self,
        out_channels: int | None = None,
        stats_list: list[dict[StatType, Any]] | None = None,
        stype: stype | None = None,
        post_module: torch.nn.Module | None = None,
        na_strategy: NAStrategy | None = None,
        mode: str = "mean",
    ) -> None:
        self.mode = mode
        if mode not in ["mean", "sum", "max"]:
            raise ValueError(
                f"Unknown mode {mode} for MultiCategoricalEmbeddingEncoder.",
                "Please use 'mean', 'sum' or 'max'.",
            )
        super().__init__(out_channels, stats_list, stype, post_module, na_strategy)

    def init_modules(self) -> None:
        super().init_modules()
        self.embs = ModuleList([])
        for stats in self.stats_list:
            num_categories = len(stats[StatType.MULTI_COUNT][0])
            self.embs.append(
                EmbeddingBag(num_categories + 1, self.out_channels, padding_idx=0, mode=self.mode)
            )

    def encode_forward(self, feat: MultiNestedTensor, col_names: list[str] | None = None) -> Tensor:
        xs = []
        for i, emb in enumerate(self.embs):
            col_feat = feat[:, i]
            xs.append(emb(col_feat.values + 1, col_feat.offset[:-1]))
        x = torch.stack(xs, dim=1)
        return x


class LinearEncoder(StypeEncoder):
    supported_stypes = {stype.numerical}

    def __init__(
        self,
        out_channels: int | None = None,
        stats_list: list[dict[StatType, Any]] | None = None,
        stype: stype | None = None,
        post_module: torch.nn.Module | None = None,
        na_strategy: NAStrategy | None = None,
    ):
        super().__init__(out_channels, stats_list, stype, post_module, na_strategy)

    def init_modules(self) -> None:
        super().init_modules()
        mean = torch.tensor([stats[StatType.MEAN] for stats in self.stats_list])
        self.register_buffer("mean", mean)
        std = torch.tensor([stats[StatType.STD] for stats in self.stats_list]) + 1e-06
        self.register_buffer("std", std)
        num_cols = len(self.stats_list)
        self.weight = Parameter(torch.empty(num_cols, self.out_channels))
        self.bias = Parameter(torch.empty(num_cols, self.out_channels))

    def encode_forward(self, feat: Tensor, col_names: list[str] | None = None) -> Tensor:
        feat = (feat - self.mean) / self.std
        valid = torch.isfinite(feat)
        safe = feat.masked_fill(~valid, 0.0)
        x = torch.einsum("ij,jk->ijk", safe, self.weight) + self.bias
        return x.masked_fill(~valid.unsqueeze(-1), 0.0)


class LinearEmbeddingEncoder(StypeEncoder):
    supported_stypes = {stype.embedding}

    def __init__(
        self,
        out_channels: int | None = None,
        stats_list: list[dict[StatType, Any]] | None = None,
        stype: stype | None = None,
        post_module: torch.nn.Module | None = None,
        na_strategy: NAStrategy | None = None,
    ) -> None:
        super().__init__(out_channels, stats_list, stype, post_module, na_strategy)

    def init_modules(self) -> None:
        super().init_modules()
        num_cols = len(self.stats_list)
        self.emb_dim_list = [stats[StatType.EMB_DIM] for stats in self.stats_list]
        self.weight_list = ParameterList(
            [Parameter(torch.empty(emb_dim, self.out_channels)) for emb_dim in self.emb_dim_list]
        )
        self.biases = Parameter(torch.empty(num_cols, self.out_channels))

    def encode_forward(
        self, feat: MultiEmbeddingTensor, col_names: list[str] | None = None
    ) -> Tensor:
        x_lins: list[Tensor] = []
        start_idx = 0
        for idx, col_dim in enumerate(self.emb_dim_list):
            end_idx = start_idx + col_dim
            x_col = feat.values[:, start_idx:end_idx]
            weight = self.weight_list[idx]
            x_lin = x_col.to(dtype=weight.dtype) @ weight
            x_lins.append(x_lin)
            start_idx = end_idx
        x = torch.stack(x_lins, dim=1)
        x = x + self.biases
        return x


class TimestampEncoder(StypeEncoder):
    supported_stypes = {stype.timestamp}

    def __init__(
        self,
        out_channels: int | None = None,
        stats_list: list[dict[StatType, Any]] | None = None,
        stype: stype | None = None,
        post_module: torch.nn.Module | None = None,
        na_strategy: NAStrategy | None = NAStrategy.MEDIAN_TIMESTAMP,
        out_size: int = 8,
    ) -> None:
        self.out_size = out_size
        super().__init__(out_channels, stats_list, stype, post_module, na_strategy)

    def init_modules(self) -> None:
        super().init_modules()
        assert TimestampTensorMapper.TIME_TO_INDEX["YEAR"] == 0
        min_year = torch.tensor(
            [self.stats_list[i][StatType.YEAR_RANGE][0] for i in range(len(self.stats_list))]
        )
        self.register_buffer("min_year", min_year)
        max_values = TimestampTensorMapper.CYCLIC_VALUES_NORMALIZATION_CONSTANT
        self.register_buffer("max_values", max_values)
        self.positional_encoding = PositionalEncoding(self.out_size)
        self.cyclic_encoding = CyclicEncoding(self.out_size)
        num_cols = len(self.stats_list)
        self.weight = Parameter(
            torch.empty(
                num_cols, len(TimestampTensorMapper.TIME_TO_INDEX), self.out_size, self.out_channels
            )
        )
        self.bias = Parameter(torch.empty(num_cols, self.out_channels))

    def encode_forward(self, feat: Tensor, col_names: list[str] | None = None) -> Tensor:
        feat = feat.to(torch.float32)
        feat_year = feat[..., :1] - self.min_year.view(1, -1, 1)
        feat_rest = feat[..., 1:] / self.max_values.view(1, 1, -1)
        x = torch.cat([self.positional_encoding(feat_year), self.cyclic_encoding(feat_rest)], dim=2)
        x_lin = torch.einsum("ijkl,jklm->ijm", x, self.weight)
        x = x_lin + self.bias
        return x
