from __future__ import annotations

import copy
from typing import Any, Callable

import torch
from torch import Tensor

import torch_frame
from torch_frame.data.multi_embedding_tensor import MultiEmbeddingTensor
from torch_frame.data.multi_nested_tensor import MultiNestedTensor
from torch_frame.data.multi_tensor import _MultiTensor
from torch_frame.typing import IndexSelectType, TensorData


class TensorFrame:
    def __init__(
        self,
        feat_dict: dict[torch_frame.stype, TensorData],
        col_names_dict: dict[torch_frame.stype, list[str]],
    ) -> None:
        self.feat_dict = feat_dict
        self.col_names_dict = col_names_dict
        self.validate()
        self._col_to_stype_idx: dict[str, tuple[torch_frame.stype, int]] = {}
        for stype_name, cols in self.col_names_dict.items():
            for idx, col in enumerate(cols):
                self._col_to_stype_idx[col] = (stype_name, idx)

    def validate(self) -> None:
        if self.feat_dict.keys() != self.col_names_dict.keys():
            raise ValueError(
                f"The keys of feat_dict and col_names_dict must be the same, but got {self.feat_dict.keys()} for feat_dict and {self.col_names_dict.keys()} for col_names_dict."
            )
        num_rows = self.num_rows
        empty_stypes: list[torch_frame.stype] = []
        for stype_name, feats in self.feat_dict.items():
            num_cols = len(self.col_names_dict[stype_name])
            if num_cols == 0:
                empty_stypes.append(stype_name)
            tensors: list[Tensor | MultiNestedTensor | MultiEmbeddingTensor]
            if isinstance(feats, dict):
                tensors = [feat for feat in feats.values()]
            else:
                tensors = [feats]
            for tensor in tensors:
                if tensor.dim() < 2:
                    raise ValueError(f"feat_dict['{stype_name}'] must be at least 2-dimensional")
                if num_cols != tensor.size(1):
                    raise ValueError(
                        f"The expected number of columns for {stype_name} feature is {num_cols}, which does not align with the column dimensionality of feat_dict[{stype_name}] (got {tensor.size(1)})"
                    )
                if tensor.size(0) != num_rows:
                    raise ValueError(
                        f"The length of elements in feat_dict are not aligned, got {tensor.size(0)} but expected {num_rows}."
                    )
        if len(empty_stypes) > 0:
            raise RuntimeError(
                f"Empty columns for the following stypes: {empty_stypes}.Please manually delete the above stypes."
            )

    def get_col_feat(self, col_name: str) -> TensorData:
        if col_name not in self._col_to_stype_idx:
            raise ValueError(
                f"'{col_name}' is not available in the '{self.__class__.__name__}' object"
            )
        stype_name, idx = self._col_to_stype_idx[col_name]
        feat = self.feat_dict[stype_name]
        if isinstance(feat, dict):
            col_feat: dict[str, MultiNestedTensor] = {}
            for key, mnt in feat.items():
                value = mnt[:, idx]
                assert isinstance(value, MultiNestedTensor)
                col_feat[key] = value
            return col_feat
        elif isinstance(feat, _MultiTensor):
            return feat[:, idx]
        else:
            assert isinstance(feat, Tensor)
            return feat[:, idx].unsqueeze(1)

    @property
    def stypes(self) -> list[torch_frame.stype]:
        return list(filter(lambda x: x in self.feat_dict, list(torch_frame.stype)))

    @property
    def num_cols(self) -> int:
        return sum((len(col_names) for col_names in self.col_names_dict.values()))

    @property
    def num_rows(self) -> int:
        if self.is_empty:
            return 0
        feat = next(iter(self.feat_dict.values()))
        if isinstance(feat, dict):
            return len(next(iter(feat.values())))
        return len(feat)

    @property
    def device(self) -> torch.device | None:
        if self.is_empty:
            return None
        feat = next(iter(self.feat_dict.values()))
        if isinstance(feat, dict):
            return next(iter(feat.values())).device
        return feat.device

    @property
    def is_empty(self) -> bool:
        return len(self.feat_dict) == 0

    def __len__(self) -> int:
        return self.num_rows

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, TensorFrame):
            return False
        if len(self) != len(other):
            return False
        if self.col_names_dict != other.col_names_dict:
            return False
        for stype_name, self_feat in self.feat_dict.items():
            other_feat = other.feat_dict[stype_name]
            if isinstance(self_feat, Tensor):
                if not isinstance(other_feat, Tensor):
                    return False
                if self_feat.shape != other_feat.shape:
                    return False
                if not torch.allclose(self_feat, other_feat, equal_nan=True):
                    return False
            elif isinstance(self_feat, MultiNestedTensor):
                if not isinstance(other_feat, MultiNestedTensor):
                    return False
                if not MultiNestedTensor.allclose(self_feat, other_feat, equal_nan=True):
                    return False
            elif isinstance(self_feat, MultiEmbeddingTensor):
                if not isinstance(other_feat, MultiEmbeddingTensor):
                    return False
                if not MultiEmbeddingTensor.allclose(self_feat, other_feat, equal_nan=True):
                    return False
            elif isinstance(self_feat, dict):
                if not isinstance(other_feat, dict):
                    return False
                if self_feat.keys() != other_feat.keys():
                    return False
                for feat_name in self_feat.keys():
                    if not MultiNestedTensor.allclose(
                        self_feat[feat_name], other_feat[feat_name], equal_nan=True
                    ):
                        return False
        return True

    def __neq__(self, other: Any) -> bool:
        return not self.__eq__(other)

    def __repr__(self) -> str:
        stype_repr: str
        if self.is_empty:
            stype_repr = ""
            device_repr = "  device=None,\n"
        else:
            stype_repr = "\n".join(
                [
                    f"  {stype} ({len(col_names)}): {col_names},"
                    for stype, col_names in self.col_names_dict.items()
                ]
            )
            stype_repr += "\n"
            device_repr = f"  device='{self.device}',\n"
        return f"{self.__class__.__name__}(\n  num_cols={self.num_cols},\n  num_rows={self.num_rows},\n{stype_repr}{device_repr})"

    def __getitem__(self, index: IndexSelectType) -> TensorFrame:
        if isinstance(index, int):
            index = [index]

        def fn(x):
            if isinstance(x, dict):
                return {key: value[index] for key, value in x.items()}
            return x[index]

        return self._apply(fn)

    def __copy__(self) -> TensorFrame:
        out = self.__class__.__new__(self.__class__)
        for key, value in self.__dict__.items():
            out.__dict__[key] = value
        out.feat_dict = copy.copy(out.feat_dict)
        out.col_names_dict = copy.copy(out.col_names_dict)
        return out

    def to(self, *args, **kwargs):
        def fn(x):
            if isinstance(x, dict):
                for key in x:
                    x[key] = x[key].to(*args, **kwargs)
            else:
                x = x.to(*args, **kwargs)
            return x

        return self._apply(fn)

    def cpu(self, *args, **kwargs):
        def fn(x):
            if isinstance(x, dict):
                for key in x:
                    x[key] = x[key].cpu(*args, **kwargs)
            else:
                x = x.cpu(*args, **kwargs)
            return x

        return self._apply(fn)

    def cuda(self, *args, **kwargs):
        def fn(x):
            if isinstance(x, dict):
                for key in x:
                    x[key] = x[key].cuda(*args, **kwargs)
            else:
                x = x.cuda(*args, **kwargs)
            return x

        return self._apply(fn)

    def _apply(self, fn: Callable[[TensorData], TensorData]) -> TensorFrame:
        out = copy.copy(self)
        out.feat_dict = {stype: fn(x) for stype, x in out.feat_dict.items()}
        return out
