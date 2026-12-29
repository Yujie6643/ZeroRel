from __future__ import annotations

from collections import Counter, defaultdict
from typing import TypeVar

import torch
from torch import Tensor

import torch_frame
from torch_frame.data.multi_embedding_tensor import MultiEmbeddingTensor
from torch_frame.data.multi_nested_tensor import MultiNestedTensor
from torch_frame.data.tensor_frame import TensorFrame
from torch_frame.typing import TensorData

T = TypeVar(
    "T", TensorFrame, Tensor, MultiEmbeddingTensor, MultiNestedTensor, dict[str, MultiNestedTensor]
)
TD = TypeVar("TD", Tensor, MultiEmbeddingTensor, MultiNestedTensor, dict[str, MultiNestedTensor])


def cat(lst: list[T], dim: int) -> T:
    if isinstance(lst[0], TensorFrame):
        return _cat_tensor_frame(lst, dim=dim)
    else:
        return _cat_tensor_data(lst, dim=dim)


def _cat_tensor_data(td_list: list[TD], dim: int) -> TD:
    if len(td_list) == 0:
        raise ValueError("Cannot concatenate an empty list.")
    elif len(td_list) == 1:
        return td_list[0]
    else:
        for td in td_list:
            if not isinstance(td, td_list[0].__class__):
                raise RuntimeError(
                    f"The TensorData to be concatenated must be of the same type, got {td.__class__}  and {td_list[0].__class__}."
                )
        td = td_list[0]
        if isinstance(td, Tensor):
            return torch.cat(td_list, dim=dim)
        elif isinstance(td, MultiEmbeddingTensor):
            return MultiEmbeddingTensor.cat(td_list, dim=dim)
        elif isinstance(td, MultiNestedTensor):
            return MultiNestedTensor.cat(td_list, dim=dim)
        elif isinstance(td, dict):
            result = {}
            for name in td.keys():
                result[name] = MultiNestedTensor.cat(
                    [td_dict[name] for td_dict in td_list], dim=dim
                )
            return result
        else:
            raise NotImplementedError(f"Concatenation not implemented for {type(td)}")


def _cat_tensor_frame(tf_list: list[TensorFrame], dim: int) -> TensorFrame:
    if len(tf_list) == 0:
        raise RuntimeError("Cannot concatenate an empty list of tensor frames.")
    if dim == 0:
        return _cat_row(tf_list)
    elif dim == 1:
        return _cat_col(tf_list)
    else:
        raise ValueError(f"Unsupported concatenation dim={dim}.")


def _cat_helper(tf_list: list[TensorFrame], dim: int) -> dict[torch_frame.stype, TensorData]:
    feat_list_dict: dict[torch_frame.stype, list[TensorData]] = defaultdict(list)
    for tf in tf_list:
        for stype, feat in tf.feat_dict.items():
            feat_list_dict[stype].append(feat)
    feat_dict: dict[torch_frame.stype, TensorData] = {}
    for stype, feat_list in feat_list_dict.items():
        feat_dict[stype] = _cat_tensor_data(feat_list, dim=dim)
    return feat_dict


def _cat_row(tf_list: list[TensorFrame]) -> TensorFrame:
    col_names_dict = tf_list[0].col_names_dict
    for tf in tf_list[1:]:
        if tf.col_names_dict != col_names_dict:
            raise RuntimeError(
                f"Cannot perform cat(..., dim=0) since col_names_dict's of given tensor frames do not match (expect all {col_names_dict})."
            )
    return TensorFrame(
        feat_dict=_cat_helper(tf_list, dim=0), col_names_dict=tf_list[0].col_names_dict
    )


def _get_duplicates(lst: list[str]) -> list[str]:
    count = Counter(lst)
    return [item for item, count in count.items() if count > 1]


def _cat_col(tf_list: list[TensorFrame]) -> TensorFrame:
    col_names_dict: dict[torch_frame.stype, list[str]] = defaultdict(list)
    for tf in tf_list:
        for stype in tf.col_names_dict.keys():
            col_names_dict[stype].extend(tf.col_names_dict[stype])
    for stype, col_names in col_names_dict.items():
        duplicates = _get_duplicates(col_names)
        if len(duplicates) > 0:
            raise RuntimeError(
                f"Cannot perform cat(..., dim=1) since {stype} contains duplicated column names: {duplicates}."
            )
    return TensorFrame(feat_dict=_cat_helper(tf_list, dim=1), col_names_dict=col_names_dict)
