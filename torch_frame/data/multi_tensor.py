from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any, Callable, TypeVar

import torch
from torch import Tensor

T = TypeVar("T", int, Tensor)


class _MultiTensor:
    ndim = 3

    def __init__(self, num_rows: int, num_cols: int, values: Tensor, offset: Tensor) -> None:
        self.num_rows = num_rows
        self.num_cols = num_cols
        self.values = values
        self.offset = offset
        self.validate()

    def validate(self) -> None:
        pass

    def to_dict(self) -> dict[str, int | Tensor]:
        return {
            "num_rows": self.num_rows,
            "num_cols": self.num_cols,
            "values": self.values,
            "offset": self.offset,
        }

    def __setitem__(self, index: Any, values: Any) -> None:
        raise RuntimeError(
            f"Setting values is not currently supported by {self.__class__.__name__}."
        )

    def __repr__(self) -> str:
        return " ".join(
            [
                f"{self.__class__.__name__}(num_rows={self.num_rows},",
                f"num_cols={self.num_cols},",
                f"device='{self.device}')",
            ]
        )

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.num_rows, self.num_cols, -1)

    def size(self, dim: int) -> int:
        dim = self._normalize_dim(dim)
        if dim == 0:
            return self.num_rows
        elif dim == 1:
            return self.num_cols
        assert False, "Should not reach here."

    def dim(self) -> int:
        return self.ndim

    def __len__(self) -> int:
        return self.num_rows

    @property
    def device(self) -> torch.device:
        return self.values.device

    @property
    def dtype(self) -> torch.dtype:
        return self.values.dtype

    def is_floating_point(self) -> bool:
        return self.values.is_floating_point()

    def clone(self) -> _MultiTensor:
        return self.__class__(
            self.num_rows, self.num_cols, self.values.clone(), self.offset.clone()
        )

    def to(self, *args, **kwargs):
        return self._apply(lambda x: x.to(*args, **kwargs))

    def cpu(self, *args, **kwargs):
        return self._apply(lambda x: x.cpu(*args, **kwargs))

    def cuda(self, *args, **kwargs):
        return self._apply(lambda x: x.cuda(*args, **kwargs))

    def _apply(self, fn: Callable[[Tensor], Tensor]) -> _MultiTensor:
        out = copy.copy(self)
        out.values = fn(out.values)
        out.offset = fn(out.offset)
        return out

    @classmethod
    def _normalize_dim(cls, dim: int) -> int:
        if dim < 0:
            dim = dim + cls.ndim
        if dim == 2:
            raise IndexError(f"{cls.__name__} does not have a fixed length on the thirddimension.")
        if dim not in [0, 1]:
            raise IndexError(
                f"Dimension out of range (expected to be in range of [-2, 1], but got {dim}."
            )
        return dim

    def _normalize_index(self, index: T, dim: int, check_out_of_bounds: bool = True) -> T:
        dim = self._normalize_dim(dim)
        max_entries = self.num_rows if dim == 0 else self.num_cols
        if isinstance(index, int):
            if index < 0:
                index = index + max_entries
            if index < 0 or (check_out_of_bounds and index >= max_entries):
                raise IndexError(
                    f"index {index} is out of bounds for dimension {dim} with size {max_entries}"
                )
        elif isinstance(index, Tensor):
            assert index.dim() == 1
            if index.dtype == torch.bool:
                assert index.numel() == max_entries
                index = index.nonzero().flatten()
            else:
                neg_mask = index < 0
                if neg_mask.any():
                    index = index.clone()
                    index[neg_mask] += max_entries
                if (
                    index.numel() > 0
                    and check_out_of_bounds
                    and (index.min() < 0 or index.max() >= max_entries)
                ):
                    raise IndexError(
                        f"index is out of bounds for dimension {dim} with size {max_entries}"
                    )
        return index

    @classmethod
    def allclose(
        cls, tensor1: _MultiTensor, tensor2: _MultiTensor, equal_nan: bool = False
    ) -> bool:
        if tensor1.shape != tensor2.shape:
            return False
        if tensor1.values.shape != tensor2.values.shape:
            return False
        if not torch.allclose(tensor1.values, tensor2.values, equal_nan=equal_nan):
            return False
        if tensor1.offset.shape != tensor2.offset.shape:
            return False
        if not torch.allclose(tensor1.offset, tensor2.offset, equal_nan=equal_nan):
            return False
        return True

    def __getitem__(self, index: Any) -> _MultiTensor | Tensor:
        if isinstance(index, tuple):
            assert len(index) == 2
            if all((isinstance(idx, int) for idx in index)):
                return self._get_value(index[0], index[1])
            else:
                out = self
                for dim, idx in enumerate(index):
                    out = out.select(idx, dim)
                return out
        else:
            return self.select(index, dim=0)

    def _get_value(self, row: int, col: int) -> Tensor:
        raise NotImplementedError

    def index_select(self, index: Tensor, dim: int) -> _MultiTensor:
        dim = self._normalize_dim(dim)
        idx = self._normalize_index(index, dim=dim)
        if dim == 0:
            return self._row_index_select(idx)
        elif dim == 1:
            return self._col_index_select(idx)
        assert False, "Should not reach here."

    def _row_index_select(self, index: Tensor) -> _MultiTensor:
        raise NotImplementedError

    def _col_index_select(self, index: Tensor) -> _MultiTensor:
        raise NotImplementedError

    def _slice(self, index: slice, dim: int) -> _MultiTensor:
        dim = self._normalize_dim(dim)
        num_data = self.num_rows if dim == 0 else self.num_cols
        if index.step is not None and index.step > 1:
            idx = torch.tensor(range(num_data)[index], device=self.device, dtype=torch.long)
            return self.index_select(idx, dim=dim)
        else:
            start_idx: int = self._normalize_index(
                index.start or 0, dim=dim, check_out_of_bounds=False
            )
            end_idx: int = self._normalize_index(
                index.stop if index.stop is not None else num_data,
                dim=dim,
                check_out_of_bounds=False,
            )
            return self.narrow(dim=dim, start=start_idx, length=end_idx - start_idx)

    def narrow(self, dim: int, start: int, length: int) -> _MultiTensor:
        assert start >= 0
        dim = self._normalize_dim(dim)
        num_data = self.num_rows if dim == 0 else self.num_cols
        if start == 0 and start + length >= num_data:
            return self
        elif length <= 0:
            return self._empty(dim)
        elif dim == 0:
            return self._row_narrow(start, length)
        elif dim == 1:
            return self._col_narrow(start, length)
        assert False, "Should not reach here."

    def _row_narrow(self, start: int, length: int) -> _MultiTensor:
        raise NotImplementedError

    def _col_narrow(self, start: int, length: int) -> _MultiTensor:
        raise NotImplementedError

    def _empty(self, dim: int) -> _MultiTensor:
        raise NotImplementedError

    def select(self, index: int | Tensor | Sequence[int] | slice | range, dim: int) -> _MultiTensor:
        dim = self._normalize_dim(dim)
        if isinstance(index, int):
            return self._single_index_select(index, dim=dim)
        elif isinstance(index, slice):
            return self._slice(index, dim=dim)
        elif isinstance(index, Tensor) and index.ndim == 1:
            return self.index_select(index, dim=dim)
        elif isinstance(index, (list, range)):
            return self.index_select(
                torch.tensor(index, dtype=torch.long, device=self.device), dim=dim
            )
        assert False, "Should not reach here."

    def _single_index_select(self, index: int, dim: int) -> _MultiTensor:
        raise NotImplementedError

    def fillna_col(self, col_index: int, fill_value: int | float | Tensor):
        raise NotImplementedError


def _batched_arange(count: Tensor) -> tuple[Tensor, Tensor]:
    ptr = count.new_zeros(count.numel() + 1)
    torch.cumsum(count, dim=0, out=ptr[1:])
    batch = torch.arange(count.numel(), device=count.device).repeat_interleave(
        count, output_size=ptr[-1]
    )
    arange = torch.arange(batch.numel(), device=count.device)
    arange -= ptr[batch]
    return (batch, arange)
