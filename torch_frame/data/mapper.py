from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from tqdm import tqdm

from torch_frame.data.multi_embedding_tensor import MultiEmbeddingTensor
from torch_frame.data.multi_nested_tensor import MultiNestedTensor
from torch_frame.typing import Series, TensorData

NUM_MONTHS_PER_YEAR = 12
NUM_DAYS_PER_MONTH = 31
NUM_DAYS_PER_WEEK = 7
NUM_HOURS_PER_DAY = 24
NUM_MINUTES_PER_HOUR = 60
NUM_SECONDS_PER_MINUTE = 60


def _get_default_numpy_dtype() -> np.dtype:
    dtype = str(torch.get_default_dtype()).split(".")[-1]
    return np.dtype(dtype)


class TensorMapper(ABC):
    @abstractmethod
    def forward(self, ser: Series, *, device: torch.device | None = None) -> TensorData:
        raise NotImplementedError


class NumericalTensorMapper(TensorMapper):
    def forward(self, ser: Series, *, device: torch.device | None = None) -> Tensor:
        dtype = _get_default_numpy_dtype()
        value = ser.values.astype(dtype)
        return torch.from_numpy(value).to(device)


class CategoricalTensorMapper(TensorMapper):
    def __init__(self, categories: Iterable[Any]):
        super().__init__()
        self.categories: pd.Series = pd.Series(
            index=categories, data=pd.RangeIndex(0, len(categories)), name="index"
        )

    def forward(self, ser: Series, *, device: torch.device | None = None) -> Tensor:
        index = pd.merge(
            ser.rename("data"), self.categories, how="left", left_on="data", right_index=True
        )["index"].values
        index = torch.from_numpy(index).to(device)
        if index.is_floating_point():
            index[index.isnan()] = -1
        return index.to(torch.long)


class MultiCategoricalTensorMapper(TensorMapper):
    def __init__(self, categories: list[Any], sep: None | str = None):
        super().__init__()
        self.categories = categories
        self.sep = sep
        self.index = pd.Series(index=categories, data=pd.RangeIndex(0, len(categories)))
        self.index = pd.concat((self.index, pd.Series([-1], index=[-1])))

    @staticmethod
    def split_by_sep(row: str | Iterable | None, sep: None | str) -> set[Any]:
        if row is None or row is np.nan:
            return {-1}
        elif isinstance(row, str):
            assert sep is not None
            if row.strip() == "":
                return set()
            else:
                return {cat.strip() for cat in row.split(sep)}
        elif isinstance(row, Iterable):
            assert sep is None
            return set(row)
        else:
            raise ValueError(
                f"MulticategoricalTensorMapper only supports str or list types (got input: {row})"
            )

    def forward(self, ser: Series, *, device: torch.device | None = None) -> MultiNestedTensor:
        if ser.dtype != "object":
            raise ValueError("Multi-categorical types expect string as input")
        values = []
        original_index = ser.index
        ser = ser.apply(lambda row: MultiCategoricalTensorMapper.split_by_sep(row, sep=self.sep))
        ser = ser.explode()
        ser = pd.merge(
            ser.rename("data"),
            self.index.rename("index"),
            how="left",
            left_on="data",
            right_index=True,
        ).dropna()
        ser["index"] = ser["index"].astype("int64")
        values = torch.from_numpy(ser["index"].values)
        offset = ser.index.value_counts()
        offset = offset.reindex(original_index, fill_value=0)
        offset = pd.concat((pd.Series([0]), offset))
        offset = torch.from_numpy(offset.values)
        offset = torch.cumsum(offset, dim=0)
        return MultiNestedTensor(
            num_rows=len(original_index), num_cols=1, values=values, offset=offset
        )


class TimestampTensorMapper(TensorMapper):
    TIME_TO_INDEX = {
        "YEAR": 0,
        "MONTH": 1,
        "DAY": 2,
        "DAYOFWEEK": 3,
        "HOUR": 4,
        "MINUTE": 5,
        "SECOND": 6,
    }
    CYCLIC_VALUES_NORMALIZATION_CONSTANT = torch.tensor(
        [
            NUM_MONTHS_PER_YEAR,
            NUM_DAYS_PER_MONTH,
            NUM_DAYS_PER_WEEK,
            NUM_HOURS_PER_DAY,
            NUM_MINUTES_PER_HOUR,
            NUM_SECONDS_PER_MINUTE,
        ]
    )

    def __init__(self, format: str):
        super().__init__()
        self.format = format

    @staticmethod
    def to_tensor(ser: Series) -> Tensor:
        tensors = [
            torch.from_numpy(ser.dt.year.values).unsqueeze(1),
            torch.from_numpy(ser.dt.month.values - 1).unsqueeze(1),
            torch.from_numpy(ser.dt.day.values - 1).unsqueeze(1),
            torch.from_numpy(ser.dt.dayofweek.values).unsqueeze(1),
            torch.from_numpy(ser.dt.hour.values).unsqueeze(1),
            torch.from_numpy(ser.dt.minute.values).unsqueeze(1),
            torch.from_numpy(ser.dt.second.values).unsqueeze(1),
        ]
        stacked = torch.cat(tensors, dim=1)
        return torch.nan_to_num(stacked, nan=-1).to(torch.long)

    def forward(self, ser: Series, *, device: torch.device | None = None) -> Tensor:
        ser = pd.to_datetime(ser, format=self.format, errors="coerce")
        tensor = TimestampTensorMapper.to_tensor(ser)
        return tensor.to(device)


class EmbeddingTensorMapper(TensorMapper):
    def __init__(
        self, embedder: Callable[[list[Any]], Tensor] | None = None, batch_size: int | None = None
    ):
        super().__init__()
        self.embedder = embedder
        self.batch_size = batch_size

    def forward(self, ser: Series, *, device: torch.device | None = None) -> MultiEmbeddingTensor:
        if self.embedder is not None:
            ser = ser.astype(str)
            ser_list = ser.tolist()
            cpu_dtype = getattr(self.embedder, "dtype", torch.float32)
            if self.batch_size is None:
                values = self.embedder(ser_list).detach().cpu().to(cpu_dtype)
            else:
                values = None
                for i in tqdm(
                    range(0, len(ser_list), self.batch_size),
                    desc="Embedding raw data in mini-batch",
                ):
                    emb = self.embedder(ser_list[i : i + self.batch_size])
                    emb_cpu = emb.detach().cpu().to(cpu_dtype)
                    if values is None:
                        values = torch.empty(
                            (len(ser_list), *emb_cpu.shape[1:]), dtype=emb_cpu.dtype, device="cpu"
                        )
                    values[i : i + emb_cpu.size(0)] = emb_cpu
                    del emb_cpu
                    del emb
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                if values is None:
                    values = torch.empty((0, 0), dtype=cpu_dtype)
        else:
            dtype = _get_default_numpy_dtype()
            values = torch.from_numpy(np.stack(ser.values).astype(dtype))
        return MultiEmbeddingTensor(
            num_rows=len(ser), num_cols=1, values=values, offset=torch.tensor([0, len(values[0])])
        ).to(device)
