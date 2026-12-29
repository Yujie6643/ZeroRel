from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from typing import Union

import pandas as pd
import torch
from torch import Tensor

from torch_frame.data.multi_embedding_tensor import MultiEmbeddingTensor
from torch_frame.data.multi_nested_tensor import MultiNestedTensor

WITH_PT20 = int(torch.__version__.split(".")[0]) >= 2
WITH_PT24 = WITH_PT20 and int(torch.__version__.split(".")[1]) >= 4


class NAStrategy(Enum):
    MEAN = "mean"
    MOST_FREQUENT = "most_frequent"
    ZEROS = "zeros"
    OLDEST_TIMESTAMP = "oldest_timestamp"
    NEWEST_TIMESTAMP = "newest_timestamp"
    MEDIAN_TIMESTAMP = "median_timestamp"

    @property
    def is_categorical_strategy(self) -> bool:
        return self == NAStrategy.MOST_FREQUENT

    @property
    def is_multicategorical_strategy(self) -> bool:
        return self == NAStrategy.ZEROS

    @property
    def is_numerical_strategy(self) -> bool:
        return self in [NAStrategy.MEAN, NAStrategy.ZEROS]

    @property
    def is_timestamp_strategy(self) -> bool:
        return self in [
            NAStrategy.NEWEST_TIMESTAMP,
            NAStrategy.OLDEST_TIMESTAMP,
            NAStrategy.MEDIAN_TIMESTAMP,
        ]


Series = pd.Series
DataFrame = pd.DataFrame
IndexSelectType = Union[int, list[int], range, slice, Tensor]
ColumnSelectType = Union[str, list[str]]
TextTokenizationMapping = Mapping[str, Tensor]
TextTokenizationOutputs = Union[list[TextTokenizationMapping], TextTokenizationMapping]
TensorData = Union[Tensor, MultiNestedTensor, MultiEmbeddingTensor, dict[str, MultiNestedTensor]]
