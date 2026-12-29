from abc import ABC, abstractmethod

from torch import Tensor
from torch.nn import Module

from torch_frame import TensorFrame


class FeatureEncoder(Module, ABC):
    @abstractmethod
    def forward(self, tf: TensorFrame) -> tuple[Tensor, list[str]]:
        raise NotImplementedError
