from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from torch import Tensor


@dataclass
class TextEmbedderConfig:
    text_embedder: Callable[[list[str]], Tensor]
    batch_size: int | None = None
