from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from torch_frame.typing import TextTokenizationOutputs


@dataclass
class TextTokenizerConfig:
    text_tokenizer: Callable[[list[str]], TextTokenizationOutputs]
    batch_size: int | None = None
