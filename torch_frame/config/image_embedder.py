from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable

from PIL import Image
from torch import Tensor


class ImageEmbedder(ABC):
    def __init__(self, *args, **kwargs):
        pass

    def forward_retrieve(self, path_to_images: list[str]) -> list[Image.Image]:
        images: list[Image.Image] = []
        for path_to_image in path_to_images:
            image = Image.open(path_to_image)
            images.append(image.copy())
            image.close()
        images = [image.convert("RGB") for image in images]
        return images

    @abstractmethod
    def forward_embed(self, images: list[Image.Image]) -> Tensor:
        raise NotImplementedError

    def __call__(self, path_to_images: list[str]) -> Tensor:
        images = self.forward_retrieve(path_to_images)
        return self.forward_embed(images)


@dataclass
class ImageEmbedderConfig:
    image_embedder: Callable[[list[str]], Tensor]
    batch_size: int | None = None
