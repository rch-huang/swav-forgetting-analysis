"""
multicropcifar100.py
CIFAR-100 multi-crop dataset for SwAV continual learning.
"""

import numpy as np
from torchvision import datasets

from .multicrop_base import BaseMultiCropDataset, TaskSubset  # noqa: F401


class MultiCropDataset(BaseMultiCropDataset):

    # CIFAR-100 channel statistics
    mean = [0.5071, 0.4867, 0.4408]
    std = [0.2675, 0.2565, 0.2761]

    def __init__(
        self,
        size_crops,
        nmb_crops,
        min_scale_crops,
        max_scale_crops,
        *,
        size_dataset=-1,
        CICL=False,
        return_index=False,
        train=True,
        download=True,
    ):
        super().__init__(
            size_crops, nmb_crops, min_scale_crops, max_scale_crops,
            train=train, val=False, CICL=CICL, return_index=return_index,
        )

        self.dataset = datasets.CIFAR100(
            root='./', train=train, download=download, transform=None,
        )

        if size_dataset >= 0:
            self.indices = np.arange(min(size_dataset, len(self.dataset)))
        else:
            self.indices = np.arange(len(self.dataset))

        self._init_transforms()

    def _get_image_label(self, real_idx):
        return self.dataset[real_idx]  # (PIL.Image, int)
