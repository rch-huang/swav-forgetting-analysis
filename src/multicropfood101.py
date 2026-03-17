"""
multicropfood101.py
Food-101 multi-crop dataset for SwAV continual learning.
Uses HuggingFace datasets; keeps only classes 0..99.
"""

import numpy as np
from datasets import load_dataset

from .multicrop_base import BaseMultiCropDataset, TaskSubset  # noqa: F401


class MultiCropDataset(BaseMultiCropDataset):

    # ImageNet channel statistics
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    pre_resize = 256  # Food-101 images are large; resize before crop

    def __init__(
        self,
        size_crops,
        nmb_crops,
        min_scale_crops,
        max_scale_crops,
        *,
        train=True,
        val=False,
        val_size=5000,
        CICL=True,
        return_index=False,
        seed=0,
    ):
        super().__init__(
            size_crops, nmb_crops, min_scale_crops, max_scale_crops,
            train=train, val=val, CICL=CICL, return_index=return_index,
        )

        # --- Load from HuggingFace ---
        split = "train" if train else "validation"
        self.dataset = load_dataset(
            "ethz/food101", split=split,
            cache_dir="/Scratch/repository/rh539/hf",
        )

        # --- Keep only classes 0..99 ---
        labels = np.asarray(self.dataset["label"])
        self.indices = np.where(labels < 100)[0].astype(np.int64)

        # --- Optional val subsample (balanced per class) ---
        if val:
            rng = np.random.RandomState(seed)
            rng.shuffle(self.indices)
            filtered_labels = labels[self.indices]
            num_per_class = val_size // 100

            selected = []
            for c in range(100):
                pos = np.where(filtered_labels == c)[0]
                selected.append(pos[:num_per_class])
            self.indices = self.indices[np.concatenate(selected)]

        self._init_transforms()

    def _get_image_label(self, real_idx):
        sample = self.dataset[real_idx]
        return sample["image"], sample["label"]
