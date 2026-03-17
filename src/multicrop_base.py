"""
multicrop_base.py
Shared infrastructure for multi-crop continual learning datasets.

Contains:
  - TaskSubset: index-based subset for continual learning task splits
  - PILRandomGaussianBlur, get_color_distortion: augmentation primitives
  - BaseMultiCropDataset: abstract base handling transforms and __getitem__
"""

import random
import numpy as np
from abc import ABC, abstractmethod
from PIL import ImageFilter

from torch.utils.data import Dataset
from torchvision import transforms


# ------------------------------------------------------------------
# Task subset (shared across all datasets)
# ------------------------------------------------------------------
class TaskSubset(Dataset):
    """Index-based subset that returns only the multi-crop views (no label)."""

    def __init__(self, base_dataset, selected_indices):
        self.base_dataset = base_dataset
        self.selected_indices = selected_indices

    def __len__(self):
        return len(self.selected_indices)

    def __getitem__(self, i):
        return self.base_dataset[self.selected_indices[i]][0]


# ------------------------------------------------------------------
# Augmentation primitives
# ------------------------------------------------------------------
class PILRandomGaussianBlur:
    """Random Gaussian blur (SimCLR-style)."""

    def __init__(self, p=0.5, radius_min=0.1, radius_max=2.0):
        self.prob = p
        self.radius_min = radius_min
        self.radius_max = radius_max

    def __call__(self, img):
        if np.random.rand() > self.prob:
            return img
        return img.filter(
            ImageFilter.GaussianBlur(
                radius=random.uniform(self.radius_min, self.radius_max)
            )
        )


def get_color_distortion(s=1.0):
    """Color jitter + random grayscale (SimCLR/SwAV-style)."""
    color_jitter = transforms.ColorJitter(0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s)
    return transforms.Compose([
        transforms.RandomApply([color_jitter], p=0.8),
        transforms.RandomGrayscale(p=0.2),
    ])


# ------------------------------------------------------------------
# Transform builders
# ------------------------------------------------------------------
def build_train_transforms(size_crops, nmb_crops, min_scale_crops, max_scale_crops,
                           mean, std, pre_resize=None):
    """Build list of multi-crop training transforms.
    
    Args:
        pre_resize: optional int, e.g. 256 for Food-101. If set, Resize(pre_resize)
                    is prepended before RandomResizedCrop.
    """
    color_transform = [get_color_distortion(), PILRandomGaussianBlur()]
    trans = []
    for i in range(len(size_crops)):
        steps = []
        if pre_resize is not None:
            steps.append(transforms.Resize(pre_resize))
        steps.extend([
            transforms.RandomResizedCrop(
                size_crops[i],
                scale=(min_scale_crops[i], max_scale_crops[i]),
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.Compose(color_transform),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
        trans.extend([transforms.Compose(steps)] * nmb_crops[i])
    return trans


def build_eval_transforms(biggest_crop, mean, std, pre_resize=None):
    """Build a single deterministic eval transform."""
    steps = []
    if pre_resize is not None:
        steps.append(transforms.Resize(pre_resize))
    else:
        steps.append(transforms.Resize(biggest_crop))
    steps.extend([
        transforms.CenterCrop(biggest_crop),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return [transforms.Compose(steps)]


# ------------------------------------------------------------------
# Base multi-crop dataset
# ------------------------------------------------------------------
class BaseMultiCropDataset(Dataset, ABC):
    """Abstract base for multi-crop continual learning datasets.

    Subclasses must implement:
        _load_dataset()  -> sets self.dataset and self.indices
        _get_image_label(real_idx) -> (PIL.Image, int)
    """

    def __init__(
        self,
        size_crops,
        nmb_crops,
        min_scale_crops,
        max_scale_crops,
        *,
        train=True,
        val=False,
        CICL=True,
        return_index=False,
    ):
        super().__init__()
        self.train = train
        self.val = val
        self.CICL = CICL
        self.return_index = return_index

        assert len(size_crops) == len(nmb_crops)
        assert len(min_scale_crops) == len(nmb_crops)
        assert len(max_scale_crops) == len(nmb_crops)

        self.biggest_crop = size_crops[0]
        self._crop_args = dict(
            size_crops=size_crops,
            nmb_crops=nmb_crops,
            min_scale_crops=min_scale_crops,
            max_scale_crops=max_scale_crops,
        )

        # Subclass must call _init_transforms() after setting self.mean, self.std,
        # and optionally self.pre_resize.
        self.trans = None

    def _init_transforms(self):
        """Build transforms from crop args + dataset-specific mean/std."""
        mean = self.mean
        std = self.std
        pre_resize = getattr(self, "pre_resize", None)

        if self.train and not self.val:
            self.trans = build_train_transforms(
                **self._crop_args, mean=mean, std=std, pre_resize=pre_resize,
            )
        else:
            self.trans = build_eval_transforms(
                self.biggest_crop, mean=mean, std=std, pre_resize=pre_resize,
            )

    @abstractmethod
    def _get_image_label(self, real_idx):
        """Return (PIL.Image, int_label) for the given raw dataset index."""
        ...

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        real_idx = int(self.indices[index])
        image, label = self._get_image_label(real_idx)

        multi_crops = [t(image) for t in self.trans]

        if self.return_index:
            return real_idx, multi_crops
        if self.CICL:
            if self.train and not self.val:
                return multi_crops, label
            else:
                return multi_crops[0], label
        return multi_crops
