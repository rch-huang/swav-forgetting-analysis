"""
multicroptinyimagenet.py
Tiny-ImageNet multi-crop dataset for SwAV continual learning.
Selects 100 of 200 classes and remaps labels to 0..99.
"""

import numpy as np
from torchvision import datasets

from .multicrop_base import BaseMultiCropDataset, TaskSubset  # noqa: F401


class MultiCropDataset(BaseMultiCropDataset):

    # ImageNet channel statistics
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    def __init__(
        self,
        size_crops,
        nmb_crops,
        min_scale_crops,
        max_scale_crops,
        *,
        CICL=True,
        return_index=False,
        train=True,
        val=False,
        val_size=5000,
        seed=0,
        num_used_classes=100,
        num_tasks=10,
        folderized_train_dir='/Scratch/repository/rh539/tiny-imagenet-200/train_foldered',
        folderized_val_dir='/Scratch/repository/rh539/tiny-imagenet-200/val_foldered',
        selected_100classes_out_of_200_for_tinyimagenet=None,
        class_map=None,
    ):
        super().__init__(
            size_crops, nmb_crops, min_scale_crops, max_scale_crops,
            train=train, val=val, CICL=CICL, return_index=return_index,
        )

        # --- Load underlying ImageFolder ---
        data_root = folderized_train_dir if train else folderized_val_dir
        self.dataset = datasets.ImageFolder(root=data_root, transform=None)

        # --- Select 100 of 200 classes ---
        if selected_100classes_out_of_200_for_tinyimagenet is None:
            rng = np.random.RandomState(seed)
            all_cls = np.arange(len(self.dataset.classes))
            selected_100classes_out_of_200_for_tinyimagenet = sorted(
                rng.choice(all_cls, size=num_used_classes, replace=False).tolist()
            )
        self.selected_100classes_out_of_200_for_tinyimagenet = selected_100classes_out_of_200_for_tinyimagenet

        # --- Filter indices to active classes ---
        active = set(selected_100classes_out_of_200_for_tinyimagenet)
        self.indices = np.array(
            [i for i, (_, y) in enumerate(self.dataset.samples) if y in active],
            dtype=np.int64,
        )

        # --- Optional val subsample ---
        if val:
            rng = np.random.RandomState(seed)
            rng.shuffle(self.indices)
            self.indices = self.indices[:val_size]

        # --- Class remapping: original label -> 0..99 ---
        if class_map is None:
            self.class_map = {
                old: new for new, old in enumerate(selected_100classes_out_of_200_for_tinyimagenet)
            }
        else:
            self.class_map = class_map

        self._init_transforms()

    def full_selected_labels(self):
        """Return remapped labels (0..99) for all samples in self.indices."""
        raw_labels = [self.dataset.samples[i][1] for i in self.indices]
        return np.array([self.class_map[y] for y in raw_labels])

    def _get_image_label(self, real_idx):
        image, label = self.dataset[real_idx]
        if self.class_map is not None:
            label = self.class_map[label]
        return image, label
