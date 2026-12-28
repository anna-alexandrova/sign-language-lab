
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class ASLFingerspellingDataset(Dataset):

    def __init__(self, images, targets, transform=None):
        self.images = images
        self.targets = targets
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        target = int(self.targets[idx])

        if self.transform is not None:
            image = self.transform(image)

        return image, target


def load_datasets(project_root, transform=None):

    data_dir = Path(project_root) / 'data'

    train_df = pd.read_csv(data_dir / 'raw' / 'sign_mnist_train.csv')
    test_df = pd.read_csv(data_dir / 'raw' / 'sign_mnist_test.csv')

    mapping = pd.read_csv(data_dir / 'processed' / 'label_mapping.csv')

    label_to_idx = dict(zip(
        mapping['original_label'],
        mapping['class_index']
    ))

    splits = np.load(data_dir / 'processed' / 'split_indices.npz')

    train_indices = splits['train_indices']
    val_indices = splits['val_indices']

    train_images = train_df.drop(columns='label').to_numpy(
        dtype=np.uint8,
        copy=True
    ).reshape(-1, 28, 28)

    test_images = test_df.drop(columns='label').to_numpy(
        dtype=np.uint8,
        copy=True
    ).reshape(-1, 28, 28)

    y_train = train_df['label'].map(label_to_idx).to_numpy(dtype=np.int64)
    y_test = test_df['label'].map(label_to_idx).to_numpy(dtype=np.int64)

    if transform is None:
        stats = np.load(
            data_dir / 'processed' / 'normalization_stats.npz'
        )

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(float(stats['mean']),),
                std=(float(stats['std']),)
            )
        ])

    return (
        ASLFingerspellingDataset(
            train_images[train_indices],
            y_train[train_indices],
            transform
        ),
        ASLFingerspellingDataset(
            train_images[val_indices],
            y_train[val_indices],
            transform
        ),
        ASLFingerspellingDataset(
            test_images,
            y_test,
            transform
        )
    )


def make_dataloaders(datasets, batch_size=128, random_state=42):

    generator = torch.Generator().manual_seed(random_state)

    return tuple(
        DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(idx == 0),
            num_workers=0,
            generator=generator if idx == 0 else None
        )
        for idx, dataset in enumerate(datasets)
    )
