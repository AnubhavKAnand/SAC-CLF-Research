"""
EuroSAT dataset loader with non-IID distribution across drones.
Uses Dirichlet allocation to create heterogeneous data partitions.
"""
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import numpy as np
from typing import Dict, List, Tuple
import os
import config as cfg


def get_eurosat_transforms():
    """Transforms for EuroSAT images."""
    train_transform = transforms.Compose([
        transforms.Resize((cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    return train_transform, test_transform


def download_eurosat(data_dir: str = './data') -> Tuple[Dataset, Dataset]:
    """Download EuroSAT and split into train/test."""
    train_transform, test_transform = get_eurosat_transforms()

    # EuroSAT via torchvision
    try:
        full_dataset = datasets.EuroSAT(
            root=data_dir, download=True, transform=train_transform
        )
    except Exception:
        # Fallback: generate synthetic data if download fails
        print("EuroSAT download failed. Using synthetic data for testing.")
        return _create_synthetic_dataset()

    # Split 80/20
    n = len(full_dataset)
    n_train = int(0.8 * n)
    n_test = n - n_train

    train_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset, [n_train, n_test],
        generator=torch.Generator().manual_seed(cfg.SEED)
    )

    # Re-wrap test with test transform
    test_dataset.dataset.transform = test_transform

    return train_dataset, test_dataset


def _create_synthetic_dataset():
    """Fallback synthetic dataset matching EuroSAT shape."""

    class SyntheticEuroSAT(Dataset):
        def __init__(self, num_samples: int, num_classes: int = 10, is_train: bool = True):
            self.num_samples = num_samples
            self.num_classes = num_classes
            self.targets = np.random.randint(0, num_classes, num_samples)
            self.is_train = is_train

        def __len__(self):
            return self.num_samples

        def __getitem__(self, idx):
            # Random image tensor
            img = torch.randn(3, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)
            label = int(self.targets[idx])
            return img, label

    train = SyntheticEuroSAT(5000, is_train=True)
    test = SyntheticEuroSAT(1000, is_train=False)
    return train, test


def dirichlet_partition(dataset, num_drones: int,
                        alpha: float = 0.5,
                        seed: int = cfg.SEED) -> Dict[int, List[int]]:
    """
    Non-IID partition using Dirichlet distribution.
    alpha controls heterogeneity:
    - alpha → 0: highly non-IID (each drone gets ~1 class)
    - alpha → ∞: IID (each drone gets uniform classes)
    """
    rng = np.random.default_rng(seed)

    # Get labels
    if hasattr(dataset, 'targets'):
        labels = np.array(dataset.targets)
    elif hasattr(dataset, 'dataset') and hasattr(dataset.dataset, 'targets'):
        # For Subset
        indices = dataset.indices if hasattr(dataset, 'indices') else range(len(dataset))
        labels = np.array(dataset.dataset.targets)[indices]
    else:
        # Fallback: iterate
        labels = np.array([dataset[i][1] for i in range(len(dataset))])

    num_classes = len(np.unique(labels))
    drone_indices = {i: [] for i in range(num_drones)}

    for c in range(num_classes):
        class_indices = np.where(labels == c)[0]
        rng.shuffle(class_indices)

        # Dirichlet proportions for this class
        proportions = rng.dirichlet(np.full(num_drones, alpha))
        proportions = (proportions * len(class_indices)).astype(int)

        # Fix rounding
        diff = len(class_indices) - proportions.sum()
        proportions[rng.integers(num_drones)] += diff

        # Assign indices to drones
        start = 0
        for drone_id in range(num_drones):
            end = start + proportions[drone_id]
            drone_indices[drone_id].extend(class_indices[start:end].tolist())
            start = end

    return drone_indices


def create_drone_dataloaders(
    train_dataset: Dataset,
    num_drones: int = cfg.NUM_DRONES,
    batch_size: int = cfg.LOCAL_BATCH_SIZE,
    alpha: float = 0.5,
) -> Tuple[Dict[int, DataLoader], DataLoader]:
    """
    Create per-drone data loaders (non-IID) and test loader.
    Returns: (drone_loaders, test_loader)
    """
    # Partition training data
    drone_indices = dirichlet_partition(train_dataset, num_drones, alpha=alpha)

    drone_loaders = {}
    for drone_id, indices in drone_indices.items():
        if len(indices) > 0:
            subset = Subset(train_dataset, indices)
            drone_loaders[drone_id] = DataLoader(
                subset, batch_size=batch_size, shuffle=True, drop_last=False
            )
        else:
            # Empty loader — this drone has no data
            drone_loaders[drone_id] = None

    return drone_loaders
