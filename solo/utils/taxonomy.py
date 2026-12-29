"""Class -> taxonomy label maps used by TaxCL."""

import torch

# CIFAR-100 fine label -> coarse (superclass) label, checked against the coarse_labels
# shipped in the official cifar-100-python archive.
CIFAR100_COARSE = [
    4, 1, 14, 8, 0, 6, 7, 7, 18, 3,
    3, 14, 9, 18, 7, 11, 3, 9, 7, 11,
    6, 11, 5, 10, 7, 6, 13, 15, 3, 15,
    0, 11, 1, 10, 12, 14, 16, 9, 11, 5,
    5, 19, 8, 8, 15, 13, 14, 17, 18, 10,
    16, 4, 17, 4, 2, 0, 17, 4, 18, 17,
    10, 3, 2, 12, 12, 16, 12, 1, 9, 19,
    2, 10, 0, 1, 16, 12, 9, 13, 15, 13,
    16, 19, 2, 4, 6, 19, 5, 5, 8, 19,
    18, 1, 2, 15, 6, 0, 17, 8, 14, 13,
]  # fmt: skip

TAXONOMIES = {"cifar100_coarse": CIFAR100_COARSE}


def taxonomy_tensor(name: str) -> torch.Tensor:
    if name not in TAXONOMIES:
        raise ValueError(f"Unknown taxonomy '{name}'. Available: {list(TAXONOMIES)}")
    return torch.tensor(TAXONOMIES[name], dtype=torch.long)
