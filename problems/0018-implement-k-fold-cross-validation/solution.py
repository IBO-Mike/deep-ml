import numpy as np
from typing import List, Tuple

def k_fold_cross_validation(n_samples: int, k: int = 5, shuffle: bool = True) -> List[Tuple[List[int], List[int]]]:
    """
    Return train/test index splits for k-fold cross-validation.

    Args:
        n_samples: Total number of samples in the dataset
        k: Number of folds
        shuffle: Whether to shuffle indices before splitting

    Returns:
        List of (train_indices, test_indices) tuples, where each is a list of ints
    """
    indices = np.arange(n_samples)
    if shuffle:
        np.random.shuffle(indices)

    folds = np.array_split(indices, k)

    splits = []
    for i in range(k):
        test_idx = folds[i].tolist()
        train_idx = np.concatenate(folds[:i] + folds[i + 1:]).tolist()
        splits.append((train_idx, test_idx))
    return splits