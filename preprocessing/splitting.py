"""Step 2: reproducible train / val / test split (done before learning anything from the data)."""
import random


def split_pairs(pairs, ratios=(0.8, 0.1, 0.1), seed=42):
    """Shuffle with a fixed seed and split into {'train', 'val', 'test'}."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"split ratios must sum to 1, got {ratios}")
    indices = list(range(len(pairs)))
    random.Random(seed).shuffle(indices)

    n = len(pairs)
    n_val = int(n * ratios[1])
    n_test = int(n * ratios[2])
    n_train = n - n_val - n_test

    pick = lambda idx: [pairs[i] for i in idx]
    return {
        "train": pick(indices[:n_train]),
        "val": pick(indices[n_train:n_train + n_val]),
        "test": pick(indices[n_train + n_val:]),
    }
