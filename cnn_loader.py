import ast
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler


DEFAULT_DATA = Path(__file__).resolve().parent.parent / "project-data/deepsigio-radioml-201801a-new"
# DEFAULT_CLASSES = ["BPSK", "QPSK", "8PSK", "16QAM", "FM"]
DEFAULT_CLASSES = ["BPSK", "QPSK", "8PSK", "16QAM", "64QAM"]


def load_metadata(directory, classes):
    text = (directory / "classes.txt").read_text()
    names = ast.literal_eval(text.split("=", 1)[-1].strip())
    if len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError("Choose at least two distinct classes.")
    if not set(classes) <= set(names):
        raise ValueError(f"Unknown classes. Available: {names}")
    signals = np.load(directory / "signals.npy", mmap_mode="r")
    labels = np.load(directory / "labels.npy", mmap_mode="r")
    snrs = np.load(directory / "snrs.npy", mmap_mode="r").reshape(-1)
    if signals.ndim != 3 or signals.shape[1:] != (1024, 2):
        raise ValueError("Expected signals.npy with shape (N, 1024, 2).")
    if labels.shape != (len(signals), len(names)) or len(snrs) != len(signals):
        raise ValueError("Signal, one-hot label, and SNR shapes do not agree.")
    if not np.isfinite(snrs).all():
        raise ValueError("SNR values must be finite.")
    original = np.asarray(labels.argmax(axis=1))
    mapping = np.full(len(names), -1, dtype=np.int64)
    mapping[[names.index(name) for name in classes]] = np.arange(len(classes))
    return mapping[original], np.asarray(snrs), signals.shape


def split_by_class(labels):
    labels = np.asarray(labels).reshape(-1)
    return {cls: np.flatnonzero(labels == cls)
            for cls in np.unique(labels[labels >= 0])}


def split_by_snr(snrs, indices=None):
    snrs = np.asarray(snrs).reshape(-1)
    if indices is None:
        indices = np.arange(len(snrs))
    else:
        indices = np.asarray(indices, dtype=np.int64).reshape(-1)
    selected_snrs = snrs[indices]
    return {snr: indices[selected_snrs == snr] for snr in np.unique(selected_snrs)}


def split_indices(labels, snrs, samples_per_cell=512, guard=8, seed=42,
                  train_samples_per_cell=None):
    if samples_per_cell < 10 or guard < 0:
        raise ValueError("samples-per-cell must be >= 10 and guard must be >= 0.")
    if train_samples_per_cell is not None and train_samples_per_cell < 1:
        raise ValueError("train-samples-per-cell must be >= 1.")
    rng = np.random.default_rng(seed)
    train_rng = np.random.default_rng(seed)
    splits = [[], [], []]
    counts = []
    class_groups = split_by_class(labels)
    selected_indices = np.flatnonzero(np.asarray(labels).reshape(-1) >= 0)
    levels = np.unique(np.asarray(snrs).reshape(-1)[selected_indices])
    for cls, class_indices in class_groups.items():
        snr_groups = split_by_snr(snrs, class_indices)
        for snr in levels:
            indices = snr_groups.get(snr, np.empty(0, dtype=np.int64))
            usable = len(indices) - 2 * guard
            if usable < 5:
                raise ValueError(f"Too few samples for class {cls}, SNR {snr}.")
            a, b = int(usable * .6), int(usable * .2)
            groups = [indices[:a], indices[a + guard:a + guard + b],
                      indices[a + b + 2 * guard:]]
            caps = [int(samples_per_cell * .6), int(samples_per_cell * .2)]
            caps.append(samples_per_cell - sum(caps))
            for split_number, (split, group, cap) in enumerate(zip(splits, groups, caps)):
                selected = np.sort(rng.choice(group, min(cap, len(group)), replace=False))
                if split_number == 0 and train_samples_per_cell is not None:
                    target = min(train_samples_per_cell, len(group))
                    if target > len(selected):
                        remaining = np.setdiff1d(group, selected, assume_unique=True)
                        extra = train_rng.choice(remaining, target - len(selected), replace=False)
                        selected = np.sort(np.concatenate((selected, extra)))
                    elif target < len(selected):
                        selected = np.sort(train_rng.choice(selected, target, replace=False))
                split.append(selected)
            counts.append({"class_index": int(cls), "snr_db": float(snr),
                           "available": len(indices),
                           **{name: len(split[-1]) for name, split in
                               zip(("train", "validation", "test"), splits)}})
    if not counts:
        raise ValueError("No selected samples found.")
    return [np.concatenate(parts) for parts in splits], counts


def snr_balanced_sampler(indices, labels, snrs, boundary=0, low_fraction=.5, seed=42):
    if not np.isfinite(boundary):
        raise ValueError("SNR balance boundary must be finite.")
    if not np.isfinite(low_fraction) or not 0 < low_fraction < 1:
        raise ValueError("SNR low fraction must be strictly between 0 and 1.")
    indices = np.asarray(indices, dtype=np.int64)
    selected_labels = np.asarray(labels)[indices]
    selected_snrs = np.asarray(snrs).reshape(-1)[indices]
    classes = np.unique(selected_labels)
    if not len(classes) or np.any(classes < 0):
        raise ValueError("Balanced sampling needs nonempty, selected-class training indices.")
    weights = np.zeros(len(indices), dtype=np.float64)
    for band, fraction in ((selected_snrs <= boundary, low_fraction),
                           (selected_snrs > boundary, 1 - low_fraction)):
        for cls in classes:
            mask = band & (selected_labels == cls)
            count = int(mask.sum())
            if not count:
                raise ValueError(
                    f"Balanced sampling needs class {cls} on both sides of {boundary:g} dB.")
            weights[mask] = fraction / (len(classes) * count)
    return WeightedRandomSampler(torch.from_numpy(weights), len(indices), replacement=True,
                                 generator=torch.Generator().manual_seed(seed))


def filter_indices_by_snr(indices, snrs, snr_min=None, snr_max=None):
    for bound in (snr_min, snr_max):
        if bound is not None and not np.isfinite(bound):
            raise ValueError("SNR bounds must be finite.")
    if snr_min is not None and snr_max is not None and snr_min > snr_max:
        raise ValueError("snr-min must be <= snr-max.")
    indices = np.asarray(indices, dtype=np.int64).reshape(-1)
    values = np.asarray(snrs).reshape(-1)[indices]
    mask = np.ones(len(indices), dtype=bool)
    if snr_min is not None:
        mask &= values >= snr_min
    if snr_max is not None:
        mask &= values <= snr_max
    return indices[mask]


class IQDataset(Dataset):
    def __init__(self, path, indices, labels, snrs):
        self.path = str(path)
        self.indices = indices
        self.labels = labels
        self.snrs = snrs
        self.signals = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        if self.signals is None:
            self.signals = np.load(self.path, mmap_mode="r")
        index = self.indices[item]
        x = np.array(self.signals[index].T, dtype=np.float32, copy=True)
        x /= np.sqrt(np.maximum(np.mean(np.sum(x * x, axis=0)), 1e-12))
        return torch.from_numpy(x), int(self.labels[index]), float(self.snrs[index])
