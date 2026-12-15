import ast
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

try:
    import h5py
except ImportError:
    h5py = None


DEFAULT_HDF5_FILENAME = "GOLD_XYZ_OSC.0001_1024.hdf5"
HDF5_SUFFIXES = (".hdf5", ".h5")

# Fixed RadioML 2018.01a modulation class order matching HDF5 column indices
# (consistent with classes-fixed.txt, classes-fixed.json, and train_eval_multistep.py).
FIXED_HDF5_CLASSES = [
    "OOK", "4ASK", "8ASK", "BPSK", "QPSK", "8PSK", "16PSK", "32PSK",
    "16APSK", "32APSK", "64APSK", "128APSK", "16QAM", "32QAM", "64QAM",
    "128QAM", "256QAM", "AM-SSB-WC", "AM-SSB-SC", "AM-DSB-WC", "AM-DSB-SC",
    "FM", "GMSK", "OQPSK",
]

_REPO_DIR = Path(__file__).resolve().parent
_DEFAULT_NPY_DATA = _REPO_DIR.parent / "project-data/deepsigio-radioml-201801a-new"
DEFAULT_DATA = (
    _DEFAULT_NPY_DATA
    if (_DEFAULT_NPY_DATA / "signals.npy").is_file()
    else (_REPO_DIR if (_REPO_DIR / DEFAULT_HDF5_FILENAME).is_file() else _DEFAULT_NPY_DATA)
)
# DEFAULT_CLASSES = ["BPSK", "QPSK", "8PSK", "16QAM", "FM"]
DEFAULT_CLASSES = ["BPSK", "QPSK", "8PSK", "16QAM", "64QAM"]


def _require_h5py():
    if h5py is None:
        raise ImportError("h5py is required to load HDF5 datasets. Install it with `pip install h5py`.")


def _parse_classes_txt(path):
    text = Path(path).read_text(encoding="utf-8")
    names = ast.literal_eval(text.split("=", 1)[-1].strip())
    if not isinstance(names, (list, tuple)) or not all(isinstance(n, str) for n in names):
        raise ValueError(f"Expected a list of class names in {path}.")
    return list(names)


def load_hdf5_classes(h5_path=None):
    """Return the fixed modulation class list for RadioML 2018.01a HDF5 data."""
    if h5_path is not None:
        base_dir = Path(h5_path)
        if base_dir.is_file() or base_dir.suffix.lower() in HDF5_SUFFIXES:
            base_dir = base_dir.parent
        fixed_json = base_dir / "classes-fixed.json"
        if fixed_json.is_file():
            names = json.loads(fixed_json.read_text(encoding="utf-8"))
            if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
                raise ValueError(f"Expected a JSON list of class names in {fixed_json}.")
            return names
        fixed_txt = base_dir / "classes-fixed.txt"
        if fixed_txt.is_file():
            return _parse_classes_txt(fixed_txt)
    return list(FIXED_HDF5_CLASSES)


def _find_hdf5_in_directory(directory):
    preferred = directory / DEFAULT_HDF5_FILENAME
    if preferred.is_file():
        return preferred
    matches = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in HDF5_SUFFIXES
    )
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = [p.name for p in matches]
        raise ValueError(
            f"Multiple HDF5 files found in {directory}: {names}. "
            "Pass the specific HDF5 file path."
        )
    return None


def _is_npy_directory(directory):
    return (
        (directory / "signals.npy").is_file()
        and (directory / "labels.npy").is_file()
        and (directory / "snrs.npy").is_file()
    )


def resolve_data_source(path):
    """Auto-identify whether `path` refers to an NPY or HDF5 RadioML dataset.

    Supports:
      - Directory containing signals.npy / labels.npy / snrs.npy (returns ('npy', dir))
      - Direct .npy file path such as .../signals.npy (returns ('npy', file))
      - Direct .hdf5 / .h5 file path (returns ('hdf5', file))
      - Directory containing an .hdf5 / .h5 file (returns ('hdf5', file))
      - Legacy `<data_dir>/signals.npy` path when `signals.npy` does not exist
        and `<data_dir>` is an HDF5 file or directory containing an HDF5 file.
    """
    target = Path(path)

    if target.is_dir():
        if _is_npy_directory(target):
            return "npy", target
        h5_file = _find_hdf5_in_directory(target)
        if h5_file is not None:
            return "hdf5", h5_file
        raise FileNotFoundError(
            f"No NPY dataset (signals.npy, labels.npy, snrs.npy) or HDF5 dataset "
            f"({', '.join(HDF5_SUFFIXES)}) found in {target}."
        )

    if target.is_file():
        suffix = target.suffix.lower()
        if suffix in HDF5_SUFFIXES:
            return "hdf5", target
        if suffix == ".npy":
            return "npy", target
        raise ValueError(f"Unsupported dataset file format: {target}")

    # Compatibility for callers (e.g. train_cnn.py) that pass `data_dir / "signals.npy"`
    if target.name == "signals.npy":
        parent = target.parent
        if parent.is_file() and parent.suffix.lower() in HDF5_SUFFIXES:
            return "hdf5", parent
        if parent.is_dir():
            h5_file = _find_hdf5_in_directory(parent)
            if h5_file is not None:
                return "hdf5", h5_file

    raise FileNotFoundError(f"Dataset path not found: {target}")


def detect_data_format(path):
    """Return 'npy' or 'hdf5' for the given dataset path."""
    data_format, _ = resolve_data_source(path)
    return data_format


def _build_class_mapping(names, classes):
    if len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError("Choose at least two distinct classes.")
    if not set(classes) <= set(names):
        raise ValueError(f"Unknown classes. Available: {names}")
    mapping = np.full(len(names), -1, dtype=np.int64)
    mapping[[names.index(name) for name in classes]] = np.arange(len(classes))
    return mapping


def load_metadata_npy(directory, classes):
    directory = Path(directory)
    if directory.is_file() and directory.suffix.lower() == ".npy":
        directory = directory.parent
    names = _parse_classes_txt(directory / "classes.txt")
    mapping = _build_class_mapping(names, classes)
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
    return mapping[original], np.array(snrs, copy=True), signals.shape


def load_metadata_hdf5(path, classes, chunk_size=65536):
    _require_h5py()
    data_format, resolved = resolve_data_source(path)
    if data_format != "hdf5":
        raise ValueError(f"Expected an HDF5 dataset path, got NPY dataset: {path}")
    names = load_hdf5_classes(resolved)
    mapping = _build_class_mapping(names, classes)

    with h5py.File(resolved, "r") as handle:
        missing = [key for key in ("X", "Y", "Z") if key not in handle]
        if missing:
            raise ValueError(f"HDF5 file {resolved} is missing required dataset(s): {missing}.")
        signals = handle["X"]
        labels_ds = handle["Y"]
        snrs_ds = handle["Z"]

        if signals.ndim != 3 or signals.shape[1:] != (1024, 2):
            raise ValueError(f"Expected HDF5 dataset 'X' with shape (N, 1024, 2), got {signals.shape}.")
        total = signals.shape[0]
        if labels_ds.shape != (total, len(names)):
            raise ValueError(
                f"HDF5 'Y' shape {labels_ds.shape} does not agree with {total} signals "
                f"and {len(names)} fixed classes."
            )
        if snrs_ds.shape[0] != total or snrs_ds.ndim not in (1, 2) or (snrs_ds.ndim == 2 and snrs_ds.shape[1] != 1):
            raise ValueError(f"HDF5 'Z' shape {snrs_ds.shape} does not agree with {total} signals.")

        mapped_labels = np.empty(total, dtype=np.int64)
        snrs = np.empty(total, dtype=snrs_ds.dtype)
        for start in range(0, total, chunk_size):
            end = min(start + chunk_size, total)
            y_chunk = labels_ds[start:end]
            z_chunk = snrs_ds[start:end]
            mapped_labels[start:end] = mapping[np.argmax(y_chunk, axis=1)]
            snrs[start:end] = z_chunk.reshape(-1)
        shape = signals.shape

    if not np.isfinite(snrs).all():
        raise ValueError("SNR values must be finite.")
    return mapped_labels, snrs, shape


def load_metadata(directory, classes):
    data_format, resolved = resolve_data_source(directory)
    if data_format == "hdf5":
        return load_metadata_hdf5(resolved, classes)
    return load_metadata_npy(resolved, classes)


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


def _normalize_iq_frame(frame):
    x = np.array(frame.T, dtype=np.float32, copy=True)
    x /= np.sqrt(np.maximum(np.mean(np.sum(x * x, axis=0)), 1e-12))
    return torch.from_numpy(x)


class IQDataset(Dataset):
    def __init__(self, path, indices, labels, snrs, data_format=None, dataset_key="X"):
        detected_format, resolved = resolve_data_source(path)
        if data_format is not None and data_format != detected_format:
            raise ValueError(
                f"Requested data_format='{data_format}', but {path} resolved to '{detected_format}'."
            )
        self.data_format = detected_format
        if self.data_format == "npy":
            resolved = resolved / "signals.npy" if resolved.is_dir() else resolved
        else:
            _require_h5py()
        self.path = str(resolved)
        self.dataset_key = dataset_key
        self.indices = indices
        self.labels = labels
        self.snrs = snrs
        self.signals = None
        self._h5file = None

    def _open_signals(self):
        if self.data_format == "hdf5":
            _require_h5py()
            self._h5file = h5py.File(self.path, "r")
            self.signals = self._h5file[self.dataset_key]
        else:
            self.signals = np.load(self.path, mmap_mode="r")

    def close(self):
        if self._h5file is not None:
            try:
                self._h5file.close()
            finally:
                self._h5file = None
        if isinstance(self.signals, np.memmap) and getattr(self.signals, "_mmap", None) is not None:
            self.signals._mmap.close()
        self.signals = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __getstate__(self):
        state = self.__dict__.copy()
        state["signals"] = None
        state["_h5file"] = None
        return state

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        if self.signals is None:
            self._open_signals()
        index = int(self.indices[item])
        x = _normalize_iq_frame(self.signals[index])
        return x, int(self.labels[index]), float(self.snrs[index])


class NpyIQDataset(IQDataset):
    """Dedicated Dataset for memory-mapped NumPy (`signals.npy`) IQ data."""

    def __init__(self, path, indices, labels, snrs):
        super().__init__(path, indices, labels, snrs, data_format="npy")


class HDF5IQDataset(IQDataset):
    """Dedicated Dataset for RadioML 2018.01a HDF5 IQ data."""

    def __init__(self, path, indices, labels, snrs, dataset_key="X"):
        super().__init__(path, indices, labels, snrs, data_format="hdf5", dataset_key=dataset_key)
