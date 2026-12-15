import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cnn_loader import (
    DEFAULT_CLASSES, DEFAULT_DATA, IQDataset, filter_indices_by_snr,
    load_metadata, snr_balanced_sampler, split_indices,
)
from cnn_plotting import plot_test, write_csv
from cnn_training import (
    ModulationCNN, load_pretrained, run_epoch, select_device, snr_selection_metrics, train_model,
)


def training_phases(curriculum, requested, epochs, lr):
    if requested:
        phases = []
        for low, high, count, rate in requested:
            phases.append(dict(snr_min=None if low.lower() == "none" else float(low),
                               snr_max=None if high.lower() == "none" else float(high),
                               epochs=int(count), lr=float(rate)))
    elif curriculum:
        phases = [dict(snr_min=low, snr_max=high, epochs=epochs, lr=lr * scale)
                  for low, high, scale in [(10, 30, 1), (0, 30, .5), (None, None, .2)]]
    else:
        phases = [dict(snr_min=None, snr_max=None, epochs=epochs, lr=lr)]
    for phase in phases:
        filter_indices_by_snr([], [], phase["snr_min"], phase["snr_max"])
        if phase["epochs"] < 1 or not np.isfinite(phase["lr"]) or phase["lr"] <= 0:
            raise ValueError("Each phase needs positive epochs and a finite positive learning rate.")
    return phases


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train and evaluate the RadioML CNN using memory-mapped NumPy IQ data.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    parser.add_argument("--epochs", type=int, default=15,
                        help="Epochs for standard training, or per phase with --curriculum")
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--curriculum", action="store_true",
                          help="Train on 10..30, then 0..30, then the full selected SNR range")
    schedule.add_argument("--phase", nargs=4, action="append",
                          metavar=("MIN", "MAX", "EPOCHS", "LR"),
                          help="Custom phase; repeat in order. Use none for an unbounded SNR")
    parser.add_argument("--samples-per-cell", type=int, default=512,
                        help="Base total frames per class/SNR (60/20/20); held-out budget stays "
                             "fixed when --train-samples-per-cell overrides training")
    parser.add_argument("--train-samples-per-cell", type=int,
                        help="Training-only frame cap per class/SNR; preserves validation/test "
                             "indices for the same base budget, seed, classes, and guard size")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--guard-frames", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto",
                        help="auto (prefer Intel Arc), cpu, xpu[:INDEX], or cuda[:INDEX]")
    parser.add_argument("--output", type=Path, default=Path("results/cnn_5class"))
    parser.add_argument("--pretrained", type=Path,
                        help="Compatible train_cnn.py checkpoint to fine-tune with a fresh optimizer")
    parser.add_argument("--snr-min", type=float, default=None,
                        help="Inclusive minimum SNR in dB for train, validation, and test")
    parser.add_argument("--snr-max", type=float, default=None,
                        help="Inclusive maximum SNR in dB for train, validation, and test")
    parser.add_argument("--snr-balance-boundary", type=float,
                        help="Enable class-balanced sampling: low band <= this SNR, high > it")
    parser.add_argument("--snr-low-fraction", type=float, default=.5,
                        help="Expected low-band training fraction when balancing (default: 0.5)")
    parser.add_argument("--selection-snr-min", type=float,
                        help="Inclusive lower SNR for checkpoint selection only")
    parser.add_argument("--selection-snr-max", type=float,
                        help="Inclusive upper SNR for checkpoint selection only")
    return parser


def validate_arguments(args):
    if min(args.epochs, args.batch_size, args.threads) < 1 or args.lr <= 0 or args.workers < 0:
        raise ValueError("Epochs, batch size, threads and learning rate must be positive; workers >= 0.")
    if args.samples_per_cell < 10 or args.guard_frames < 0:
        raise ValueError("samples-per-cell must be >= 10 and guard-frames must be >= 0.")
    if args.train_samples_per_cell is not None and args.train_samples_per_cell < 1:
        raise ValueError("train-samples-per-cell must be >= 1.")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output directory is not empty; choose a new --output to preserve previous runs.")
    filter_indices_by_snr([], [], args.snr_min, args.snr_max)
    filter_indices_by_snr([], [], args.selection_snr_min, args.selection_snr_max)
    if not np.isfinite(args.snr_low_fraction) or not 0 < args.snr_low_fraction < 1:
        raise ValueError("snr-low-fraction must be strictly between 0 and 1.")
    if args.snr_balance_boundary is not None and not np.isfinite(args.snr_balance_boundary):
        raise ValueError("snr-balance-boundary must be finite.")
    selection_range = ((args.selection_snr_min, args.selection_snr_max)
                       if args.selection_snr_min is not None or
                       args.selection_snr_max is not None else None)
    phases = training_phases(args.curriculum, args.phase, args.epochs, args.lr)
    return phases, selection_range


def prepare_splits(args, labels, snrs, phases, selection_range):
    splits, counts = split_indices(labels, snrs, args.samples_per_cell,
                                   args.guard_frames, args.seed,
                                   train_samples_per_cell=args.train_samples_per_cell)
    splits = [filter_indices_by_snr(ids, snrs, args.snr_min, args.snr_max) for ids in splits]
    if any(len(ids) == 0 for ids in splits):
        raise ValueError("SNR filtering leaves an empty split. Available selected-class SNRs: "
                         f"{np.unique(snrs[labels >= 0]).tolist()}")
    levels = np.unique(snrs[splits[1]])
    if selection_range is not None and not len(filter_indices_by_snr(
            splits[1], snrs, *selection_range)):
        raise ValueError("Checkpoint-selection SNR range leaves no validation frames.")
    counts = [row for row in counts if row["snr_db"] in levels]
    phase_indices = []
    for number, phase in enumerate(phases, 1):
        ids = filter_indices_by_snr(splits[0], snrs, phase["snr_min"], phase["snr_max"])
        if not len(ids):
            raise ValueError(f"Phase {number} leaves no training frames within the selected SNR range.")
        phase.update(phase=number, train_samples=len(ids),
                     snr_levels_db=np.unique(snrs[ids]).tolist())
        phase_indices.append(ids)
    samplers = []
    for number, ids in enumerate(phase_indices, 1):
        try:
            sampler = (snr_balanced_sampler(
                ids, labels, snrs, args.snr_balance_boundary, args.snr_low_fraction,
                args.seed + number - 1) if args.snr_balance_boundary is not None else None)
        except ValueError as exc:
            raise ValueError(f"Phase {number}: {exc}") from exc
        samplers.append(sampler)
    return splits, counts, levels, phase_indices, samplers


def build_loaders(args, labels, snrs, splits, phase_indices, samplers):
    generator = torch.Generator().manual_seed(args.seed)
    evaluation_loaders = [
        DataLoader(IQDataset(args.data_dir / "signals.npy", ids, labels, snrs),
                   batch_size=args.batch_size, shuffle=False,
                   num_workers=args.workers, generator=generator)
        for ids in splits[1:]]
    phase_loaders = [DataLoader(
        IQDataset(args.data_dir / "signals.npy", ids, labels, snrs),
        batch_size=args.batch_size, shuffle=sampler is None, sampler=sampler,
        num_workers=args.workers, generator=generator)
        for ids, sampler in zip(phase_indices, samplers)]
    return evaluation_loaders, phase_loaders


def evaluate_and_save_results(model, test_loader, device, args, levels, checkpoint,
                              selection_range, baseline_validation):
    test_indices = test_loader.dataset.indices
    test_loss, test_accuracy, prediction = run_epoch(model, test_loader, device)
    cm = plot_test(prediction, args.classes, levels, args.output)
    np.savez_compressed(args.output / "test_predictions.npz", indices=test_indices,
                        truth=prediction[0], predicted=prediction[1], snrs=prediction[2],
                        confusion_matrix=cm)
    best_row = checkpoint["history"][checkpoint["epoch"] - 1]
    best = best_row["val_accuracy"]
    summary = dict(best_epoch=checkpoint["epoch"], best_validation_accuracy=best,
                   test_accuracy=test_accuracy, test_loss=test_loss,
                   test_samples=len(test_indices))
    if selection_range is not None:
        summary.update(best_validation_target_accuracy=best_row["val_target_accuracy"],
                       best_validation_other_accuracy=best_row["val_other_accuracy"],
                       baseline_validation=baseline_validation,
                       **{f"test_{k}": v for k, v in
                          snr_selection_metrics(prediction, levels, selection_range).items()})
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Best epoch: {checkpoint['epoch']}; test accuracy: {test_accuracy:.2%}; "
          f"results: {args.output.resolve()}", flush=True)
    return summary


def save_validation_baseline(model, loader, device, levels, selection_range, output):
    loss, accuracy, prediction = run_epoch(model, loader, device)
    baseline = dict(loss=loss, accuracy=accuracy,
                    **snr_selection_metrics(prediction, levels, selection_range))
    (output / "baseline_validation.json").write_text(json.dumps(baseline, indent=2))
    return baseline


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        phases, selection_range = validate_arguments(args)
    except ValueError as exc:
        parser.error(str(exc))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    try:
        device = select_device(args.device)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    device_name = (torch.xpu.get_device_name(device) if device.type == "xpu" else
                    torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU")
    model = ModulationCNN(len(args.classes))
    pretrained_source = None
    if args.pretrained is not None:
        try:
            pretrained_source = load_pretrained(model, args.pretrained, args.classes)
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(f"Cannot load pretrained model: {exc}")
        print(f"Loaded pretrained weights: {pretrained_source['path']} "
              f"(source epoch: {pretrained_source['epoch']}); optimizer starts fresh.", flush=True)
    model.to(device)
    labels, snrs, shape = load_metadata(args.data_dir, args.classes)
    try:
        splits, counts, levels, phase_indices, samplers = prepare_splits(
            args, labels, snrs, phases, selection_range)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(device_used=str(device), device_name=device_name,
                  signal_shape=list(shape), torch_version=str(torch.__version__),
                  pretrained_source=pretrained_source, snr_levels_db=levels.tolist(),
                  training_phases=phases, total_epochs=sum(p["epochs"] for p in phases),
                  checkpoint_selection_metric="mean_accuracy_per_snr_in_selection_range"
                  if selection_range is not None else "full_validation_accuracy",
                  sampling_with_replacement=args.snr_balance_boundary is not None)
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    write_csv(args.output / "split_counts.csv", counts)
    np.savez_compressed(args.output / "split_indices.npz",
                        **dict(zip(("train", "validation", "test"), splits)))
    (val_loader, test_loader), phase_loaders = build_loaders(
        args, labels, snrs, splits, phase_indices, samplers)
    np.savez_compressed(args.output / "phase_train_indices.npz",
                        **{f"phase_{i}": ids for i, ids in enumerate(phase_indices, 1)})
    print(f"Device: {device} ({device_name}); classes: {args.classes}; "
          f"splits: {[len(s) for s in splits]}", flush=True)
    print(f"SNR levels for train/validation/test (dB): {levels.tolist()}", flush=True)
    baseline_validation = None
    if args.pretrained is not None and selection_range is not None:
        baseline_validation = save_validation_baseline(
            model, val_loader, device, levels, selection_range, args.output)
    checkpoint = train_model(
        model, phase_loaders[0], val_loader, device, args.classes, levels,
        args.output, config, epochs=args.epochs, lr=args.lr,
        phases=phases, phase_loaders=phase_loaders, selection_snr_range=selection_range)
    evaluate_and_save_results(model, test_loader, device, args, levels, checkpoint,
                              selection_range, baseline_validation)


if __name__ == "__main__":
    main()
