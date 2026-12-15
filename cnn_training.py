from pathlib import Path

import numpy as np
import torch
from torch import nn

from cnn_plotting import (
    plot_phase_comparison, plot_progress, plot_snr_confusion_matrices, snr_accuracy, write_csv,
)
from cnn_loader import filter_indices_by_snr


class ModulationCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        layers = []
        for incoming, outgoing, kernel in [(2, 32, 7), (32, 64, 5), (64, 128, 3)]:
            layers.extend([nn.Conv1d(incoming, outgoing, kernel, padding=kernel // 2),
                           nn.BatchNorm1d(outgoing), nn.ReLU(), nn.MaxPool1d(2)])
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(8))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(128 * 8, 128),
                                        nn.ReLU(), nn.Dropout(.3),
                                        nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def select_device(requested):
    """Prefer Intel Arc under auto; explicit GPU requests never fall back to CPU."""
    xpu_available = hasattr(torch, "xpu") and torch.xpu.is_available()
    if requested == "auto":
        if xpu_available:
            # Do not accidentally choose integrated graphics on dual-GPU laptops.
            arc = [i for i in range(torch.xpu.device_count())
                   if "arc" in torch.xpu.get_device_name(i).lower()]
            return torch.device(f"xpu:{arc[0] if arc else 0}")
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type not in ("cpu", "cuda", "xpu"):
        raise ValueError("Use auto, cpu, cuda[:INDEX], or xpu[:INDEX].")
    if device.type == "xpu":
        if not xpu_available:
            raise ValueError(
                "Intel GPU unavailable. Install XPU PyTorch in this environment: "
                "python -m pip install --upgrade torch --index-url "
                "https://download.pytorch.org/whl/xpu ; also verify Intel GPU drivers.")
        if device.index is None:
            return select_device("auto")
        if device.index >= torch.xpu.device_count():
            raise ValueError(f"XPU index {device.index} is not available.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable. Intel Arc GPUs use --device xpu, not cuda.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA index {device.index} is not available.")
    return device


def load_pretrained(model, path, classes):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Expected a train_cnn.py checkpoint containing model_state_dict and classes.")
    if checkpoint.get("classes") != list(classes):
        raise ValueError(
            f"Pretrained classes {checkpoint.get('classes')} do not match requested "
            f"classes {list(classes)}. Pass --classes in the checkpoint's exact order.")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return {"path": str(Path(path).resolve()), "epoch": checkpoint.get("epoch"),
            "config": checkpoint.get("config", {})}


def run_epoch(model, loader, device, optimizer=None):
    model.train(optimizer is not None)
    total_loss = correct = total = 0
    truths, predictions, snrs = [], [], []
    with torch.set_grad_enabled(optimizer is not None):
        for x, y, snr in loader:
            x, y = x.to(device), y.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            pred = logits.argmax(1)
            total_loss += loss.item() * len(y)
            correct += (pred == y).sum().item()
            total += len(y)
            truths.append(y.detach().cpu().numpy())
            predictions.append(pred.detach().cpu().numpy())
            snrs.append(snr.numpy())
    return total_loss / total, correct / total, tuple(
        np.concatenate(parts) for parts in (truths, predictions, snrs))


def snr_selection_metrics(prediction, levels, snr_range):
    levels = np.asarray(levels)
    selected = filter_indices_by_snr(np.arange(len(levels)), levels, *snr_range)
    if not len(selected):
        raise ValueError("Checkpoint-selection SNR range contains no evaluation SNR levels.")
    accuracies = np.asarray(snr_accuracy(prediction, levels))
    other = np.ones(len(levels), dtype=bool)
    other[selected] = False
    return dict(target_accuracy=float(accuracies[selected].mean()),
                other_accuracy=float(accuracies[other].mean()) if other.any() else None)


def make_checkpoint(model, optimizer, classes, config, history,
                    selection_accuracy, selection_snr_range):
    row = history[-1]
    return dict(epoch=row["epoch"], phase=row["phase"], phase_epoch=row["phase_epoch"],
                step=row["step"], model_state_dict=model.state_dict(),
                optimizer_state_dict=optimizer.state_dict(), classes=classes,
                config=config, history=history, selection_accuracy=selection_accuracy,
                selection_snr_range=selection_snr_range)


def save_progress(history, snr_history, snr_rows, levels, output, num_classes,
                  local_epochs=False):
    write_csv(output / "history.csv", history)
    write_csv(output / "validation_accuracy_by_snr.csv", snr_rows)
    plot_history = ([dict(row, epoch=row["phase_epoch"]) for row in history]
                    if local_epochs else history)
    plot_progress(plot_history, snr_history, levels, output, num_classes)


def save_phase_results(checkpoint, prediction, classes, levels, phase_output,
                       phase_curves, output):
    torch.save(checkpoint, phase_output / "last_model.pt")
    plot_snr_confusion_matrices(
        prediction, classes, levels, phase_output / "validation_confusion_by_snr",
        f"Validation | phase {checkpoint['phase']} endpoint | global epoch {checkpoint['epoch']}")
    phase_curves.append(snr_accuracy(prediction, levels))
    plot_phase_comparison(phase_curves, levels, output, len(classes))
    write_csv(output / "phase_validation_accuracy_by_snr.csv",
              [dict(phase=i, snr_db=float(s), accuracy=a)
               for i, curve in enumerate(phase_curves, 1) for s, a in zip(levels, curve)])


def restore_best_model(model, output, device):
    checkpoint = torch.load(output / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    torch.save(checkpoint, output / "trained_model.pt")
    return checkpoint


def train_model(model, train_loader, val_loader, device, classes, levels,
                output, config, epochs=15, lr=1e-3, phases=None, phase_loaders=None,
                selection_snr_range=None):
    phases = phases or [dict(epochs=epochs, lr=lr)]
    if phase_loaders is None:
        phase_loaders = [train_loader] * len(phases)
    if len(phases) != len(phase_loaders):
        raise ValueError("Each training phase needs a corresponding training loader.")
    optimizer = torch.optim.AdamW(model.parameters(), lr=phases[0]["lr"], weight_decay=1e-4)
    history, snr_history, snr_rows = [], [], []
    phase_curves = []
    best = -1
    epoch = step = 0
    total_epochs = sum(phase["epochs"] for phase in phases)
    for phase_number, (phase, loader) in enumerate(zip(phases, phase_loaders), 1):
        phase_output = output / f"phase_{phase_number:02}"
        phase_output.mkdir(exist_ok=True)
        start = len(history)
        phase_best = -1
        for group in optimizer.param_groups:
            group["lr"] = phase["lr"]
        print(f"Phase {phase_number}/{len(phases)}: "
              f"SNR {phase.get('snr_min')}..{phase.get('snr_max')} dB "
              f"(None = selected range), lr={phase['lr']:g}", flush=True)
        for phase_epoch in range(1, phase["epochs"] + 1):
            epoch += 1
            train_loss, train_acc, _ = run_epoch(model, loader, device, optimizer)
            step += len(loader)
            val_loss, val_acc, prediction = run_epoch(model, val_loader, device)
            targeted = (snr_selection_metrics(prediction, levels, selection_snr_range)
                        if selection_snr_range is not None else {})
            selection_accuracy = targeted.get("target_accuracy", val_acc)
            history.append(dict(epoch=epoch, phase=phase_number, phase_epoch=phase_epoch,
                                step=step, lr=phase["lr"], train_samples=len(loader.dataset)
                                if hasattr(loader, "dataset") else sum(len(b[1]) for b in loader),
                                train_loss=train_loss, train_accuracy=train_acc,
                                val_loss=val_loss, val_accuracy=val_acc,
                                **{f"val_{k}": v for k, v in targeted.items()}))
            accuracies = snr_accuracy(prediction, levels)
            snr_history.append(accuracies)
            snr_rows.extend(dict(epoch=epoch, phase=phase_number, phase_epoch=phase_epoch,
                                 snr_db=float(s), accuracy=a)
                            for s, a in zip(levels, accuracies))
            checkpoint = make_checkpoint(model, optimizer, classes, config, history,
                                         selection_accuracy, selection_snr_range)
            torch.save(checkpoint, output / "last_model.pt")
            if selection_accuracy > best:
                best = selection_accuracy
                torch.save(checkpoint, output / "best_model.pt")
            if selection_accuracy > phase_best:
                phase_best = selection_accuracy
                torch.save(checkpoint, phase_output / "best_model.pt")
            save_progress(history, snr_history, snr_rows, levels, output, len(classes))
            save_progress(history[start:], snr_history[start:],
                          [row for row in snr_rows if row["phase"] == phase_number],
                          levels, phase_output, len(classes), local_epochs=True)
            print(f"Phase {phase_number}/{len(phases)}, epoch {phase_epoch}/{phase['epochs']} "
                  f"(global {epoch}/{total_epochs}, step {step}): "
                  f"train={train_acc:.2%}, val={val_acc:.2%}, "
                  f"selection={selection_accuracy:.2%}, "
                  f"loss={train_loss:.4f}/{val_loss:.4f}", flush=True)
        save_phase_results(checkpoint, prediction, classes, levels, phase_output,
                           phase_curves, output)
    return restore_best_model(model, output, device)
