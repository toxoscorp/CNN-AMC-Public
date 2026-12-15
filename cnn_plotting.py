import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def snr_accuracy(prediction, levels):
    truth, pred, snrs = prediction
    return [float(np.mean(pred[snrs == s] == truth[snrs == s])) for s in levels]


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_progress(history, snr_history, levels, output, num_classes):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = [r["epoch"] for r in history]
    for split in ("train", "val"):
        axes[0].plot(epochs, [r[f"{split}_loss"] for r in history], label=split)
        axes[1].plot(epochs, [100 * r[f"{split}_accuracy"] for r in history], label=split)
    for key, label in (("val_target_accuracy", "val target SNR"),
                       ("val_other_accuracy", "val other SNR")):
        if key in history[0] and any(row[key] is not None for row in history):
            axes[1].plot(epochs, [100 * row[key] if row[key] is not None else np.nan
                                  for row in history], linestyle="--", label=label)
    for ax, ylabel in zip(axes, ("Cross-entropy loss", "Accuracy (%)")):
        ax.set(xlabel="Epoch", ylabel=ylabel)
        for previous, current in zip(history, history[1:]):
            if previous.get("phase") != current.get("phase"):
                ax.axvline(current["epoch"] - .5, color="gray", linestyle="--", alpha=.6)
        ax.grid(alpha=.3)
        ax.legend()
    axes[1].set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(output / "training_progress.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for epoch in sorted(set([0, len(snr_history) // 2, len(snr_history) - 1])):
        axes[0].plot(levels, np.array(snr_history[epoch]) * 100,
                     marker=".", label=f"Epoch {epoch + 1}")
    axes[0].axhline(100 / num_classes, linestyle="--", color="gray", label="Chance")
    axes[0].set(xlabel="SNR (dB)", ylabel="Validation accuracy (%)", ylim=(0, 100))
    axes[0].legend()
    axes[0].grid(alpha=.3)
    image = axes[1].imshow(np.array(snr_history) * 100, origin="lower",
                           aspect="auto", vmin=0, vmax=100, cmap="viridis")
    axes[1].set_xticks(range(len(levels)), [f"{s:g}" for s in levels], rotation=90)
    axes[1].set_yticks(range(len(epochs)), epochs)
    axes[1].set(xlabel="SNR (dB)", ylabel="Epoch", title="Validation accuracy by epoch and SNR")
    for index in range(1, len(history)):
        if history[index - 1].get("phase") != history[index].get("phase"):
            axes[1].axhline(index - .5, color="white", linestyle="--")
    fig.colorbar(image, ax=axes[1], label="Accuracy (%)")
    fig.tight_layout()
    fig.savefig(output / "validation_accuracy_by_epoch_snr.png", dpi=150)
    plt.close(fig)


def plot_phase_comparison(curves, levels, output, num_classes):
    fig, ax = plt.subplots(figsize=(10, 5))
    for number, curve in enumerate(curves, 1):
        ax.plot(levels, np.asarray(curve) * 100, marker=".", label=f"Phase {number} end")
    ax.axhline(100 / num_classes, linestyle="--", color="gray", label="Chance")
    ax.set(xlabel="SNR (dB)", ylabel="Validation accuracy (%)", ylim=(0, 100),
           title="Phase endpoints | fixed validation set")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "phase_validation_accuracy_vs_snr.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm, classes, path, title):
    normalized = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(normalized, vmin=0, vmax=100, cmap="Blues")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{normalized[i, j]:.1f}", ha="center", va="center",
                    color="white" if normalized[i, j] > 50 else "black")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set(xlabel="Predicted class", ylabel="True class", title=title)
    fig.colorbar(image, ax=ax, label="Row percentage (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_snr_confusion_matrices(prediction, classes, levels, output, title):
    output.mkdir(parents=True, exist_ok=True)
    truth, pred, snrs = prediction
    matrices = np.zeros((len(levels), len(classes), len(classes)), dtype=np.int64)
    for index, snr in enumerate(levels):
        mask = snrs == snr
        np.add.at(matrices[index], (truth[mask], pred[mask]), 1)
        plot_confusion_matrix(
            matrices[index], classes, output / f"snr_{float(snr):g}_db.png",
            f"{title}\nSNR {snr:g} dB | n={int(mask.sum())}")
    percentages = matrices / np.maximum(matrices.sum(axis=2, keepdims=True), 1) * 100
    np.savez_compressed(output / "confusion_matrices.npz",
                        snrs=np.asarray(levels), classes=np.asarray(classes),
                        counts=matrices, percentages=percentages)
    write_csv(output / "confusion_matrices.csv",
              [dict(snr_db=float(snr), true_class=actual, predicted_class=predicted,
                    count=int(matrices[k, i, j]), percentage=float(percentages[k, i, j]))
               for k, snr in enumerate(levels) for i, actual in enumerate(classes)
               for j, predicted in enumerate(classes)])
    return matrices


def plot_test(prediction, classes, levels, output):
    truth, pred, snrs = prediction
    rows = []
    fig, ax = plt.subplots(figsize=(10, 5))
    for cls, name in enumerate(classes):
        accuracies = []
        for snr in levels:
            mask = (truth == cls) & (snrs == snr)
            accuracy = float(np.mean(pred[mask] == truth[mask]))
            accuracies.append(accuracy)
            rows.append(dict(class_name=name, snr_db=float(snr), count=int(mask.sum()),
                             accuracy=accuracy))
        ax.plot(levels, np.array(accuracies) * 100, marker=".", label=name)
    overall = snr_accuracy(prediction, levels)
    for snr, accuracy in zip(levels, overall):
        rows.append(dict(class_name="OVERALL", snr_db=float(snr),
                         count=int((snrs == snr).sum()), accuracy=accuracy))
    ax.plot(levels, np.array(overall) * 100, color="black", linewidth=2.5, label="Overall")
    ax.axhline(100 / len(classes), linestyle="--", color="gray", label="Chance")
    ax.set(xlabel="SNR (dB)", ylabel="Test accuracy (%)", ylim=(0, 100),
           title="Held-out test accuracy | best validation checkpoint")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "test_accuracy_vs_snr.png", dpi=150)
    plt.close(fig)
    write_csv(output / "test_accuracy_by_snr.csv", rows)

    cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(cm, (truth, pred), 1)
    plot_confusion_matrix(cm, classes, output / "test_confusion_matrix.png",
                          "Test confusion matrix (%)")
    plot_snr_confusion_matrices(prediction, classes, levels, output / "test_confusion_by_snr",
                               "Held-out test | best validation checkpoint")
    return cm
