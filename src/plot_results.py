"""Generate every figure and analysis table used in the Lab 3 report.

Reads only artifacts produced by training, nothing is recomputed from raw
data and no number is typed in by hand:
  experiments/histories/<model>_history.json        (from train_baselines.py)
  experiments/predictions/<model>_test_predictions.npz

Writes into experiments/:
  learning_curves.png      validation accuracy and loss per epoch, 4 models
  confusion_matrices.png   one confusion matrix per model on the locked test
  per_task_accuracy.png    accuracy on Task 1 vs 2 vs 3, grouped bars
  per_task_accuracy.csv    the same numbers as a table
  per_class_recall.csv     recall for each of the 6 answer classes per model

Run after training:  python src/plot_results.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
MODELS = ["textcnn", "lstm", "bilstm", "transformer"]
LABELS = ["TextCNN", "LSTM", "BiLSTM", "Transformer"]


def main():
    class_map = json.loads(
        (ROOT / "saved_models/preprocessors/class_map.json").read_text()
    )
    classes = [c for c, _ in sorted(class_map.items(), key=lambda kv: kv[1])]

    # Learning curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, label in zip(MODELS, LABELS):
        hist = json.loads((EXP / "histories" / f"{name}_history.json").read_text())
        epochs = range(1, len(hist["val_accuracy"]) + 1)
        axes[0].plot(epochs, hist["val_accuracy"], marker="o", ms=3, label=label)
        axes[1].plot(epochs, hist["val_loss"], marker="o", ms=3, label=label)
    axes[0].set_title("Validation accuracy per epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[1].set_title("Validation loss per epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(EXP / "learning_curves.png", dpi=150)
    plt.close(fig)

    # Confusion matrices and per-task / per-class tables
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    per_task_rows, per_class_rows = [], []
    for ax, name, label in zip(axes.flat, MODELS, LABELS):
        pred = np.load(EXP / "predictions" / f"{name}_test_predictions.npz")
        y_true, y_pred, tasks = pred["y_true"], pred["y_pred"], pred["tasks"]
        cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{label} (test accuracy {(y_true == y_pred).mean():.3f})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks(range(len(classes)), classes, rotation=30, ha="left", fontsize=8)
        ax.set_yticks(range(len(classes)), classes, fontsize=8)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        for task in (1, 2, 3):
            m = tasks == task
            per_task_rows.append(
                {"model": name, "task": task, "samples": int(m.sum()),
                 "accuracy": round(float((y_true[m] == y_pred[m]).mean()), 4)}
            )
        recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
        per_class_rows.append(
            {"model": name, **{c: round(float(r), 4) for c, r in zip(classes, recall)}}
        )
    fig.tight_layout()
    fig.savefig(EXP / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    per_task = pd.DataFrame(per_task_rows)
    per_task.to_csv(EXP / "per_task_accuracy.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(EXP / "per_class_recall.csv", index=False)

    pivot = per_task.pivot(index="model", columns="task", values="accuracy")
    pivot = pivot.reindex(MODELS)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(MODELS))
    for i, task in enumerate((1, 2, 3)):
        ax.bar(x + (i - 1) * 0.25, pivot[task], width=0.25, label=f"Task {task}")
    ax.set_xticks(x, LABELS)
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy per bAbI task (1, 2 and 3 supporting facts)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(EXP / "per_task_accuracy.png", dpi=150)
    plt.close(fig)

    print(per_task.to_string(index=False))
    print(f"Figures and tables written to {EXP}")


if __name__ == "__main__":
    sys.exit(main())
