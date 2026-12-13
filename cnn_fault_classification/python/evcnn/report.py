"""Result reporting: confusion matrix, per-class accuracy tables, curves.

Tables are laid out in the same form as Tables 1-5 of the paper
(health status | number of samples | accuracy %), so results can be compared
side by side with the published figures.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

from .config import CLASSES


def per_class_table(y_true: np.ndarray, y_pred: np.ndarray,
                    classes: List[str] = CLASSES) -> str:
    """Paper-style table: samples and accuracy per health status."""
    lines = [
        f"{'Health Status':<26}{'no. of samples':>16}{'Accuracy (%)':>16}",
        "-" * 58,
    ]
    for c, name in enumerate(classes):
        m = y_true == c
        n = int(m.sum())
        acc = float((y_pred[m] == c).mean() * 100) if n else float("nan")
        lines.append(f"{name:<26}{n:>16}{acc:>15.2f}")
    lines.append("-" * 58)
    overall = float((y_pred == y_true).mean() * 100)
    lines.append(f"{'OVERALL':<26}{len(y_true):>16}{overall:>15.2f}")
    return "\n".join(lines)


def save_confusion(y_true, y_pred, out_png: str, classes: List[str] = CLASSES,
                   normalize: bool = True) -> np.ndarray:
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    cmn = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    show = cmn if normalize else cm

    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(show, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=40, ha="right", fontsize=9)
    ax.set_yticklabels(classes, fontsize=9)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("CNN fault classification - confusion matrix")

    for i in range(len(classes)):
        for j in range(len(classes)):
            txt = f"{cmn[i,j]*100:.1f}%\n({cm[i,j]})"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if show[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return cm


def save_curves(history: Dict, out_png: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["train_loss"], label="train")
    axes[0].plot(history["val_loss"], label="val")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid(alpha=.3)

    axes[1].plot(np.array(history["train_acc"]) * 100, label="train")
    axes[1].plot(np.array(history["val_acc"]) * 100, label="val")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("accuracy (%)")
    axes[1].set_title("Accuracy"); axes[1].legend(); axes[1].grid(alpha=.3)

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def save_all(y_true, y_pred, history, out_dir: str, extra: Dict | None = None) -> str:
    os.makedirs(out_dir, exist_ok=True)
    table = per_class_table(y_true, y_pred)
    cm = save_confusion(y_true, y_pred, os.path.join(out_dir, "confusion_matrix.png"))
    save_curves(history, os.path.join(out_dir, "training_curves.png"))

    rep = classification_report(y_true, y_pred, target_names=CLASSES,
                                digits=4, zero_division=0)
    txt = (
        "CNN FAULT CLASSIFICATION RESULTS\n"
        + "=" * 58 + "\n\n" + table + "\n\n"
        + "Per-class precision / recall / F1\n" + "-" * 58 + "\n" + rep + "\n"
    )
    if extra:
        txt += "\nRun information\n" + "-" * 58 + "\n"
        txt += json.dumps(extra, indent=2, default=str) + "\n"

    with open(os.path.join(out_dir, "results.txt"), "w") as f:
        f.write(txt)
    np.savetxt(os.path.join(out_dir, "confusion_matrix.csv"), cm, fmt="%d", delimiter=",")
    return txt
