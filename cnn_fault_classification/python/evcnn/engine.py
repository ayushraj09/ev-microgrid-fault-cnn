"""Training / evaluation loops."""
from __future__ import annotations

import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():      # Apple silicon
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, criterion, optimizer, device) -> Tuple[float, float]:
    train = optimizer is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0

    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)

    return loss_sum / max(total, 1), correct / max(total, 1)


def fit(model, loaders, cfg_train, device, log=print) -> Dict:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg_train.lr, weight_decay=cfg_train.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, best_state, bad = -1.0, None, 0
    t0 = time.time()

    for ep in range(1, cfg_train.epochs + 1):
        tl, ta = run_epoch(model, loaders["train"], criterion, optimizer, device)
        vl, va = run_epoch(model, loaders["val"], criterion, None, device)
        scheduler.step(va)

        history["train_loss"].append(tl); history["train_acc"].append(ta)
        history["val_loss"].append(vl);   history["val_acc"].append(va)

        marker = ""
        if va > best_acc:
            best_acc = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
            marker = "  *"
        else:
            bad += 1

        log(f"epoch {ep:3d}/{cfg_train.epochs}  "
            f"train {tl:.4f}/{ta*100:5.2f}%   val {vl:.4f}/{va*100:5.2f}%{marker}")

        if bad >= cfg_train.patience:
            log(f"early stopping at epoch {ep} (no val improvement for {bad})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    history["best_val_acc"] = best_acc
    history["seconds"] = time.time() - t0
    return history


@torch.no_grad()
def predict(model, loader, device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (y_true, y_pred, probabilities)."""
    model.eval()
    ys, ps, probs = [], [], []
    for x, y in loader:
        logits = model(x.to(device))
        p = torch.softmax(logits, dim=1).cpu().numpy()
        ys.append(y.numpy())
        ps.append(p.argmax(1))
        probs.append(p)
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(probs)
