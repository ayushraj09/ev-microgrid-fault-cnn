#!/usr/bin/env python3
"""Evaluate a trained checkpoint on the test split, and (optionally) compare
against an SVM baseline the way the paper does in Tables 2-5.

    python evaluate.py --ckpt ../results/model.pt
    python evaluate.py --ckpt ../results/model.pt --svm
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from evcnn.config import Config, CLASSES
from evcnn.data import build_dataloaders
from evcnn.model import FaultCNN
from evcnn.engine import predict, pick_device
from evcnn.report import per_class_table, save_confusion


def svm_baseline(loaders) -> tuple[np.ndarray, np.ndarray]:
    """Flattened-window SVM, as the paper's comparison column."""
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    def dump(loader):
        X, y = [], []
        for xb, yb in loader:
            # compact features: per-channel stats + spectrum energy
            a = xb.numpy()
            feats = np.concatenate([
                a.mean(2), a.std(2), a.min(2), a.max(2),
                np.abs(np.fft.rfft(a, axis=2))[:, :, :32].reshape(a.shape[0], -1),
            ], axis=1)
            X.append(feats); y.append(yb.numpy())
        return np.concatenate(X), np.concatenate(y)

    Xtr, ytr = dump(loaders["train"])
    Xte, yte = dump(loaders["test"])
    clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale"))
    clf.fit(Xtr, ytr)
    return yte, clf.predict(Xte)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="../results/model.pt")
    ap.add_argument("--raw", default=None)
    ap.add_argument("--out", default="../results")
    ap.add_argument("--svm", action="store_true", help="also run the SVM baseline")
    args = ap.parse_args()

    cfg = Config()
    if args.raw:
        cfg.data.raw_file = args.raw
    cfg.data.augment = False

    loaders, info = build_dataloaders(cfg.data, batch_size=cfg.train.batch_size)
    device = pick_device()

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = FaultCNN(cfg.model, ck["window_len"]).to(device)
    model.load_state_dict(ck["state_dict"])

    y_true, y_pred, _ = predict(model, loaders["test"], device)
    print("\nCNN (this work)")
    print(per_class_table(y_true, y_pred))
    save_confusion(y_true, y_pred, os.path.join(args.out, "confusion_matrix_eval.png"))

    if args.svm:
        print("\nSVM baseline (cf. paper Tables 2-5)")
        ys, yp = svm_baseline(loaders)
        print(per_class_table(ys, yp))
        print(f"\nCNN overall : {(y_pred==y_true).mean()*100:.2f}%")
        print(f"SVM overall : {(yp==ys).mean()*100:.2f}%")


if __name__ == "__main__":
    main()
