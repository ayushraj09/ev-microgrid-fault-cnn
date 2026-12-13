#!/usr/bin/env python3
"""Train the CNN fault classifier.

    python train.py                       # defaults
    python train.py --epochs 80 --bs 128
    python train.py --raw ../data/raw_runs.mat --out ../results/run1
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from evcnn.config import Config, CLASSES
from evcnn.data import build_dataloaders
from evcnn.model import FaultCNN, count_parameters
from evcnn.engine import fit, predict, pick_device
from evcnn.report import save_all


def main() -> None:
    ap = argparse.ArgumentParser(description="Train EV micro-grid fault CNN")
    ap.add_argument("--raw", default=None, help="path to raw_runs.mat")
    ap.add_argument("--out", default=None, help="output directory")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--bs", type=int, default=None, help="batch size")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--device", default=None, help="auto|cpu|cuda|mps")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = Config()
    if args.raw:    cfg.data.raw_file = args.raw
    if args.out:    cfg.train.out_dir = args.out
    if args.epochs: cfg.train.epochs = args.epochs
    if args.bs:     cfg.train.batch_size = args.bs
    if args.lr:     cfg.train.lr = args.lr
    if args.device: cfg.train.device = args.device
    if args.no_augment: cfg.data.augment = False
    cfg.data.seed = args.seed

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(cfg.train.out_dir, exist_ok=True)
    log_path = os.path.join(cfg.train.out_dir, "train_log.txt")
    logf = open(log_path, "w")

    def log(msg: str) -> None:
        print(msg)
        logf.write(msg + "\n")
        logf.flush()

    # ---------------- data ----------------
    log("Loading and windowing data ...")
    loaders, info = build_dataloaders(cfg.data, batch_size=cfg.train.batch_size)
    log(f"  window length : {info['window_len']} samples "
        f"({cfg.data.window_sec}s @ {info['fs_effective']:.0f} Hz)")
    log(f"  stride        : {info['stride']} samples ({cfg.data.overlap:.0%} overlap)")
    log(f"  runs          : {info['runs']}")
    log(f"  windows       : {info['sizes']}")
    log(f"  train class counts: {info['class_counts']}")

    # ---------------- model ----------------
    device = pick_device(cfg.train.device)
    model = FaultCNN(cfg.model, info["window_len"]).to(device)
    log(f"\nDevice: {device}")
    log(f"Trainable parameters: {count_parameters(model):,}\n")

    # ---------------- train ----------------
    history = fit(model, loaders, cfg.train, device, log=log)
    log(f"\nBest validation accuracy: {history['best_val_acc']*100:.2f}% "
        f"({history['seconds']:.0f}s)")

    # ---------------- test ----------------
    y_true, y_pred, probs = predict(model, loaders["test"], device)
    extra = {
        "device": str(device),
        "epochs_run": len(history["train_loss"]),
        "best_val_acc": history["best_val_acc"],
        "window_len": info["window_len"],
        "stride": info["stride"],
        "fs_effective": info["fs_effective"],
        "runs": info["runs"],
        "windows": info["sizes"],
        "parameters": count_parameters(model),
    }
    txt = save_all(y_true, y_pred, history, cfg.train.out_dir, extra)
    log("\n" + txt)

    torch.save(
        {"state_dict": model.state_dict(),
         "model_cfg": cfg.model.__dict__,
         "window_len": info["window_len"],
         "scaler": [a.tolist() for a in info["scaler"]],
         "classes": CLASSES},
        os.path.join(cfg.train.out_dir, "model.pt"),
    )
    np.savez(os.path.join(cfg.train.out_dir, "predictions.npz"),
             y_true=y_true, y_pred=y_pred, probs=probs)
    with open(os.path.join(cfg.train.out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    log(f"\nArtifacts written to {os.path.abspath(cfg.train.out_dir)}")
    logf.close()


if __name__ == "__main__":
    main()
