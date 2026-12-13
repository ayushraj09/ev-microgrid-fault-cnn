#!/usr/bin/env python3
"""Sanity-check the generated dataset before training.

    python inspect_data.py --raw ../data/raw_runs.mat
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evcnn.config import Config, CLASSES, CHANNELS
from evcnn.data import load_raw, window_runs, split_by_run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="../data/raw_runs.mat")
    ap.add_argument("--out", default="../results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cfg = Config().data
    cfg.raw_file = args.raw
    X, y, meta, fs = load_raw(cfg.raw_file)
    print(f"runs={X.shape[0]}  samples/run={X.shape[1]}  channels={X.shape[2]}  fs={fs} Hz")
    for c, name in enumerate(CLASSES):
        print(f"  {name:<26} {int((y==c).sum())} runs")

    W, wy, wrun = window_runs(X, y, cfg)
    print(f"\nwindows: {W.shape}  (window_len={cfg.window_len}, stride={cfg.stride})")
    parts = split_by_run(y, cfg)
    for k, v in parts.items():
        print(f"  {k:<6} {len(v)} runs, {int(np.isin(wrun, v).sum())} windows")

    # one representative run per class, all channels
    fig, axes = plt.subplots(len(CLASSES), 1, figsize=(13, 2.2 * len(CLASSES)),
                             sharex=True)
    t = np.arange(X.shape[1]) / fs
    for c, name in enumerate(CLASSES):
        r = int(np.where(y == c)[0][0])
        ax = axes[c]
        ax.plot(t, X[r, :, 0], lw=.4, label="Vinv_a")
        ax.plot(t, X[r, :, 3], lw=.8, label="Vpv")
        ax.plot(t, X[r, :, 4], lw=.8, label="Vdc")
        ax.set_ylabel("V"); ax.set_title(name, fontsize=10, loc="left")
        ax.grid(alpha=.3)
        if c == 0:
            ax.legend(loc="upper right", fontsize=8, ncol=3)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    out = os.path.join(args.out, "dataset_overview.png")
    fig.savefig(out, dpi=130); plt.close(fig)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
