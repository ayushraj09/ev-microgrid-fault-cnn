"""Loading, windowing and splitting of the Simulink-generated dataset.

The MATLAB side writes ``raw_runs.mat`` (-v7.3, i.e. HDF5) with
    Xall : [nRuns x nSamples x 5]  single
    yall : [nRuns]                 class index, 1-based
    meta : [nRuns x 3]             Irr, Temp, Pload
    fs   : scalar sampling rate

Windows are cut exactly as described in the paper: 0.3 s long with 50%
overlap. The train/val/test split is done **per run**, not per window --
windows sliced from the same simulation are highly correlated, so a
window-level split would leak and report a wildly optimistic accuracy.
"""
from __future__ import annotations

import os
from typing import Dict, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from .config import DataConfig, CLASSES, CHANNELS


# --------------------------------------------------------------------------
# raw loading
# --------------------------------------------------------------------------
def load_raw(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Read the MATLAB v7.3 file. Returns (X, y, meta, fs).

    X has shape [nRuns, nSamples, nChannels] with float32 dtype.
    y is 0-based after conversion from MATLAB's 1-based indices.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run the MATLAB generator first:\n"
            f"    >> cd cnn_fault_classification/matlab\n"
            f"    >> generate_dataset"
        )
    with h5py.File(path, "r") as f:
        # MATLAB writes arrays transposed relative to numpy
        X = np.array(f["Xall"]).astype(np.float32)
        y = np.array(f["yall"]).astype(np.int64).ravel() - 1
        meta = np.array(f["meta"]).astype(np.float32)
        fs = int(np.array(f["fs"]).ravel()[0])

    # ---- normalise orientation to [runs, samples, channels] ----
    # MATLAB stores column-major, so h5py reports the axes reversed:
    # a MATLAB [nRuns x nSamples x nChannels] array arrives as
    # (nChannels, nSamples, nRuns). Identify the axes explicitly rather
    # than guessing, so the loader also works if the layout ever changes.
    if X.ndim != 3:
        raise ValueError(f"expected 3-D Xall, got shape {X.shape}")

    n_runs = int(y.shape[0])
    n_ch = len(CHANNELS)

    try:
        run_ax = X.shape.index(n_runs)
    except ValueError:
        raise ValueError(
            f"no axis of Xall {X.shape} matches the number of runs ({n_runs})"
        )
    ch_candidates = [a for a in range(3) if a != run_ax and X.shape[a] == n_ch]
    if not ch_candidates:
        raise ValueError(
            f"no axis of Xall {X.shape} matches the channel count ({n_ch}); "
            f"expected channels {CHANNELS}"
        )
    ch_ax = ch_candidates[0]
    samp_ax = ({0, 1, 2} - {run_ax, ch_ax}).pop()

    X = np.transpose(X, (run_ax, samp_ax, ch_ax))

    if meta.ndim == 2 and meta.shape[0] != n_runs:
        meta = meta.T
    return X, y, meta, fs


# --------------------------------------------------------------------------
# windowing
# --------------------------------------------------------------------------
def window_runs(
    X: np.ndarray, y: np.ndarray, cfg: DataConfig
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice every run into overlapping windows.

    Returns (W, wy, wrun) where
        W    : [nWindows, channels, window_len]  -- channels-first for conv1d
        wy   : [nWindows] class index
        wrun : [nWindows] originating run index (used for the split)
    """
    ds = cfg.downsample
    Xd = X[:, ::ds, :]                       # decimate in time
    warm = int(cfg.warmup_sec * cfg.fs / ds)  # drop start-up transient
    Xd = Xd[:, warm:, :]

    L, S = cfg.window_len, cfg.stride
    n_runs, n_samp, n_ch = Xd.shape
    if n_samp < L:
        raise ValueError(
            f"run too short after warm-up: {n_samp} samples < window {L}. "
            f"Increase stopTime or reduce warmup_sec/window_sec."
        )

    starts = np.arange(0, n_samp - L + 1, S)
    W, wy, wrun = [], [], []
    for r in range(n_runs):
        for s in starts:
            W.append(Xd[r, s : s + L, :].T)   # [channels, L]
            wy.append(y[r])
            wrun.append(r)
    return (
        np.asarray(W, dtype=np.float32),
        np.asarray(wy, dtype=np.int64),
        np.asarray(wrun, dtype=np.int64),
    )


# --------------------------------------------------------------------------
# run-level split
# --------------------------------------------------------------------------
def split_by_run(
    y: np.ndarray, cfg: DataConfig
) -> Dict[str, np.ndarray]:
    """Stratified split over RUNS (not windows) so no run spans two splits."""
    rng = np.random.default_rng(cfg.seed)
    train, val, test = [], [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_tr = max(1, int(round(cfg.train_frac * n)))
        n_va = max(1, int(round(cfg.val_frac * n)))
        n_tr = min(n_tr, n - 2)               # leave at least 1 for val+test
        train += list(idx[:n_tr])
        val += list(idx[n_tr : n_tr + n_va])
        test += list(idx[n_tr + n_va :])
    return {
        "train": np.array(sorted(train)),
        "val": np.array(sorted(val)),
        "test": np.array(sorted(test)),
    }


# --------------------------------------------------------------------------
# normalisation
# --------------------------------------------------------------------------
def fit_scaler(W: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std computed on the TRAINING windows only."""
    mu = W.mean(axis=(0, 2), keepdims=True)
    sd = W.std(axis=(0, 2), keepdims=True)
    sd[sd < 1e-8] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


def apply_scaler(W: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return (W - mu) / sd


# --------------------------------------------------------------------------
# torch dataset
# --------------------------------------------------------------------------
class WindowDataset(Dataset):
    def __init__(self, W: np.ndarray, y: np.ndarray, augment: bool = False,
                 noise_std: float = 0.0):
        self.W = torch.from_numpy(W)
        self.y = torch.from_numpy(y)
        self.augment = augment
        self.noise_std = noise_std

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i):
        x = self.W[i]
        if self.augment and self.noise_std > 0:
            x = x + torch.randn_like(x) * self.noise_std
        return x, self.y[i]


def build_dataloaders(cfg: DataConfig, batch_size: int = 64):
    """End-to-end: load -> window -> split by run -> scale -> DataLoaders."""
    X, y, _meta, fs = load_raw(cfg.raw_file)
    if fs != cfg.fs:
        print(f"[data] note: file fs={fs} Hz, config fs={cfg.fs} Hz -- using file value")
        cfg.fs = fs

    W, wy, wrun = window_runs(X, y, cfg)
    parts = split_by_run(y, cfg)

    masks = {k: np.isin(wrun, v) for k, v in parts.items()}
    mu, sd = fit_scaler(W[masks["train"]])

    loaders, sizes = {}, {}
    for name, m in masks.items():
        Wn = apply_scaler(W[m], mu, sd)
        ds = WindowDataset(
            Wn, wy[m],
            augment=(name == "train" and cfg.augment),
            noise_std=cfg.noise_std,
        )
        loaders[name] = DataLoader(
            ds, batch_size=batch_size, shuffle=(name == "train"),
            num_workers=0, drop_last=False,
        )
        sizes[name] = int(m.sum())

    info = {
        "sizes": sizes,
        "runs": {k: len(v) for k, v in parts.items()},
        "window_len": cfg.window_len,
        "stride": cfg.stride,
        "fs_effective": cfg.fs / cfg.downsample,
        "scaler": (mu, sd),
        "class_counts": {
            CLASSES[c]: int((wy[masks["train"]] == c).sum()) for c in range(len(CLASSES))
        },
    }
    return loaders, info
