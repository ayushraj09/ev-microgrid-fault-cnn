#!/usr/bin/env python3
"""Offline smoke test: builds a tiny synthetic dataset in the real file format
and runs the whole pipeline on it. Use this to verify the Python side works
without waiting for the MATLAB sweep.

    python smoke_test.py
"""
import os, subprocess, sys, tempfile
import numpy as np, h5py

HERE = os.path.dirname(os.path.abspath(__file__))


def make_fake(path, n_per_class=8, n_classes=6, fs=10000, dur=3.0):
    L = int(fs * dur) + 1
    nR = n_per_class * n_classes
    rng = np.random.default_rng(0)
    X = np.zeros((nR, L, 5), np.float32)
    y = np.zeros(nR); meta = np.zeros((nR, 3))
    t = np.arange(L) / fs
    k = 0
    for c in range(n_classes):
        for _ in range(n_per_class):
            ph = np.array([0, -2*np.pi/3, 2*np.pi/3])
            vinv = (70 + rng.normal(0, 5)) * np.sin(2*np.pi*60*t[:, None] + ph[None, :])
            vpv = 100 + 20*np.sin(2*np.pi*1620*t)
            vdc = 173 + 1.0*np.sin(2*np.pi*3240*t)
            onset = 0.5 + rng.random(); m = t > onset
            if c == 1:   vinv[m, 0] *= 0.25
            elif c == 2: vinv[m,0]=0; vinv[m,1]=np.clip(vinv[m,1],None,0); vinv[m,2]=np.clip(vinv[m,2],0,None)
            elif c == 3: vpv[m] = 62 + 2*np.sin(2*np.pi*1620*t[m])
            elif c == 4: vpv[m] = 30 + 1*np.sin(2*np.pi*1620*t[m])
            elif c == 5: vdc[m] = 173 + (30*(t[m]-onset))*np.sin(2*np.pi*3240*t[m])
            X[k,:,:3] = vinv + rng.normal(0,1,(L,3))
            X[k,:,3]  = vpv + rng.normal(0,0.5,L)
            X[k,:,4]  = vdc + rng.normal(0,0.5,L)
            y[k] = c+1; meta[k] = [600,25,1500]; k += 1
    with h5py.File(path,'w') as f:            # MATLAB v7.3 axis order
        f.create_dataset('Xall', data=np.transpose(X,(2,1,0)).astype(np.float32))
        f.create_dataset('yall', data=y.reshape(1,nR))
        f.create_dataset('meta', data=meta.T)
        f.create_dataset('fs',   data=np.array([[fs]], np.float64))


def main():
    tmp = tempfile.mkdtemp(prefix="evcnn_smoke_")
    raw = os.path.join(tmp, "raw_runs.mat")
    out = os.path.join(tmp, "results")
    print(f"synthetic dataset -> {raw}")
    make_fake(raw)

    steps = [
        ["inspect_data.py", "--raw", raw, "--out", out],
        ["train.py", "--raw", raw, "--out", out, "--epochs", "3", "--device", "cpu"],
        ["evaluate.py", "--ckpt", os.path.join(out,"model.pt"), "--raw", raw, "--out", out, "--svm"],
    ]
    for s in steps:
        print(f"\n=== {s[0]} ===")
        r = subprocess.run([sys.executable] + s, cwd=HERE)
        if r.returncode != 0:
            print(f"FAILED: {s[0]}"); sys.exit(1)
    print(f"\nALL PYTHON FILES OK.  artifacts in {out}")


if __name__ == "__main__":
    main()
