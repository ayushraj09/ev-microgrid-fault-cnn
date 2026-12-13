# Steps to Run — from data gathering to a trained CNN

Project: EV micro-grid fault detection and classification
Reference: Haque, Shaheed & Choi, *"Deep Learning based Micro-Grid Fault Detection and
Classification in Future Smart Vehicle"*, IEEE 2018 (not included in this repository; see the reference in README.md)

Everything below is run from the project root:

```
ev-microgrid-fault-cnn/      (the folder this file is in)
```

---

## Overview

| Step | Where | Time | Produces |
|---|---|---|---|
| 1. Generate dataset | MATLAB | ~35–40 min | `cnn_fault_classification/data/raw_runs.mat` |
| 2. Set up Python | Terminal | ~2 min (once) | `.venv` |
| 3. Smoke-test the code | Terminal | ~30 s | confidence, no data needed |
| 4. Inspect the data | Terminal | ~10 s | `results/dataset_overview.png` |
| 5. Train the CNN | Terminal | ~5–15 min | `results/model.pt`, `results/results.txt` |
| 6. Evaluate vs SVM | Terminal | ~2 min | paper-style comparison |

---

## Step 1 — Generate the dataset (MATLAB)

In the MATLAB Command Window:

```matlab
cd('path/to/ev-microgrid-fault-cnn')
addpath('cnn_fault_classification/matlab')
addpath('matlab_utils')

pilot_test        % OPTIONAL: 1 run per class, ~2 min, proves the path works
generate_dataset  % the real sweep: 150 runs (25 per class x 6 classes)
```

**Output:** `cnn_fault_classification/data/raw_runs.mat`

Watch progress from a terminal while it runs:

```bash
tail -f generation_log.txt      # run from the repository root
```

Wait for the final line `ALL DONE`.

### If it gets interrupted

Just run `generate_dataset` again — it checkpoints every 10 runs and resumes from
where it stopped.

Only remove `cnn_fault_classification/data/checkpoint.mat` if you deliberately
change `gen_config.m` and want a completely fresh sweep under the new settings.

### To make it smaller / faster

Edit `cnn_fault_classification/matlab/gen_config.m` **before** running:

```matlab
cfg.runsPerClass = 10;   % 60 runs instead of 150  -> about 15 minutes
cfg.stopTime     = 3.0;  % seconds per run (the paper uses 3 s — leave this)
```

---

## Step 2 — Set up Python (once only)

```bash
cd cnn_fault_classification/python      # from the repository root
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Step 3 — Smoke-test the Python code (no data required)

```bash
python smoke_test.py
```

Expect it to end with `ALL PYTHON FILES OK`.

This builds a tiny synthetic dataset in the real file format and runs
`inspect_data.py` → `train.py` → `evaluate.py` against it. Run it *before*
Step 1 finishes if you like — it separates "the code is broken" from
"the data is broken", which saves a lot of time later.

---

## Step 4 — Inspect the real data

```bash
python inspect_data.py
```

Prints run and window counts per split, and writes `results/dataset_overview.png`.

**Open that image before training.** If a class looks identical to `healthy`
there, the CNN will not be able to separate it either — that is a data problem,
not a model problem, and no amount of training will fix it.

---

## Step 5 — Train the CNN

```bash
python train.py
```

Useful variants:

```bash
python train.py --epochs 80 --bs 128 --lr 5e-4
python train.py --device cpu           # if Apple 'mps' misbehaves
python train.py --no-augment           # disable gaussian noise augmentation
python train.py --out ../results/run2  # keep runs side by side
```

**Outputs**, in `cnn_fault_classification/results/`:

| File | What it is |
|---|---|
| `results.txt` | Per-class accuracy table, in the paper's Table 1–5 format |
| `confusion_matrix.png` | Confusion matrix, counts and percentages |
| `training_curves.png` | Loss and accuracy per epoch |
| `model.pt` | Trained weights + scaler + class list |
| `train_log.txt` | Full training log |

---

## Step 6 — Evaluate, and compare against SVM

```bash
python evaluate.py --ckpt ../results/model.pt --svm
```

Reproduces the CNN-vs-SVM comparison the paper reports in its Tables 2–5,
on the same test split.

---

## Returning in a later session

Steps 2 and 3 are one-time. To pick up again:

```bash
cd cnn_fault_classification/python      # from the repository root
source .venv/bin/activate
python train.py
```

---

## Two things to expect

**A few `SKIPPED` lines in the generation log are normal.** Some combinations of
fault severity and operating point make the power-electronics solve diverge.
Each run now retries up to 4 times with a fresh operating point before giving up,
so skips should be rare. If one class ends up with noticeably fewer runs than the
others, `inspect_data.py` will show it — raise `runsPerClass` and re-run to top up.

**Do not expect the paper's ~100% accuracy.** The train/validation/test split here
is done **per run**, not per window. Windows sliced from the same 3-second
simulation are nearly identical, so splitting them across train and test would
leak and report a number that means nothing. This is stricter than the protocol
the paper describes. Something in the **85–97%** range is a genuine result.

If you *do* see 100%, treat it as a bug hunt rather than a success — the usual
causes are a window-level split, a fault severity so extreme it is trivially
separable, or a fault onset time that never varies.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `raw_runs.mat not found` | Step 1 not finished | Run `generate_dataset` in MATLAB |
| Sweep resumes at the wrong place | Stale checkpoint | Remove `data/checkpoint.mat` and re-run |
| `run too short after warm-up` | `stopTime` too small | Raise `cfg.stopTime`, or lower `warmup_sec` in `python/evcnn/config.py` |
| `FixedStepDiscrete ... contains continuous states` | Battery blocks fell back to their continuous variant | In MATLAB: `set_param('Simulink/Battery ESS and Bidirectional Converter/Battery Energy\nStorage System/Model','OverrideUsingVariant','Discrete')` and the same for `Simulink/EV Battery and Charging Converter/EV Battery/Model`, then `save_system('Simulink')` |
| Simulation very slow | Wrong solver or mode | Confirm `FixedStepDiscrete` @ `5e-6` and `SimulationMode = accelerator` |
| Accuracy near chance | Labels misaligned | Check class order in `python/evcnn/config.py` matches `gen_config.m` |
| `mps` errors on Mac | PyTorch Metal backend | `python train.py --device cpu` |

---

## Related documents

| File | Contents |
|---|---|
| `README.md` | Project map and model configuration |
| `docs/EV_Microgrid_System_Explanation.docx` | Subsystem walkthrough + waveforms for all six conditions |
| `docs/EV_Microgrid_Hardware_Implementation.docx` | Building the physical testbed |
| `cnn_fault_classification/README.md` | Deeper detail on the CNN pipeline |
