# EV Micro-Grid Fault Detection & Classification with a 1-D CNN

Reproduction of

> M. Haque, M. N. Shaheed and S. Choi, *"Deep Learning based Micro-Grid Fault
> Detection and Classification in Future Smart Vehicle"*, IEEE, 2018, pp. 1082-1087.

Data is generated from the MATLAB/Simulink EV charging micro-grid model
(`../Simulink.slx`, in the repository root); the classifier is trained in PyTorch.

---

## 1. What the pipeline does

```
Simulink model  ──►  150 simulation runs   ──►  raw_runs.mat
(6 health states)    3 s each, randomised        (HDF5, 5 channels @ 10 kHz)
                     operating conditions
                                │
                                ▼
                    0.3 s windows, 50% overlap        (paper, Section V)
                                │
                                ▼
                    1-D CNN: conv+pool ×3  ──►  3 FC layers  ──►  softmax
                                │
                                ▼
                    per-class accuracy table + confusion matrix
```

### The six health states

| # | Class | How it is injected |
|---|-------|--------------------|
| 1 | `healthy` | nominal operation |
| 2 | `single_switch_open` | one of the six IGBT gates forced off (random) |
| 3 | `three_switch_open` | three of the six gates forced off (random) |
| 4 | `pv_rs_increase` | PV series resistance ramps up progressively (2–8 Ω) |
| 5 | `pv_line_to_line_fault` | partial L-L short across the PV string (1–8 Ω) |
| 6 | `dclink_esr_degradation` | DC-link capacitor ESR ramps up (3–15 Ω/s) |

### The five input channels

`Vinv_a`, `Vinv_b`, `Vinv_c` (inverter output), `Vpv` (converter output),
`Vdc` (DC-link capacitor) — exactly the three voltage sources the paper feeds
to the CNN (Section III).

---

## 2. Directory layout

```
cnn_fault_classification/
├── README.md
├── matlab/                  ← data generation (run these in MATLAB)
│   ├── gen_config.m           all sweep settings in one place
│   ├── make_run_plan.m        builds the randomised run list
│   ├── generate_dataset.m     MAIN: runs the sweep, writes raw_runs.mat
│   └── pilot_test.m           1 run per class, ~2 min smoke test
├── python/                  ← training (run these in a terminal)
│   ├── requirements.txt
│   ├── train.py               MAIN: trains the CNN
│   ├── evaluate.py            re-scores a checkpoint, optional SVM baseline
│   ├── inspect_data.py        sanity-check plots before training
│   ├── smoke_test.py          end-to-end test on synthetic data
│   └── evcnn/
│       ├── config.py          window/overlap/model/training hyper-parameters
│       ├── data.py            loading, windowing, run-level split, scaling
│       ├── model.py           the 1-D CNN
│       ├── engine.py          train / predict loops
│       └── report.py          tables, confusion matrix, curves
├── data/                    ← generated (raw_runs.mat lands here)
└── results/                 ← generated (model.pt, plots, results.txt)
```

---

## 3. Step-by-step

### Step 1 — generate the dataset (MATLAB, ~45 min)

```matlab
cd('path/to/ev-microgrid-fault-cnn')   % repository root
addpath('cnn_fault_classification/matlab')

pilot_test        % optional: 1 run per class, ~2 min, confirms everything works
generate_dataset  % the real sweep: 150 runs -> data/raw_runs.mat
```

`generate_dataset` checkpoints every 10 runs, so if it is interrupted just run
it again and it resumes. Progress is written to `generation_log.txt` in the
project root.

To change the dataset size, edit `matlab/gen_config.m`:

```matlab
cfg.runsPerClass = 25;    % 25 x 6 classes = 150 runs (~45 min)
cfg.stopTime     = 3.0;   % seconds per run (paper uses 3 s)
```

### Step 2 — set up Python (once)

```bash
cd cnn_fault_classification/python      # from the repository root
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 2b — verify the Python side works (no data needed)

```bash
python smoke_test.py
```

Builds a tiny synthetic dataset in the real file format and runs
`inspect_data.py` → `train.py` → `evaluate.py` against it. If this prints
`ALL PYTHON FILES OK` the pipeline is sound and any later failure is a data
problem, not a code problem.

### Step 3 — check the data

```bash
python inspect_data.py
```

Prints run/window counts per split and writes `results/dataset_overview.png`
showing one run per class. **Look at this before training** — if a class looks
identical to `healthy` here, the CNN cannot separate it either.

### Step 4 — train

```bash
python train.py
```

Useful flags:

```bash
python train.py --epochs 80 --bs 128 --lr 5e-4
python train.py --device cpu          # auto-detects mps on Apple silicon
python train.py --no-augment          # disable gaussian noise augmentation
python train.py --out ../results/run2 # separate output folder
```

Writes to `results/`: `model.pt`, `results.txt` (paper-style accuracy table),
`confusion_matrix.png`, `training_curves.png`, `train_log.txt`.

### Step 5 — evaluate / compare with SVM

```bash
python evaluate.py --ckpt ../results/model.pt --svm
```

The paper compares CNN against SVM in Tables 2–5; `--svm` reproduces that
comparison on the same test split.

---

## 4. Methodology notes

**Windowing.** 0.3 s windows with 50 % overlap, per the paper. At the effective
2.5 kHz rate that is 750 samples per window. The first 0.35 s of every run is
discarded so the DC-link start-up transient is not learned as a "feature".

**Run-level splitting.** Windows sliced from the *same* simulation are highly
correlated. Splitting at window level would put near-identical windows in both
train and test and report a near-100 % accuracy that means nothing. `data.py`
therefore splits by **run** (70/15/15, stratified per class). This is stricter
than the paper describes and the accuracy will be correspondingly more honest.

**Randomised operating conditions.** Every run draws a new irradiance
(150–1000 W/m²), temperature (15–45 °C), load (1000/1500/2000 W) and fault
onset time (0.5–1.5 s), so the network must learn fault *signatures* rather
than a fixed operating point or a fixed fault instant.

**Receptive field.** Three conv blocks (k = 9) each followed by a pool of 4
give a receptive field of 169 samples ≈ 68 ms, in the range of the 0.1 s
receptive field quoted in the paper.

**Classifier head.** Three fully connected layers (256→128→64) then softmax,
matching "three fully connected layers are considered" (Section V).

---

## 5. Differences from the paper worth mentioning to a reviewer

1. **One 6-class model instead of three separate ones.** The paper trains
   separate classifiers per component group (Tables 1–2 inverter, Table 3 PV,
   Tables 4–5 DC-link). This pipeline trains a single 6-class model, which is a
   harder task; per-class results are still reported so the numbers remain
   comparable.
2. **Voltage scale.** The DC bus here settles at ~173 V against the paper's
   ~100 V, so absolute amplitudes differ. Signal *shapes* and fault signatures
   match (see `../verification/paper_comparison/`).
3. **Raw PWM vs filtered output.** The paper's Fig. 4 includes a 3-phase output
   filter, so its Figs. 5–7 are filtered sinusoids. This model measures at the
   inverter terminals, so `Vinv` is raw PWM. `../verification/paper_comparison/` shows the
   filtered version for direct comparison.
4. **Run-level split** (see above) — stricter than the paper's protocol.

---

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `raw_runs.mat not found` | run `generate_dataset` in MATLAB first |
| `run too short after warm-up` | increase `cfg.stopTime` in `gen_config.m` or lower `warmup_sec` in `config.py` |
| Accuracy ~100 % immediately | you are almost certainly splitting by window, not by run — check `data.py` is unmodified |
| MATLAB sweep is slow | confirm the model solver is `FixedStepDiscrete` @ 5e-6 and `SimulationMode` is `accelerator` |
| `mps` errors on Mac | `python train.py --device cpu` |
