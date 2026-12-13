"""Central configuration.

Window / overlap / receptive-field values are taken directly from the paper
(Section V): 3 s of data per run, 0.3 s window, 50% overlap, 0.1 s receptive
field, three fully connected layers.
"""
from dataclasses import dataclass, field
from typing import List


CLASSES: List[str] = [
    "healthy",
    "single_switch_open",
    "three_switch_open",
    "pv_rs_increase",
    "pv_line_to_line_fault",
    "dclink_esr_degradation",
]

CHANNELS: List[str] = ["Vinv_a", "Vinv_b", "Vinv_c", "Vpv", "Vdc"]


@dataclass
class DataConfig:
    raw_file: str = "../data/raw_runs.mat"
    fs: int = 10_000              # Hz, sampling rate of the saved signals
    window_sec: float = 0.30      # paper: "a window of 0.3 sec."
    overlap: float = 0.50         # paper: "50% overlap with the previous window"
    warmup_sec: float = 0.35      # discard start-up transient before windowing
    downsample: int = 4           # 10 kHz -> 2.5 kHz  (window = 750 samples)

    # run-level split (never window-level: windows from one run are correlated)
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15
    seed: int = 42

    # optional augmentation
    noise_std: float = 0.01       # gaussian noise as a fraction of channel std
    augment: bool = True

    @property
    def window_len(self) -> int:
        return int(self.window_sec * self.fs / self.downsample)

    @property
    def stride(self) -> int:
        return max(1, int(self.window_len * (1.0 - self.overlap)))


@dataclass
class ModelConfig:
    in_channels: int = 5
    n_classes: int = 6
    # receptive field of 0.1 s at 2.5 kHz = 250 samples; reached by stacking
    # three conv blocks with pooling (see model.py for the arithmetic)
    conv_channels: tuple = (32, 64, 128)
    kernel_size: int = 9
    pool_size: int = 4
    fc_dims: tuple = (256, 128, 64)   # paper: "three fully connected layers"
    dropout: float = 0.3


@dataclass
class TrainConfig:
    epochs: int = 60
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 12           # early stopping
    out_dir: str = "../results"
    device: str = "auto"         # "auto" | "cpu" | "cuda" | "mps"


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
