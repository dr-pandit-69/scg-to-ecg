from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(
    os.environ.get("SCG_TO_ECG_ROOT", Path(__file__).resolve().parents[2])
).expanduser().resolve()
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "paper_protocol.json"


def _absolute_from_root(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_name: str
    seed: int
    data_root: Path
    checkpoint_dir: Path
    output_dir: Path
    reference_results_dir: Path
    fs_raw: int
    fs: int
    win_sec: float
    hop_sec: float
    ecg_bp: tuple[float, float]
    scg_bp: tuple[float, float]
    notch_freq: float
    notch_q: float
    bp_order: int
    ecg_label: str
    d_model: int
    nhead: int
    n_transformer: int
    dropout: float
    nperseg: int
    noverlap: int
    batch_size: int
    epochs: int
    warmup_epochs: int
    lr_g: float
    lr_d: float
    beta1: float
    beta2: float
    weight_decay: float
    lambda_recon: float
    lambda_ode: float
    adv_loss_type: str
    save_every: int
    num_workers: int
    train_records: tuple[str, ...]
    validation_records: tuple[str, ...]
    test_records: tuple[str, ...]
    expected_windows: dict[str, int]

    @property
    def seq_len(self) -> int:
        return int(self.win_sec * self.fs)

    @property
    def hop_len(self) -> int:
        return int(self.hop_sec * self.fs)

    @property
    def all_records(self) -> tuple[str, ...]:
        return self.train_records + self.validation_records + self.test_records


def load_config(
    path: str | Path = DEFAULT_CONFIG,
    *,
    data_root: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    batch_size: int | None = None,
    epochs: int | None = None,
    num_workers: int | None = None,
) -> ExperimentConfig:
    config_path = Path(path).expanduser()
    if not config_path.is_absolute():
        candidate = (Path.cwd() / config_path).resolve()
        config_path = candidate if candidate.exists() else (PROJECT_ROOT / config_path).resolve()
    raw: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    paths = raw["paths"]
    signal = raw["signal"]
    model = raw["model"]
    training = raw["training"]
    protocol = raw["protocol"]

    config = ExperimentConfig(
        experiment_name=str(raw["experiment_name"]),
        seed=int(raw["seed"]),
        data_root=_absolute_from_root(data_root or paths["data_root"]),
        checkpoint_dir=_absolute_from_root(checkpoint_dir or paths["checkpoint_dir"]),
        output_dir=_absolute_from_root(output_dir or paths["output_dir"]),
        reference_results_dir=_absolute_from_root(paths["reference_results_dir"]),
        fs_raw=int(signal["raw_sampling_rate"]),
        fs=int(signal["sampling_rate"]),
        win_sec=float(signal["window_seconds"]),
        hop_sec=float(signal["hop_seconds"]),
        ecg_bp=tuple(float(x) for x in signal["ecg_bandpass_hz"]),
        scg_bp=tuple(float(x) for x in signal["scg_bandpass_hz"]),
        notch_freq=float(signal["notch_hz"]),
        notch_q=float(signal["notch_q"]),
        bp_order=int(signal["filter_order"]),
        ecg_label=str(signal["ecg_lead"]),
        d_model=int(model["d_model"]),
        nhead=int(model["attention_heads"]),
        n_transformer=int(model["transformer_layers"]),
        dropout=float(model["dropout"]),
        nperseg=int(model["spectrogram_n_fft"]),
        noverlap=int(model["spectrogram_overlap"]),
        batch_size=int(training["batch_size"] if batch_size is None else batch_size),
        epochs=int(training["epochs"] if epochs is None else epochs),
        warmup_epochs=int(training["warmup_epochs"]),
        lr_g=float(training["generator_learning_rate"]),
        lr_d=float(training["discriminator_learning_rate"]),
        beta1=float(training["adam_beta1"]),
        beta2=float(training["adam_beta2"]),
        weight_decay=float(training["weight_decay"]),
        lambda_recon=float(training["reconstruction_weight"]),
        lambda_ode=float(training["physiology_weight"]),
        adv_loss_type=str(training["adversarial_loss"]),
        save_every=int(training["save_every"]),
        num_workers=int(training["num_workers"] if num_workers is None else num_workers),
        train_records=tuple(protocol["train_records"]),
        validation_records=tuple(protocol["validation_records"]),
        test_records=tuple(protocol["test_records"]),
        expected_windows={str(k): int(v) for k, v in protocol["expected_windows"].items()},
    )
    if config.batch_size < 1:
        raise ValueError("batch_size must be positive")
    if config.epochs < 1:
        raise ValueError("epochs must be positive")
    if config.num_workers < 0:
        raise ValueError("num_workers cannot be negative")
    return config


def ensure_output_directories(cfg: ExperimentConfig) -> None:
    cfg.data_root.mkdir(parents=True, exist_ok=True)
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
