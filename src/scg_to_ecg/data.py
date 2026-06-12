from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt
import torch
from torch.utils.data import DataLoader, Dataset
import wfdb

from .config import ExperimentConfig
from .runtime import RuntimeOptions


def _seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)


def bandpass(
    signal: np.ndarray,
    fs: int,
    low_hz: float,
    high_hz: float,
    order: int,
) -> np.ndarray:
    nyquist = 0.5 * fs
    sos = butter(order, [low_hz / nyquist, high_hz / nyquist], btype="band", output="sos")
    return sosfiltfilt(sos, signal)


def notch(signal: np.ndarray, fs: int, frequency: float, quality: float) -> np.ndarray:
    b, a = iirnotch(frequency, quality, fs)
    return filtfilt(b, a, signal)


def finite_signal(signal: np.ndarray) -> np.ndarray:
    x = np.asarray(signal, dtype=np.float32)
    if np.isfinite(x).all():
        return x
    median = float(np.nanmedian(x))
    if not np.isfinite(median):
        median = 0.0
    return np.where(np.isfinite(x), x, median).astype(np.float32)


def _safe_filter(function, signal: np.ndarray, *args) -> np.ndarray:
    try:
        return function(signal, *args)
    except (ValueError, FloatingPointError):
        return signal


def robust_record_scale(
    signal: np.ndarray,
    low: float = 5.0,
    high: float = 95.0,
    epsilon: float = 1e-6,
    clip: float = 5.0,
) -> np.ndarray:
    x = finite_signal(signal)
    median = float(np.median(x))
    low_value, high_value = np.percentile(x, [low, high]).astype(np.float64)
    scale = 0.5 * (high_value - low_value)
    if not np.isfinite(scale) or scale < epsilon:
        mad = float(np.median(np.abs(x - median)))
        scale = max(1.4826 * mad, epsilon)
    y = np.clip((x - median) / scale, -clip, clip)
    return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def preprocess_pair(
    ecg: np.ndarray,
    scg: np.ndarray,
    fs_raw: int,
    cfg: ExperimentConfig,
) -> tuple[np.ndarray, np.ndarray]:
    ecg = finite_signal(ecg)
    scg = finite_signal(scg)
    ecg = _safe_filter(notch, ecg, fs_raw, cfg.notch_freq, cfg.notch_q)
    scg = _safe_filter(notch, scg, fs_raw, cfg.notch_freq, cfg.notch_q)
    ecg = _safe_filter(bandpass, ecg, fs_raw, *cfg.ecg_bp, cfg.bp_order)
    scg = _safe_filter(bandpass, scg, fs_raw, *cfg.scg_bp, cfg.bp_order)

    ecg_ds = resample_poly(ecg, cfg.fs, fs_raw).astype(np.float32)
    scg_ds = resample_poly(scg, cfg.fs, fs_raw).astype(np.float32)
    ecg_ds = robust_record_scale(ecg_ds)
    scg_ds = robust_record_scale(scg_ds)

    def standardize(x: np.ndarray) -> np.ndarray:
        median = float(np.median(x))
        std = float(np.std(x))
        if not np.isfinite(std) or std < 1e-6:
            std = 1e-6
        return np.nan_to_num(
            (x - median) / std,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).astype(np.float32)

    return standardize(ecg_ds), standardize(scg_ds)


def window_segments(signal: np.ndarray, window: int, hop: int) -> np.ndarray:
    starts = np.arange(0, len(signal) - window + 1, hop)
    if starts.size == 0:
        return np.zeros((0, window), dtype=signal.dtype)
    return np.stack([signal[start : start + window] for start in starts])


def record_path(data_root: Path, record_id: str) -> Path:
    path = data_root / f"{record_id}.hea"
    if not path.exists() or not path.with_suffix(".dat").exists():
        raise FileNotFoundError(
            f"Missing CEBSDB record '{record_id}' under {data_root}. "
            "Run `python -m scg_to_ecg download` first."
        )
    return path


def load_record(
    path: str | Path,
    cfg: ExperimentConfig,
) -> tuple[np.ndarray, np.ndarray, int]:
    path = Path(path)
    base = path.with_suffix("")
    record = wfdb.rdrecord(str(base))
    values = record.p_signal
    if values is None:
        raise ValueError(f"WFDB physical signal conversion failed for {base}")
    values = np.asarray(values, dtype=np.float32)
    labels = [str(label).lower().strip() for label in record.sig_name]
    fs_raw = int(round(float(record.fs)))

    scg_index = next(
        (i for i, label in enumerate(labels) if "scg" in label or "seismo" in label),
        None,
    )
    forced = cfg.ecg_label.lower().strip()
    ecg_index = next(
        (i for i, label in enumerate(labels) if label in {forced, f"lead {forced}"}),
        None,
    )
    if ecg_index is None or scg_index is None:
        raise ValueError(
            f"Could not find ECG lead '{cfg.ecg_label}' and SCG channels in {base}. "
            f"Available channels: {labels}"
        )
    return finite_signal(values[:, ecg_index]), finite_signal(values[:, scg_index]), fs_raw


class CEBSDataset(Dataset):
    def __init__(
        self,
        record_ids: Iterable[str],
        cfg: ExperimentConfig,
        *,
        augment: bool,
        max_windows_per_record: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.augment = augment
        self.samples: list[tuple[np.ndarray, np.ndarray]] = []
        self.window_to_record: list[str] = []
        self._prepare(tuple(record_ids), max_windows_per_record)

    def _prepare(
        self,
        record_ids: tuple[str, ...],
        max_windows_per_record: int | None,
    ) -> None:
        for record_id in record_ids:
            ecg_raw, scg_raw, fs_raw = load_record(record_path(self.cfg.data_root, record_id), self.cfg)
            ecg, scg = preprocess_pair(ecg_raw, scg_raw, fs_raw, self.cfg)
            ecg_windows = window_segments(ecg, self.cfg.seq_len, self.cfg.hop_len)
            scg_windows = window_segments(scg, self.cfg.seq_len, self.cfg.hop_len)
            count = min(len(ecg_windows), len(scg_windows))
            if max_windows_per_record is not None:
                count = min(count, max_windows_per_record)
            for index in range(count):
                ecg_window = np.asarray(ecg_windows[index], dtype=np.float32)
                scg_window = np.asarray(scg_windows[index], dtype=np.float32)
                if float(np.std(ecg_window)) < 1e-4:
                    ecg_window = ecg_window + (
                        1e-3 * np.random.randn(*ecg_window.shape).astype(np.float32)
                    )
                if float(np.std(scg_window)) < 1e-4:
                    scg_window = scg_window + (
                        1e-3 * np.random.randn(*scg_window.shape).astype(np.float32)
                    )
                self.samples.append(
                    (
                        scg_window,
                        ecg_window,
                    )
                )
                self.window_to_record.append(record_id)

    def __len__(self) -> int:
        return len(self.samples)

    def _augment_scg(self, signal: np.ndarray) -> np.ndarray:
        x = signal.copy().astype(np.float32)
        x *= 1.0 + np.random.uniform(-0.05, 0.05)
        max_shift = max(1, int(0.05 * len(x)))
        shift = int(np.random.randint(-max_shift, max_shift + 1))
        if shift:
            x = np.roll(x, shift)
            if shift > 0:
                x[:shift] = 0.0
            else:
                x[shift:] = 0.0
        sigma = 0.01 * max(1.0, float(np.std(x)))
        x += np.random.randn(*x.shape).astype(np.float32) * sigma
        if np.random.rand() < 0.15:
            factor = 1.0 + np.random.uniform(-0.01, 0.01)
            original_length = len(x)
            resized_length = max(1, int(round(original_length * factor)))
            x = np.interp(
                np.linspace(0, original_length - 1, resized_length),
                np.arange(original_length),
                x,
            ).astype(np.float32)
            if len(x) > original_length:
                start = (len(x) - original_length) // 2
                x = x[start : start + original_length]
            elif len(x) < original_length:
                total = original_length - len(x)
                x = np.pad(x, (total // 2, total - total // 2))
        return np.clip(x, -10.0, 10.0).astype(np.float32)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        scg, ecg = self.samples[index]
        if self.augment and np.random.rand() < 0.9:
            scg = self._augment_scg(scg)
        return torch.from_numpy(scg[None, :]), torch.from_numpy(ecg[None, :])


@dataclass
class DatasetBundle:
    train: CEBSDataset
    validation: CEBSDataset
    test: CEBSDataset


def validate_protocol(cfg: ExperimentConfig) -> None:
    records = cfg.all_records
    if len(records) != 60 or len(set(records)) != 60:
        raise ValueError("The paper protocol must contain exactly 60 unique record IDs.")
    if (len(cfg.train_records), len(cfg.validation_records), len(cfg.test_records)) != (42, 6, 12):
        raise ValueError("The paper protocol must preserve the 42/6/12 record split.")


def build_datasets(
    cfg: ExperimentConfig,
    *,
    max_windows_per_record: int | None = None,
) -> DatasetBundle:
    validate_protocol(cfg)
    return DatasetBundle(
        train=CEBSDataset(
            cfg.train_records,
            cfg,
            augment=True,
            max_windows_per_record=max_windows_per_record,
        ),
        validation=CEBSDataset(
            cfg.validation_records,
            cfg,
            augment=False,
            max_windows_per_record=max_windows_per_record,
        ),
        test=CEBSDataset(
            cfg.test_records,
            cfg,
            augment=False,
            max_windows_per_record=max_windows_per_record,
        ),
    )


def make_loader(
    dataset: Dataset,
    cfg: ExperimentConfig,
    runtime: RuntimeOptions,
    *,
    shuffle: bool,
    batch_size: int | None = None,
) -> DataLoader:
    workers = max(0, cfg.num_workers)
    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size or cfg.batch_size,
        "shuffle": shuffle,
        "drop_last": False,
        "num_workers": workers,
        "pin_memory": runtime.device.type == "cuda",
        "worker_init_fn": _seed_worker,
    }
    if workers > 0:
        kwargs.update(
            {
                "persistent_workers": runtime.profile == "fast",
                "prefetch_factor": 2,
            }
        )
    return DataLoader(**kwargs)
