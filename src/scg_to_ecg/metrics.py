from __future__ import annotations

from typing import Any
import warnings

import neurokit2 as nk
import numpy as np


def reconstruction_metrics(
    true_signal: np.ndarray,
    predicted_signal: np.ndarray,
) -> dict[str, float]:
    length = min(len(true_signal), len(predicted_signal))
    true = np.asarray(true_signal[:length], dtype=np.float64)
    predicted = np.asarray(predicted_signal[:length], dtype=np.float64)
    finite = np.isfinite(true) & np.isfinite(predicted)
    true, predicted = true[finite], predicted[finite]
    if true.size == 0:
        return {key: float("nan") for key in ("MAE", "RMSE", "PRD", "PCC")}
    difference = true - predicted
    mae = float(np.mean(np.abs(difference)))
    rmse = float(np.sqrt(np.mean(difference**2)))
    energy = float(np.sum(true**2))
    prd = float(100.0 * np.sqrt(np.sum(difference**2) / energy)) if energy > 1e-12 else float("nan")
    centered_true = true - true.mean()
    centered_predicted = predicted - predicted.mean()
    denominator = float(
        np.sqrt(np.sum(centered_true**2) * np.sum(centered_predicted**2))
    )
    pcc = (
        float(np.sum(centered_true * centered_predicted) / denominator)
        if denominator > 1e-12
        else 0.0
    )
    return {"MAE": mae, "RMSE": rmse, "PRD": prd, "PCC": pcc}


def detect_r_peaks(ecg_signal: np.ndarray, fs: int) -> np.ndarray:
    x = np.nan_to_num(
        np.asarray(ecg_signal, dtype=np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if x.size < max(3, int(0.5 * fs)):
        return np.array([], dtype=np.int64)
    try:
        cleaned = nk.ecg_clean(x, sampling_rate=fs, method="neurokit")
        _, info = nk.ecg_peaks(cleaned, sampling_rate=fs, method="neurokit")
    except Exception as exc:
        warnings.warn(f"NeuroKit2 peak detection failed: {exc}", stacklevel=2)
        return np.array([], dtype=np.int64)
    peaks = np.asarray(info.get("ECG_R_Peaks", []), dtype=np.int64)
    return np.unique(peaks[(peaks >= 0) & (peaks < len(x))])


def _metric_values(rr_seconds: np.ndarray) -> dict[str, float | None]:
    rr_seconds = np.asarray(rr_seconds, dtype=np.float64)
    rr_seconds = rr_seconds[np.isfinite(rr_seconds)]
    if rr_seconds.size < 2:
        return {
            "mean_hr_bpm": None,
            "sdnn_ms": None,
            "rmssd_ms": None,
            "pnn50_percent": None,
        }
    rr_ms = rr_seconds * 1000.0
    differences = np.diff(rr_ms)
    return {
        "mean_hr_bpm": float(60.0 / rr_seconds.mean()),
        "sdnn_ms": float(np.std(rr_ms, ddof=1)),
        "rmssd_ms": float(np.sqrt(np.mean(differences**2))),
        "pnn50_percent": float(100.0 * np.mean(np.abs(differences) > 50.0)),
    }


def bootstrap_ci(
    rr_seconds: np.ndarray,
    metric_name: str,
    *,
    samples: int = 1000,
    seed: int = 1337,
) -> tuple[float | None, float | None]:
    rr_seconds = np.asarray(rr_seconds, dtype=np.float64)
    rr_seconds = rr_seconds[np.isfinite(rr_seconds)]
    if rr_seconds.size < 3:
        return None, None
    rng = np.random.default_rng(seed)
    block_length = int(max(3, min(rr_seconds.size, round(np.sqrt(rr_seconds.size)))))
    values: list[float] = []
    for _ in range(samples):
        blocks: list[np.ndarray] = []
        while sum(len(block) for block in blocks) < rr_seconds.size:
            start = int(rng.integers(0, rr_seconds.size))
            indices = (start + np.arange(block_length)) % rr_seconds.size
            blocks.append(rr_seconds[indices])
        value = _metric_values(np.concatenate(blocks)[: rr_seconds.size]).get(metric_name)
        if value is not None and np.isfinite(value):
            values.append(float(value))
    if not values:
        return None, None
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def hrv_metrics_from_peaks(
    peaks: np.ndarray,
    fs: int,
    *,
    ci_seed: int = 1337,
    with_ci: bool = True,
) -> dict[str, Any]:
    peaks = np.asarray(peaks, dtype=np.int64)
    rr_raw = np.diff(peaks) / float(fs) if peaks.size >= 2 else np.array([])
    rr_raw = rr_raw[np.isfinite(rr_raw)]
    rr_valid = rr_raw[(rr_raw >= 0.30) & (rr_raw <= 2.00)]
    result: dict[str, Any] = {
        "n_peaks": int(peaks.size),
        "n_rr_raw": int(rr_raw.size),
        "n_rr_valid": int(rr_valid.size),
        "rr_validity_percent": (
            float(100.0 * rr_valid.size / rr_raw.size) if rr_raw.size else None
        ),
        **_metric_values(rr_valid),
    }
    for offset, metric in enumerate(("sdnn_ms", "rmssd_ms", "pnn50_percent")):
        low, high = (
            bootstrap_ci(rr_valid, metric, seed=ci_seed + offset)
            if with_ci
            else (None, None)
        )
        result[f"{metric}_ci95_low"] = low
        result[f"{metric}_ci95_high"] = high
    return result


def hrv_metrics(
    ecg_signal: np.ndarray,
    fs: int,
    *,
    ci_seed: int,
    with_ci: bool = True,
) -> dict[str, Any]:
    return hrv_metrics_from_peaks(
        detect_r_peaks(ecg_signal, fs),
        fs,
        ci_seed=ci_seed,
        with_ci=with_ci,
    )


def aggregate_pairs(
    rows: list[dict[str, Any]],
    true_key: str,
    generated_key: str,
) -> dict[str, float | int]:
    pairs = [
        (float(row[true_key]), float(row[generated_key]))
        for row in rows
        if row.get(true_key) is not None and row.get(generated_key) is not None
    ]
    if not pairs:
        return {"N": 0, "MAE": float("nan"), "RMSE": float("nan"), "Bias": float("nan"), "Pearson r": float("nan"), "Max error": float("nan")}
    values = np.asarray(pairs, dtype=np.float64)
    differences = values[:, 1] - values[:, 0]
    correlation = (
        float(np.corrcoef(values[:, 0], values[:, 1])[0, 1])
        if len(values) > 1
        else float("nan")
    )
    return {
        "N": len(values),
        "MAE": float(np.mean(np.abs(differences))),
        "RMSE": float(np.sqrt(np.mean(differences**2))),
        "Bias": float(np.mean(differences)),
        "Pearson r": correlation,
        "Max error": float(np.max(np.abs(differences))),
    }

