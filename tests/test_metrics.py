import numpy as np

from scg_to_ecg.metrics import (
    aggregate_pairs,
    hrv_metrics_from_peaks,
    reconstruction_metrics,
)


def test_identical_reconstruction_metrics() -> None:
    signal = np.asarray([0.0, 1.0, -1.0, 0.5], dtype=np.float32)
    metrics = reconstruction_metrics(signal, signal.copy())
    assert metrics["MAE"] == 0.0
    assert metrics["RMSE"] == 0.0
    assert metrics["PRD"] == 0.0
    assert np.isclose(metrics["PCC"], 1.0)


def test_regular_peaks_produce_expected_hrv() -> None:
    peaks = np.arange(0, 11 * 500, 500)
    metrics = hrv_metrics_from_peaks(peaks, 500, with_ci=False)
    assert metrics["n_peaks"] == 11
    assert metrics["rr_validity_percent"] == 100.0
    assert np.isclose(metrics["mean_hr_bpm"], 60.0)
    assert np.isclose(metrics["sdnn_ms"], 0.0)
    assert np.isclose(metrics["rmssd_ms"], 0.0)
    assert np.isclose(metrics["pnn50_percent"], 0.0)


def test_pair_aggregation() -> None:
    rows = [
        {"true": 1.0, "generated": 2.0},
        {"true": 3.0, "generated": 3.0},
    ]
    summary = aggregate_pairs(rows, "true", "generated")
    assert summary["N"] == 2
    assert np.isclose(summary["MAE"], 0.5)
    assert np.isclose(summary["Bias"], 0.5)
    assert np.isclose(summary["Max error"], 1.0)
