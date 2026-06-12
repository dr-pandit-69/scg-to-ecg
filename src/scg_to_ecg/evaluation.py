from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import torch

from .config import ExperimentConfig
from .data import load_record, preprocess_pair, record_path, window_segments
from .metrics import aggregate_pairs, hrv_metrics, reconstruction_metrics
from .reporting import safe_name, timestamp, write_markdown
from .runtime import RuntimeOptions
from .training import load_generator_checkpoint


def record_sort_key(record_id: str) -> tuple[int, int]:
    order = {"b": 0, "m": 1, "p": 2}
    return order.get(record_id[0].lower(), 3), int(record_id[1:])


def condition_name(record_id: str) -> str:
    return {
        "b": "Basal",
        "m": "Music",
        "p": "Post-Music",
    }.get(record_id[0].lower(), "Unknown")


def _autocast(runtime: RuntimeOptions):
    if runtime.amp_enabled:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def reconstruct_generated_ecg(
    model: torch.nn.Module,
    scg: np.ndarray,
    cfg: ExperimentConfig,
    runtime: RuntimeOptions,
) -> tuple[np.ndarray, np.ndarray]:
    windows = window_segments(scg, cfg.seq_len, cfg.hop_len)
    if windows.size == 0:
        return np.array([], dtype=np.float32), np.zeros(len(scg), dtype=bool)
    reconstruction = np.zeros(len(scg), dtype=np.float64)
    weights = np.zeros(len(scg), dtype=np.float64)
    model.eval()
    with torch.inference_mode():
        for first in range(0, len(windows), cfg.batch_size):
            batch = torch.from_numpy(
                windows[first : first + cfg.batch_size, None, :].astype(np.float32)
            ).to(runtime.device, non_blocking=runtime.non_blocking)
            with _autocast(runtime):
                predictions = model(batch)[:, 0, :]
            values = predictions.float().cpu().numpy()
            for offset, prediction in enumerate(values):
                index = first + offset
                start = index * cfg.hop_len
                end = start + cfg.seq_len
                reconstruction[start:end] += prediction[: cfg.seq_len]
                weights[start:end] += 1.0
    covered = weights > 0
    reconstruction[covered] /= weights[covered]
    return reconstruction[covered].astype(np.float32), covered


def evaluate_reconstruction(
    cfg: ExperimentConfig,
    runtime: RuntimeOptions,
    checkpoint_path: str | Path,
) -> Path:
    model, epoch = load_generator_checkpoint(cfg, checkpoint_path, runtime.device)
    rows: list[dict[str, Any]] = []
    for record_id in sorted(cfg.test_records, key=record_sort_key):
        ecg_raw, scg_raw, fs_raw = load_record(record_path(cfg.data_root, record_id), cfg)
        ecg, scg = preprocess_pair(ecg_raw, scg_raw, fs_raw, cfg)
        generated, covered = reconstruct_generated_ecg(model, scg, cfg, runtime)
        true_signal = ecg[covered] if covered.size else np.array([], dtype=np.float32)
        values = reconstruction_metrics(true_signal, generated)
        rows.append(
            {
                "record": record_id,
                "condition": condition_name(record_id),
                **values,
            }
        )
        print(
            f"{record_id}: MAE={values['MAE']:.4f}, RMSE={values['RMSE']:.4f}, "
            f"PRD={values['PRD']:.4f}, PCC={values['PCC']:.4f}"
        )

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["condition"]].append(row)
    condition_rows = []
    for condition in ("Basal", "Music", "Post-Music"):
        values = grouped[condition]
        condition_rows.append(
            {
                "condition": condition,
                **{
                    metric: float(np.mean([row[metric] for row in values]))
                    for metric in ("MAE", "RMSE", "PRD", "PCC")
                },
            }
        )

    lines = [
        "# Reconstruction Evaluation",
        "",
        f"- Checkpoint: `{Path(checkpoint_path).resolve()}`",
        f"- Checkpoint epoch: `{epoch}`",
        f"- Device: `{runtime.device}`",
        f"- Profile: `{runtime.profile}`",
        f"- Test records: `{len(rows)}`",
        "",
        "## Condition-Wise Results",
        "",
        "| Condition | MAE | RMSE | PRD | PCC |",
        "|---|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {row['condition']} | {row['MAE']:.3f} | {row['RMSE']:.3f} | "
        f"{row['PRD']:.3f} | {row['PCC']:.4f} |"
        for row in condition_rows
    )
    lines.extend(
        [
            "",
            "## Per-Record Results",
            "",
            "| Record | Condition | MAE | RMSE | PRD | PCC |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    lines.extend(
        f"| {row['record']} | {row['condition']} | {row['MAE']:.6f} | "
        f"{row['RMSE']:.6f} | {row['PRD']:.6f} | {row['PCC']:.6f} |"
        for row in rows
    )
    report = write_markdown(
        cfg.output_dir,
        "reconstruction_evaluation",
        f"{runtime.profile}_test-12",
        "\n".join(lines),
    )
    print(f"Saved reconstruction report: {report}")
    return report


def _bland_altman_plot(
    rows: list[dict[str, Any]],
    output_dir: Path,
    run_timestamp: str,
) -> tuple[Path, float, float]:
    pairs = np.asarray(
        [
            (row["true_mean_hr_bpm"], row["generated_mean_hr_bpm"])
            for row in rows
            if row.get("true_mean_hr_bpm") is not None
            and row.get("generated_mean_hr_bpm") is not None
        ],
        dtype=np.float64,
    )
    differences = pairs[:, 1] - pairs[:, 0]
    averages = pairs.mean(axis=1)
    bias = float(differences.mean())
    half_width = (
        1.96 * float(np.std(differences, ddof=1)) if len(differences) > 1 else 0.0
    )
    path = output_dir / f"bland_altman_hr_neurokit_{run_timestamp}.png"
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(averages, differences, s=34, alpha=0.8)
    axis.axhline(bias, color="black", label=f"Bias {bias:.3f} bpm")
    axis.axhline(bias + half_width, color="tab:red", linestyle="--")
    axis.axhline(bias - half_width, color="tab:red", linestyle="--")
    axis.set_xlabel("Mean HR of reference and generated ECG (bpm)")
    axis.set_ylabel("Generated - reference HR (bpm)")
    axis.set_title("Bland-Altman Heart-Rate Agreement")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return path, bias, half_width


def evaluate_hrv(
    cfg: ExperimentConfig,
    runtime: RuntimeOptions,
    checkpoint_path: str | Path,
    *,
    with_ci: bool = True,
) -> Path:
    model, epoch = load_generator_checkpoint(cfg, checkpoint_path, runtime.device)
    rows: list[dict[str, Any]] = []
    for record_id in sorted(cfg.all_records, key=record_sort_key):
        ecg_raw, scg_raw, fs_raw = load_record(record_path(cfg.data_root, record_id), cfg)
        ecg, scg = preprocess_pair(ecg_raw, scg_raw, fs_raw, cfg)
        generated, _ = reconstruct_generated_ecg(model, scg, cfg, runtime)
        true_values = hrv_metrics(
            ecg,
            cfg.fs,
            ci_seed=cfg.seed,
            with_ci=with_ci,
        )
        generated_values = hrv_metrics(
            generated,
            cfg.fs,
            ci_seed=cfg.seed + 1000,
            with_ci=with_ci,
        )
        row = {"record": record_id}
        for key, value in true_values.items():
            row[f"true_{key}"] = value
        for key, value in generated_values.items():
            row[f"generated_{key}"] = value
        rows.append(row)
        true_hr = row.get("true_mean_hr_bpm")
        generated_hr = row.get("generated_mean_hr_bpm")
        error = (
            abs(float(generated_hr) - float(true_hr))
            if true_hr is not None and generated_hr is not None
            else float("nan")
        )
        print(f"{record_id}: HR absolute error={error:.4f} bpm")

    metrics = (
        ("Mean HR (bpm)", "mean_hr_bpm"),
        ("SDNN (ms)", "sdnn_ms"),
        ("RMSSD (ms)", "rmssd_ms"),
        ("pNN50 (%)", "pnn50_percent"),
    )
    aggregate = [
        (
            label,
            aggregate_pairs(rows, f"true_{key}", f"generated_{key}"),
        )
        for label, key in metrics
    ]
    run_timestamp = timestamp()
    plot_path, bias, half_width = _bland_altman_plot(
        rows,
        cfg.output_dir,
        run_timestamp,
    )
    lines = [
        "# Heart-Rate and HRV Evaluation",
        "",
        f"- Checkpoint: `{Path(checkpoint_path).resolve()}`",
        f"- Checkpoint epoch: `{epoch}`",
        f"- Device: `{runtime.device}`",
        f"- Profile: `{runtime.profile}`",
        f"- NeuroKit2: `{nk.__version__}`",
        f"- Records evaluated: `{len(rows)}`",
        f"- Bootstrap confidence intervals: `{with_ci}`",
        "",
        "## Aggregate Agreement",
        "",
        "| Metric | MAE | RMSE | Bias | Pearson r | Max error |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {label} | {values['MAE']:.4f} | {values['RMSE']:.4f} | "
        f"{values['Bias']:.4f} | {values['Pearson r']:.4f} | "
        f"{values['Max error']:.4f} |"
        for label, values in aggregate
    )
    lines.extend(
        [
            "",
            "## Bland-Altman Mean HR",
            "",
            f"- Bias: `{bias:.4f} bpm`",
            f"- 95% limits-of-agreement half-width: `{half_width:.4f} bpm`",
            f"- Plot: [{plot_path.name}]({plot_path.name})",
            "",
            "## Per-Record Summary",
            "",
            "| Record | True peaks | Generated peaks | True HR | Generated HR | True SDNN | Generated SDNN |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        def value(key: str) -> str:
            item = row.get(key)
            return "" if item is None else f"{float(item):.3f}"

        lines.append(
            f"| {row['record']} | {row['true_n_peaks']} | "
            f"{row['generated_n_peaks']} | {value('true_mean_hr_bpm')} | "
            f"{value('generated_mean_hr_bpm')} | {value('true_sdnn_ms')} | "
            f"{value('generated_sdnn_ms')} |"
        )
    report_name = (
        cfg.output_dir
        / f"{safe_name('hrv_evaluation')}_{safe_name(runtime.profile)}_"
        f"records-60_{run_timestamp}.md"
    )
    report_name.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"Saved HRV report: {report_name}")
    return report_name
