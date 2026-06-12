from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import find_peaks
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ExperimentConfig, ensure_output_directories
from .data import DatasetBundle, build_datasets, make_loader
from .models import (
    DifferentiableSpectrogram,
    FrequencyDiscriminator,
    ODEPhysiologyLoss,
    TimeDiscriminator,
    TransformerGenerator,
)
from .reporting import write_markdown
from .runtime import RuntimeOptions, maybe_compile


LOSS_KEYS = (
    "time_discriminator",
    "frequency_discriminator",
    "generator_time_adversarial",
    "generator_frequency_adversarial",
    "generator_reconstruction",
    "generator_physiology",
    "generator_total",
)


def _adam(
    parameters,
    *,
    learning_rate: float,
    betas: tuple[float, float],
    weight_decay: float,
    runtime: RuntimeOptions,
) -> torch.optim.Optimizer:
    kwargs = {
        "lr": learning_rate,
        "betas": betas,
        "weight_decay": weight_decay,
    }
    if runtime.profile == "fast" and runtime.device.type == "cuda":
        try:
            return torch.optim.Adam(parameters, fused=True, **kwargs)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.Adam(parameters, **kwargs)


def _grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


class Trainer:
    def __init__(
        self,
        cfg: ExperimentConfig,
        runtime: RuntimeOptions,
        *,
        datasets: DatasetBundle | None = None,
        validate_window_counts: bool = True,
    ) -> None:
        ensure_output_directories(cfg)
        self.cfg = cfg
        self.runtime = runtime
        self.datasets = datasets or build_datasets(cfg)
        if validate_window_counts and datasets is None:
            actual = {
                "train": len(self.datasets.train),
                "validation": len(self.datasets.validation),
                "test": len(self.datasets.test),
            }
            if actual != cfg.expected_windows:
                raise ValueError(
                    "Dataset window counts do not match the paper protocol. "
                    f"Expected {cfg.expected_windows}, found {actual}."
                )

        self.train_loader = make_loader(
            self.datasets.train,
            cfg,
            runtime,
            shuffle=True,
        )
        self.validation_loader = make_loader(
            self.datasets.validation,
            cfg,
            runtime,
            shuffle=False,
        )

        hop_length = cfg.nperseg - cfg.noverlap
        self.spectrogram = DifferentiableSpectrogram(
            n_fft=cfg.nperseg,
            hop_length=hop_length,
        ).to(runtime.device)
        frequency_bins, time_bins = self.spectrogram.output_shape(cfg.seq_len)

        self.generator_base = TransformerGenerator(
            cfg.seq_len,
            cfg.d_model,
            cfg.nhead,
            cfg.n_transformer,
            cfg.dropout,
        ).to(runtime.device)
        self.generator = maybe_compile(self.generator_base, runtime)
        self.time_discriminator = TimeDiscriminator(cfg.seq_len).to(runtime.device)
        self.frequency_discriminator = FrequencyDiscriminator(
            frequency_bins,
            time_bins,
        ).to(runtime.device)

        betas = (cfg.beta1, cfg.beta2)
        self.generator_optimizer = _adam(
            self.generator.parameters(),
            learning_rate=cfg.lr_g,
            betas=betas,
            weight_decay=cfg.weight_decay,
            runtime=runtime,
        )
        self.time_optimizer = _adam(
            self.time_discriminator.parameters(),
            learning_rate=cfg.lr_d,
            betas=betas,
            weight_decay=cfg.weight_decay,
            runtime=runtime,
        )
        self.frequency_optimizer = _adam(
            self.frequency_discriminator.parameters(),
            learning_rate=cfg.lr_d,
            betas=betas,
            weight_decay=cfg.weight_decay,
            runtime=runtime,
        )
        self.reconstruction_loss = nn.SmoothL1Loss(beta=0.5)
        self.physiology_loss = ODEPhysiologyLoss(cfg.fs, cfg.lambda_ode)
        self.scaler = _grad_scaler(runtime.amp_enabled)
        self.epoch = 0

    def _autocast(self):
        if self.runtime.amp_enabled:
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

    def _generate(self, scg: torch.Tensor) -> torch.Tensor:
        try:
            return self.generator(scg)
        except Exception as exc:
            if not self.runtime.compile_enabled or self.generator is self.generator_base:
                raise
            print(
                f"Compiled execution failed ({exc}); retrying with the eager model."
            )
            self.generator = self.generator_base
            return self.generator(scg)

    def _qrs_mask(
        self,
        ecg: torch.Tensor,
        *,
        width_ms: float = 60.0,
        multiplier: float = 3.0,
    ) -> torch.Tensor:
        values = ecg.detach().cpu().numpy()
        width = int(max(1, width_ms * self.cfg.fs / 1000.0))
        masks = []
        for sample in values[:, 0, :]:
            derivative = np.diff(sample, prepend=sample[0])
            peaks, _ = find_peaks(
                np.abs(derivative),
                distance=int(0.25 * self.cfg.fs),
            )
            mask = np.ones(len(sample), dtype=np.float32)
            for peak in peaks:
                mask[max(0, peak - width) : min(len(sample), peak + width)] = multiplier
            masks.append(mask)
        return torch.from_numpy(np.stack(masks)).to(ecg.device).unsqueeze(1)

    def _discriminator_loss(
        self,
        real_prediction: torch.Tensor,
        fake_prediction: torch.Tensor,
    ) -> torch.Tensor:
        kind = self.cfg.adv_loss_type
        if kind == "bce":
            return F.binary_cross_entropy_with_logits(
                real_prediction,
                torch.ones_like(real_prediction),
            ) + F.binary_cross_entropy_with_logits(
                fake_prediction,
                torch.zeros_like(fake_prediction),
            )
        if kind == "lsgan":
            return 0.5 * ((real_prediction - 1) ** 2).mean() + 0.5 * (
                fake_prediction**2
            ).mean()
        if kind == "hinge":
            return F.relu(1 - real_prediction).mean() + F.relu(
                1 + fake_prediction
            ).mean()
        raise ValueError(f"Unknown adversarial loss: {kind}")

    def _generator_adversarial_loss(self, prediction: torch.Tensor) -> torch.Tensor:
        kind = self.cfg.adv_loss_type
        if kind == "bce":
            return F.binary_cross_entropy_with_logits(
                prediction,
                torch.ones_like(prediction),
            )
        if kind == "lsgan":
            return 0.5 * ((prediction - 1) ** 2).mean()
        if kind == "hinge":
            return -prediction.mean()
        raise ValueError(f"Unknown adversarial loss: {kind}")

    def _backward_step(
        self,
        loss: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        *,
        clip_generator: bool = False,
    ) -> None:
        optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        if clip_generator:
            self.scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(self.generator.parameters(), max_norm=5.0)
        self.scaler.step(optimizer)

    def run_epoch(self, *, train: bool) -> dict[str, float]:
        loader = self.train_loader if train else self.validation_loader
        modules = (
            self.generator,
            self.time_discriminator,
            self.frequency_discriminator,
        )
        for module in modules:
            module.train(train)
        totals = {key: 0.0 for key in LOSS_KEYS}
        batches = 0

        gradient_context = torch.enable_grad() if train else torch.no_grad()
        with gradient_context:
            for scg, ecg in loader:
                scg = scg.to(
                    self.runtime.device,
                    non_blocking=self.runtime.non_blocking,
                )
                ecg = ecg.to(
                    self.runtime.device,
                    non_blocking=self.runtime.non_blocking,
                )
                with self._autocast():
                    generated = self._generate(scg)

                time_d_loss = torch.zeros((), device=self.runtime.device)
                frequency_d_loss = torch.zeros((), device=self.runtime.device)
                if train and self.epoch > self.cfg.warmup_epochs:
                    with self._autocast():
                        time_d_loss = self._discriminator_loss(
                            self.time_discriminator(ecg),
                            self.time_discriminator(generated.detach()),
                        )
                    self._backward_step(time_d_loss, self.time_optimizer)

                    with torch.no_grad(), self._autocast():
                        real_spectrum = self.spectrogram(ecg[:, 0, :])
                        fake_spectrum = self.spectrogram(generated[:, 0, :].detach())
                    with self._autocast():
                        frequency_d_loss = self._discriminator_loss(
                            self.frequency_discriminator(real_spectrum),
                            self.frequency_discriminator(fake_spectrum),
                        )
                    self._backward_step(
                        frequency_d_loss,
                        self.frequency_optimizer,
                    )

                with self._autocast():
                    mask = self._qrs_mask(ecg)
                    qrs_loss = (mask * torch.abs(generated - ecg)).mean()
                    huber_loss = self.reconstruction_loss(generated, ecg)
                    reconstruction = 0.5 * qrs_loss + 0.5 * huber_loss
                    physiology = self.physiology_loss(scg, generated)
                    if self.epoch > self.cfg.warmup_epochs:
                        generator_time = self._generator_adversarial_loss(
                            self.time_discriminator(generated)
                        )
                        generated_spectrum = self.spectrogram(generated[:, 0, :])
                        generator_frequency = self._generator_adversarial_loss(
                            self.frequency_discriminator(generated_spectrum)
                        )
                    else:
                        generator_time = torch.zeros((), device=self.runtime.device)
                        generator_frequency = torch.zeros((), device=self.runtime.device)
                    generator_total = (
                        generator_time
                        + generator_frequency
                        + self.cfg.lambda_recon * reconstruction
                        + physiology
                    )

                if train:
                    self._backward_step(
                        generator_total,
                        self.generator_optimizer,
                        clip_generator=True,
                    )
                    self.scaler.update()

                values = {
                    "time_discriminator": time_d_loss,
                    "frequency_discriminator": frequency_d_loss,
                    "generator_time_adversarial": generator_time,
                    "generator_frequency_adversarial": generator_frequency,
                    "generator_reconstruction": reconstruction,
                    "generator_physiology": physiology,
                    "generator_total": generator_total,
                }
                for key, value in values.items():
                    totals[key] += float(value.detach().float().cpu())
                batches += 1

        return {key: value / max(1, batches) for key, value in totals.items()}

    def _checkpoint_payload(self, epoch: int) -> dict[str, Any]:
        config = asdict(self.cfg)
        for key, value in list(config.items()):
            if isinstance(value, Path):
                config[key] = str(value)
        return {
            "generator": self.generator_base.state_dict(),
            "time_discriminator": self.time_discriminator.state_dict(),
            "frequency_discriminator": self.frequency_discriminator.state_dict(),
            "config": config,
            "epoch": epoch,
        }

    def train(self, *, save_checkpoints: bool = True) -> Path:
        best_loss = float("inf")
        best_epoch = 0
        history: list[tuple[int, dict[str, float], dict[str, float]]] = []
        for epoch in range(1, self.cfg.epochs + 1):
            self.epoch = epoch
            train_metrics = self.run_epoch(train=True)
            validation_metrics = self.run_epoch(train=False)
            history.append((epoch, train_metrics, validation_metrics))
            monitored = validation_metrics["generator_total"]
            print(
                f"Epoch {epoch:03d} | train total={train_metrics['generator_total']:.4f} "
                f"| validation total={monitored:.4f}"
            )
            if save_checkpoints and monitored < best_loss:
                best_loss = monitored
                best_epoch = epoch
                torch.save(
                    self._checkpoint_payload(epoch),
                    self.cfg.checkpoint_dir / "best.pt",
                )
            if save_checkpoints and epoch % self.cfg.save_every == 0:
                torch.save(
                    self.generator_base.state_dict(),
                    self.cfg.checkpoint_dir / f"generator_epoch_{epoch:03d}.pt",
                )

        rows = [
            "# Training Summary",
            "",
            f"- Experiment: `{self.cfg.experiment_name}`",
            f"- Device: `{self.runtime.device}`",
            f"- Profile: `{self.runtime.profile}`",
            f"- AMP enabled: `{self.runtime.amp_enabled}`",
            f"- Epochs: `{self.cfg.epochs}`",
            f"- Batch size: `{self.cfg.batch_size}`",
            f"- Train windows: `{len(self.datasets.train)}`",
            f"- Validation windows: `{len(self.datasets.validation)}`",
            f"- Test windows: `{len(self.datasets.test)}`",
            f"- Best epoch: `{best_epoch if save_checkpoints else 'not saved'}`",
            "",
            "| Epoch | Train total | Validation total |",
            "|---:|---:|---:|",
        ]
        rows.extend(
            f"| {epoch} | {train_values['generator_total']:.6f} | "
            f"{validation_values['generator_total']:.6f} |"
            for epoch, train_values, validation_values in history
        )
        report = write_markdown(
            self.cfg.output_dir,
            "training_summary",
            f"{self.runtime.profile}_epochs-{self.cfg.epochs}",
            "\n".join(rows),
        )
        print(f"Saved training report: {report}")
        return report


def load_generator_checkpoint(
    cfg: ExperimentConfig,
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[TransformerGenerator, int | None]:
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. This code-only release requires training first."
        )
    model = TransformerGenerator(
        cfg.seq_len,
        cfg.d_model,
        cfg.nhead,
        cfg.n_transformer,
        cfg.dropout,
    ).to(device)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    state = checkpoint.get("generator", checkpoint.get("G", checkpoint))
    model.load_state_dict(state)
    model.eval()
    epoch = checkpoint.get("epoch") if isinstance(checkpoint, dict) else None
    return model, int(epoch) if epoch is not None else None
