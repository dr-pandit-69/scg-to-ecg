from __future__ import annotations

import math

import numpy as np
from scipy.signal import find_peaks
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 10000) -> None:
        super().__init__()
        encoding = torch.zeros(max_len, d_model)
        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        divisor = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        encoding[:, 0::2] = torch.sin(position * divisor)
        encoding[:, 1::2] = torch.cos(position * divisor)
        self.register_buffer("pe", encoding.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class TransformerGenerator(nn.Module):
    def __init__(
        self,
        seq_len: int,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(1, d_model, 15, 2, 7),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, 15, 2, 7),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.pos = PositionalEncoding(d_model, max_len=seq_len // 4 + 10)
        layer = nn.TransformerEncoderLayer(
            d_model,
            nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(d_model, d_model, 4, 2, 1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.ConvTranspose1d(d_model, 1, 4, 2, 1),
        )

    def forward(self, scg: torch.Tensor) -> torch.Tensor:
        hidden = self.enc(scg).transpose(1, 2)
        hidden = self.tr(self.pos(hidden)).transpose(1, 2)
        return self.dec(hidden)


class TimeDiscriminator(nn.Module):
    def __init__(self, seq_len: int, base: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, base, 11, 2, 5),
            nn.LeakyReLU(0.2),
            nn.Conv1d(base, base * 2, 11, 2, 5),
            nn.BatchNorm1d(base * 2),
            nn.LeakyReLU(0.2),
            nn.Conv1d(base * 2, base * 4, 11, 2, 5),
            nn.BatchNorm1d(base * 4),
            nn.LeakyReLU(0.2),
            nn.Conv1d(base * 4, base * 8, 11, 2, 5),
            nn.BatchNorm1d(base * 8),
            nn.LeakyReLU(0.2),
        )
        with torch.no_grad():
            size = self.net(torch.zeros(1, 1, seq_len)).numel()
        self.fc = nn.Linear(size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.net(x)
        return self.fc(features.reshape(features.size(0), -1))


class FrequencyDiscriminator(nn.Module):
    def __init__(self, frequency_bins: int, time_bins: int, base: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, base, 3, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(base, base * 2, 3, 2, 1),
            nn.BatchNorm2d(base * 2),
            nn.LeakyReLU(0.2),
            nn.Conv2d(base * 2, base * 4, 3, 2, 1),
            nn.BatchNorm2d(base * 4),
            nn.LeakyReLU(0.2),
        )
        with torch.no_grad():
            size = self.net(torch.zeros(1, 1, frequency_bins, time_bins)).numel()
        self.fc = nn.Linear(size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.net(x)
        return self.fc(features.reshape(features.size(0), -1))


class DifferentiableSpectrogram(nn.Module):
    def __init__(self, n_fft: int = 256, hop_length: int = 128) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stft = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=self.window,
            center=False,
            return_complex=True,
        )
        return torch.log1p(stft.abs()).unsqueeze(1)

    def output_shape(self, seq_len: int) -> tuple[int, int]:
        return self.n_fft // 2 + 1, (seq_len - self.n_fft) // self.hop_length + 1


class ECGSimulator:
    def __init__(self, fs: int) -> None:
        self.fs = fs
        self.theta = {"P": -0.6, "Q": -0.05, "R": 0.0, "S": 0.05, "T": 0.7}
        self.amplitude = {"P": 0.12, "Q": -0.05, "R": 1.0, "S": -0.15, "T": 0.35}
        self.sigma = {"P": 0.10, "Q": 0.02, "R": 0.02, "S": 0.02, "T": 0.15}

    def simulate_batch(self, duration_seconds: float, heart_rates: np.ndarray) -> np.ndarray:
        length = int(duration_seconds * self.fs)
        time = np.arange(length, dtype=np.float64) / self.fs
        angular_frequency = 2.0 * np.pi * (heart_rates / 60.0)
        phase = (angular_frequency[:, None] * time[None, :] + np.pi) % (2 * np.pi) - np.pi
        ecg = np.zeros((len(heart_rates), length), dtype=np.float64)
        for wave in ("P", "Q", "R", "S", "T"):
            difference = np.angle(np.exp(1j * (phase - self.theta[wave])))
            ecg += self.amplitude[wave] * np.exp(
                -0.5 * (difference / self.sigma[wave]) ** 2
            )
        return ((ecg - ecg.mean(axis=1, keepdims=True)) / (
            ecg.std(axis=1, keepdims=True) + 1e-8
        )).astype(np.float32)


def estimate_heart_rate(scg_window: np.ndarray, fs: int) -> float:
    x = np.abs(scg_window - scg_window.mean())
    peaks, _ = find_peaks(x, distance=int(0.3 * fs), height=np.percentile(x, 75))
    if len(peaks) >= 2:
        intervals = np.diff(peaks) / fs
        intervals = intervals[(intervals > 0.3) & (intervals < 2.0)]
        if intervals.size:
            return float(np.clip(60.0 / intervals.mean(), 40, 180))
    return 75.0


class ODEPhysiologyLoss(nn.Module):
    def __init__(self, fs: int, weight: float) -> None:
        super().__init__()
        self.fs = fs
        self.weight = weight
        self.simulator = ECGSimulator(fs)

    def forward(self, scg: torch.Tensor, generated_ecg: torch.Tensor) -> torch.Tensor:
        scg_values = scg[:, 0, :].detach().cpu().numpy()
        heart_rates = np.asarray(
            [estimate_heart_rate(window, self.fs) for window in scg_values],
            dtype=np.float64,
        )
        simulated = self.simulator.simulate_batch(
            generated_ecg.shape[-1] / self.fs,
            heart_rates,
        )
        target = torch.from_numpy(simulated).to(
            generated_ecg.device,
            dtype=generated_ecg.dtype,
        )
        return self.weight * F.mse_loss(generated_ecg[:, 0, :], target)
