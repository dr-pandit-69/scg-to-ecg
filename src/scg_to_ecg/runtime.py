from __future__ import annotations

import os
import platform
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .reporting import write_markdown


@dataclass(frozen=True)
class RuntimeOptions:
    device: torch.device
    profile: str
    amp_enabled: bool
    compile_enabled: bool
    non_blocking: bool


def select_device(requested: str = "auto") -> torch.device:
    requested = requested.lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    if requested == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested, but it is not available.")
    if requested not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported device: {requested}")
    return torch.device(requested)


def configure_runtime(
    *,
    seed: int,
    device_name: str,
    profile: str,
    amp: bool | None,
    compile_model: bool,
) -> RuntimeOptions:
    if profile not in {"reproducible", "fast"}:
        raise ValueError("profile must be 'reproducible' or 'fast'")
    device = select_device(device_name)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if profile == "reproducible":
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        allow_amp = bool(amp)
    else:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.benchmark = device.type == "cuda"
        torch.backends.cudnn.deterministic = False
        allow_amp = True if amp is None else bool(amp)
        if device.type == "cuda":
            torch.set_float32_matmul_precision("high")
            if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
                torch.backends.cuda.matmul.fp32_precision = "tf32"
            else:
                torch.backends.cuda.matmul.allow_tf32 = True
            if hasattr(torch.backends.cudnn, "conv") and hasattr(
                torch.backends.cudnn.conv,
                "fp32_precision",
            ):
                torch.backends.cudnn.conv.fp32_precision = "tf32"
            else:
                torch.backends.cudnn.allow_tf32 = True

    return RuntimeOptions(
        device=device,
        profile=profile,
        amp_enabled=allow_amp and device.type == "cuda",
        compile_enabled=bool(compile_model),
        non_blocking=device.type == "cuda",
    )


def maybe_compile(model: torch.nn.Module, runtime: RuntimeOptions) -> torch.nn.Module:
    if not runtime.compile_enabled:
        return model
    if not hasattr(torch, "compile"):
        print("torch.compile is unavailable; continuing in eager mode.")
        return model
    try:
        return torch.compile(model)
    except Exception as exc:
        print(f"torch.compile could not be enabled ({exc}); continuing in eager mode.")
        return model


def recommended_batch_size(device: torch.device) -> int:
    if device.type != "cuda":
        return 2 if device.type == "cpu" else 8
    total_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    if total_gb >= 32:
        return 32
    if total_gb >= 16:
        return 16
    if total_gb >= 8:
        return 8
    return 4


def recommended_workers() -> int:
    cpu_count = os.cpu_count() or 1
    if platform.system() == "Windows":
        return 0
    return min(4, max(0, cpu_count // 4))


def _nvidia_smi() -> str:
    try:
        completed = subprocess.run(
            ["nvidia-smi"],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if completed.returncode == 0:
            return completed.stdout.strip()
        return completed.stderr.strip() or f"nvidia-smi exited with {completed.returncode}"
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return f"Unavailable: {exc}"


def doctor_report(output_dir: Path) -> Path:
    device = select_device("auto")
    lines = [
        "# Environment Doctor",
        "",
        f"- Platform: `{platform.platform()}`",
        f"- Python: `{sys.version.split()[0]}`",
        f"- PyTorch: `{torch.__version__}`",
        f"- CUDA available: `{torch.cuda.is_available()}`",
        f"- PyTorch CUDA runtime: `{torch.version.cuda}`",
        f"- Selected device: `{device}`",
        f"- Recommended starting batch size: `{recommended_batch_size(device)}`",
        f"- Recommended DataLoader workers: `{recommended_workers()}`",
        f"- Logical CPU count: `{os.cpu_count()}`",
    ]
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        lines.extend(
            [
                f"- GPU: `{torch.cuda.get_device_name(0)}`",
                f"- GPU capability: `{props.major}.{props.minor}`",
                f"- GPU memory: `{total_bytes / (1024**3):.2f} GiB total`",
                f"- GPU memory currently free: `{free_bytes / (1024**3):.2f} GiB`",
            ]
        )
    lines.extend(["", "## nvidia-smi", "", "```text", _nvidia_smi(), "```"])
    report = write_markdown(output_dir, "environment_doctor", str(device), "\n".join(lines))
    print("\n".join(lines))
    print(f"\nSaved report: {report}")
    return report


def cuda_oom_message(batch_size: int) -> str:
    return (
        "CUDA ran out of memory. The configured scientific parameters were not "
        f"changed. Re-run with a smaller explicit --batch-size than {batch_size}, "
        "close other GPU processes, or use --device cpu."
    )
