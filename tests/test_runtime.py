from pathlib import Path
from unittest.mock import patch

import torch

from scg_to_ecg.reporting import write_markdown
from scg_to_ecg.runtime import configure_runtime, select_device


def test_auto_device_falls_back_to_cpu() -> None:
    with patch("torch.cuda.is_available", return_value=False):
        with patch("torch.backends.mps.is_available", return_value=False):
            assert select_device("auto") == torch.device("cpu")


def test_cpu_disables_amp() -> None:
    runtime = configure_runtime(
        seed=1337,
        device_name="cpu",
        profile="fast",
        amp=True,
        compile_model=False,
    )
    assert runtime.device == torch.device("cpu")
    assert runtime.amp_enabled is False
    assert runtime.non_blocking is False


def test_markdown_output_name(tmp_path: Path) -> None:
    path = write_markdown(tmp_path, "smoke report", "cpu batch-2", "# Test")
    assert path.parent == tmp_path
    assert path.name.startswith("smoke-report_cpu-batch-2_")
    assert path.suffix == ".md"
    assert path.read_text(encoding="utf-8") == "# Test\n"
