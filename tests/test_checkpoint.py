from pathlib import Path

import torch

from scg_to_ecg.config import load_config
from scg_to_ecg.models import TransformerGenerator
from scg_to_ecg.training import load_generator_checkpoint


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    config = load_config()
    model = TransformerGenerator(
        config.seq_len,
        config.d_model,
        config.nhead,
        config.n_transformer,
        config.dropout,
    )
    path = tmp_path / "checkpoint.pt"
    torch.save({"generator": model.state_dict(), "epoch": 7}, path)
    loaded, epoch = load_generator_checkpoint(config, path, torch.device("cpu"))
    assert epoch == 7
    assert loaded(torch.zeros(1, 1, config.seq_len)).shape == (
        1,
        1,
        config.seq_len,
    )
