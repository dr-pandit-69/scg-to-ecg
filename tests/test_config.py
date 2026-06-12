from pathlib import Path

from scg_to_ecg.config import PROJECT_ROOT, load_config
from scg_to_ecg.data import validate_protocol


def test_default_paths_are_project_relative() -> None:
    config = load_config()
    assert config.data_root == (PROJECT_ROOT / "data" / "cebsdb").resolve()
    assert config.checkpoint_dir == (PROJECT_ROOT / "checkpoints").resolve()
    assert config.output_dir == (PROJECT_ROOT / "outputs").resolve()


def test_fixed_historical_protocol() -> None:
    config = load_config()
    validate_protocol(config)
    assert len(config.train_records) == 42
    assert len(config.validation_records) == 6
    assert len(config.test_records) == 12
    assert config.expected_windows == {
        "train": 50020,
        "validation": 7194,
        "test": 14388,
    }
    assert config.test_records == (
        "m018",
        "b020",
        "p015",
        "p007",
        "b009",
        "p004",
        "b008",
        "p005",
        "m015",
        "b019",
        "m020",
        "m016",
    )


def test_path_overrides_are_resolved(tmp_path: Path) -> None:
    config = load_config(
        data_root=tmp_path / "records",
        checkpoint_dir=tmp_path / "weights",
        output_dir=tmp_path / "reports",
    )
    assert config.data_root == (tmp_path / "records").resolve()
    assert config.checkpoint_dir == (tmp_path / "weights").resolve()
    assert config.output_dir == (tmp_path / "reports").resolve()
