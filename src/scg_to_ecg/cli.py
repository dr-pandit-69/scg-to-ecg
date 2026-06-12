from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import torch

from .config import DEFAULT_CONFIG, ensure_output_directories, load_config
from .data import CEBSDataset, DatasetBundle
from .download import download_cebsdb, verify_cebsdb
from .evaluation import evaluate_hrv, evaluate_reconstruction
from .reporting import write_markdown
from .runtime import (
    configure_runtime,
    cuda_oom_message,
    doctor_report,
)
from .training import Trainer


def _common_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
    )
    parser.add_argument(
        "--profile",
        choices=("reproducible", "fast"),
        default="reproducible",
    )
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly enable or disable CUDA AMP.",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Try torch.compile and fall back to eager mode if unsupported.",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scg-to-ecg",
        description="Portable SCG-to-ECG training and evaluation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    common = _common_parser()

    subparsers.add_parser("doctor", parents=[common], help="Inspect the runtime.")
    subparsers.add_parser("download", parents=[common], help="Download CEBSDB.")
    subparsers.add_parser(
        "verify-data",
        parents=[common],
        help="Verify all downloaded CEBSDB checksums.",
    )

    smoke = subparsers.add_parser(
        "smoke-test",
        parents=[common],
        help="Run a small real-record training workflow.",
    )
    smoke.add_argument("--record", default="b001")
    smoke.add_argument("--windows", type=int, default=4)

    train = subparsers.add_parser(
        "train",
        parents=[common],
        help="Train the paper-protocol model.",
    )
    train.add_argument("--epochs", type=int, default=None)

    reconstruction = subparsers.add_parser(
        "evaluate-reconstruction",
        parents=[common],
        help="Evaluate reconstruction on the fixed test records.",
    )
    reconstruction.add_argument("--checkpoint", default=None)

    hrv = subparsers.add_parser(
        "evaluate-hrv",
        parents=[common],
        help="Evaluate HR and HRV on all 60 records.",
    )
    hrv.add_argument("--checkpoint", default=None)
    hrv.add_argument(
        "--no-ci",
        action="store_true",
        help="Skip bootstrap confidence intervals for a faster diagnostic run.",
    )

    reproduce = subparsers.add_parser(
        "reproduce",
        parents=[common],
        help="Train and run both project evaluations.",
    )
    reproduce.add_argument("--epochs", type=int, default=None)
    reproduce.add_argument("--no-ci", action="store_true")
    return parser


def _config_from_args(args: argparse.Namespace):
    return load_config(
        args.config,
        data_root=args.data_root,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        epochs=getattr(args, "epochs", None),
        num_workers=args.num_workers,
    )


def _runtime_from_args(args: argparse.Namespace, seed: int):
    return configure_runtime(
        seed=seed,
        device_name=args.device,
        profile=args.profile,
        amp=args.amp,
        compile_model=args.compile,
    )


def _checkpoint(args: argparse.Namespace, checkpoint_dir: Path) -> Path:
    value = getattr(args, "checkpoint", None)
    return Path(value).expanduser().resolve() if value else checkpoint_dir / "best.pt"


def _run(args: argparse.Namespace) -> None:
    cfg = _config_from_args(args)
    ensure_output_directories(cfg)

    if args.command == "doctor":
        doctor_report(cfg.output_dir)
        return
    if args.command == "download":
        report = download_cebsdb(cfg.data_root, cfg.output_dir)
        print(f"Saved download report: {report}")
        return
    if args.command == "verify-data":
        verified, errors = verify_cebsdb(cfg.data_root)
        lines = [
            "# Dataset Verification",
            "",
            f"- Data root: `{cfg.data_root}`",
            f"- Files verified: `{verified}`",
            f"- Errors: `{len(errors)}`",
        ]
        if errors:
            lines.extend(["", "## Errors", ""])
            lines.extend(f"- {error}" for error in errors)
        report = write_markdown(
            cfg.output_dir,
            "dataset_verification",
            f"errors-{len(errors)}",
            "\n".join(lines),
        )
        print(f"Saved verification report: {report}")
        if errors:
            raise RuntimeError("Dataset verification failed.")
        return

    runtime = _runtime_from_args(args, cfg.seed)
    if args.command == "smoke-test":
        if args.windows < 1:
            raise ValueError("--windows must be positive")
        smoke_cfg = replace(
            cfg,
            experiment_name=f"smoke_{args.record}",
            epochs=1,
            batch_size=min(cfg.batch_size, args.windows),
        )
        training = CEBSDataset(
            (args.record,),
            smoke_cfg,
            augment=True,
            max_windows_per_record=args.windows,
        )
        validation = CEBSDataset(
            (args.record,),
            smoke_cfg,
            augment=False,
            max_windows_per_record=args.windows,
        )
        bundle = DatasetBundle(training, validation, validation)
        Trainer(
            smoke_cfg,
            runtime,
            datasets=bundle,
            validate_window_counts=False,
        ).train(save_checkpoints=False)
        return

    if args.command == "train":
        Trainer(cfg, runtime).train()
        return
    checkpoint = _checkpoint(args, cfg.checkpoint_dir)
    if args.command == "evaluate-reconstruction":
        evaluate_reconstruction(cfg, runtime, checkpoint)
        return
    if args.command == "evaluate-hrv":
        evaluate_hrv(cfg, runtime, checkpoint, with_ci=not args.no_ci)
        return
    if args.command == "reproduce":
        Trainer(cfg, runtime).train()
        checkpoint = cfg.checkpoint_dir / "best.pt"
        evaluate_reconstruction(cfg, runtime, checkpoint)
        evaluate_hrv(cfg, runtime, checkpoint, with_ci=not args.no_ci)
        return
    raise ValueError(f"Unknown command: {args.command}")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        _run(args)
    except torch.cuda.OutOfMemoryError:
        batch_size = args.batch_size or 16
        print(cuda_oom_message(batch_size), file=sys.stderr)
        raise SystemExit(2) from None
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and (
            "cuda" in str(exc).lower() or torch.cuda.is_available()
        ):
            batch_size = args.batch_size or 16
            print(cuda_oom_message(batch_size), file=sys.stderr)
            raise SystemExit(2) from None
        raise
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
