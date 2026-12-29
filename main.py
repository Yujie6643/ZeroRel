import argparse
import hashlib
import json
import os
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = json.loads((HERE / "tasks.json").read_text())
CHECKPOINTS = json.loads((HERE / "checkpoints.json").read_text())


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def arguments(argv=None):
    parser = argparse.ArgumentParser(description="ZeroRel-v1 downstream inference")
    parser.add_argument("stage", nargs="?", choices=CHECKPOINTS)
    parser.add_argument("task", nargs="?", choices=TASKS)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Full .pt state dict. Recognized weights can be used without stage and task.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("ZEROREL_V1_HOME", HERE)),
        help="Resource directory containing cache/ and dow/ (default: ZEROREL_V1_HOME or the code directory)",
    )
    parser.add_argument("--data-dir", type=Path, help="Parent of the RelBench dataset directories")
    parser.add_argument("--feature-dir", type=Path, help="Parent of the graph feature caches")
    parser.add_argument(
        "--text-dir", type=Path, help="Local text models for building missing features"
    )
    parser.add_argument("--split", choices=("val", "test", "both"), default="test")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, help="Override the original inference batch size")
    parser.add_argument(
        "--single-thread",
        action="store_true",
        help="Use one CPU thread for repeatable neighbor sampling",
    )
    parser.add_argument("--output-dir", type=Path, help="Write predictions in query order as CSV")
    parser.add_argument(
        "--predict-only",
        action="store_true",
        help="Skip target columns and ROC AUC, requires --output-dir",
    )
    args = parser.parse_args(argv)
    if bool(args.stage) != bool(args.task):
        parser.error("Provide both stage and task, or only --checkpoint")
    if args.predict_only and not args.output_dir:
        parser.error("--predict-only requires --output-dir")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    args.data_dir = args.data_dir or args.root / "dow/relbench"
    args.feature_dir = args.feature_dir or args.root / "dow/relbench_examples"
    args.text_dir = args.text_dir or args.root / "cache"
    explicit_path = args.checkpoint is not None
    if not explicit_path:
        if not args.stage:
            parser.error("Supply a stage and task or a checkpoint path")
        args.checkpoint = args.root / CHECKPOINTS[args.stage][args.task]["path"]
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint not found: {args.checkpoint}")
    digest = checksum(args.checkpoint)
    found = [
        (stage, key)
        for stage, group in CHECKPOINTS.items()
        for key, entry in group.items()
        if entry["sha256"] == digest
    ]
    if not found:
        if not args.stage or not explicit_path:
            parser.error(
                "Unknown SHA-256. Verify the file against checkpoints.json or provide stage, task and --checkpoint together for a custom model."
            )
        warnings.warn(
            f"Unrecognized SHA-256. Using the supplied {args.stage} {args.task} configuration for a custom checkpoint."
        )
        return args
    stage, key = found[0]
    if args.stage and (args.stage, args.task) != (stage, key):
        parser.error(f"Checkpoint belongs to {stage} {key}, not {args.stage} {args.task}")
    args.stage, args.task = stage, key
    return args


def main():
    args = arguments()
    task = TASKS[args.task]
    options = task[args.stage].copy()
    if args.single_thread:
        options["threads"] = 1
    if options["deterministic"]:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from inference import run

    run(args, task, options)


if __name__ == "__main__":
    main()
