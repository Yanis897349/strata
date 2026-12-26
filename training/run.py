"""Reproduce Strata's models in a private directory outside the checkout."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NoReturn, get_args

from errors import PipelineError, Reason

if TYPE_CHECKING:
    import torch

    import fit
    from contract import DeviceChoice, Task


Operation = Literal[
    "fetch", "audit", "fit", "freeze", "verify", "stress", "evaluate", "bench", "install", "view"
]


class Arguments(argparse.Namespace):
    root: Path
    command: Operation
    hint: str
    task: Task  # Only populated for the fit subcommand.
    device: DeviceChoice
    stage: Literal["fetch", "audit", "fit", "freeze", "verify", "evaluate", "bench", "install"]
    side: int


def execute(args: Arguments) -> object:
    from artifact import exclusive, private_directory

    root = private_directory(args.root)
    with exclusive(root):
        return command(root, args)


def training_device(args: Arguments) -> torch.device:
    import execution

    device = execution.select(args.device)
    print(f"Training on {device} (deterministic FP32).", flush=True)
    return device


def command(root: Path, args: Arguments) -> object:
    if args.command == "view":
        return view_command(root, args)
    if args.command == "install":
        from artifact import install
        from contract import CONTRACT

        install(root / CONTRACT.export.filename, Path.home() / ".strata/models", CONTRACT.export)
        return "Installed the pinned quality v1 model."

    import data

    if args.command == "fetch":
        for task, dataset in data.RELEASES.items():
            dataset.archive().fetch(root)
            print(f"Verified the {task} archive.", flush=True)
    elif args.command == "audit":
        audit = data.audit(root)
        print(
            f"Cross-collection matches: {audit.cross_matches}, including "
            f"{audit.train_test_pairs} train/test pairs and "
            f"{audit.excluded_pairs} provider-excluded pairs. "
            f"Training images excluded by profile: {audit.profile_exclusions}."
        )
        return {task: data.summary(rows) for task, rows in audit.cohorts.items()}
    elif args.command == "fit":
        import fit

        def report(update: data.Summary | fit.CheckpointProgress) -> None:
            if isinstance(update, fit.CheckpointProgress):
                progress(update)
            else:
                print(args.task, update, flush=True)

        epoch = fit.fit(root, args.task, device=training_device(args), report=report)
        print(f"Selected epoch {epoch}", flush=True)
    else:
        import release

        if args.command == "freeze":
            return release.freeze(root)
        if args.command == "bench":
            return release.benchmark(root)
        return release.verify(root, args.command)
    return None


def progress(update: fit.CheckpointProgress) -> None:
    print(
        f"Epoch {update.epoch} of {update.epochs}  loss {update.loss:.4f}"
        f"  validation {update.validation:.4f}  best {update.best:.4f}"
        f"  {update.seconds:.1f}s",
        flush=True,
    )


def view_command(root: Path, args: Arguments) -> object:
    from view import contract

    if args.stage == "install":
        from artifact import install

        pin = contract.load()
        install(root / pin.export.filename, Path.home() / ".strata/models", pin.export)
        return "Installed the pinned view v1 model."
    if args.stage == "fetch":
        import data
        from view import sources

        for archive in sources.ARCHIVES:
            archive.fetch(root)
            print(f"Verified {archive.name}.", flush=True)
        for dataset in data.RELEASES.values():
            dataset.archive().fetch(root)
        return "Verified view sources and PA transfer archives."
    if args.stage == "audit":
        from view import cohort

        report = cohort.prepare(root, progress=lambda n: print(f"Audited {n} images.", flush=True))
        return {"counts": report["counts"], "removed": report["removed"]}
    if args.stage == "fit":
        from view import fitting

        return fitting.train(root, args.side, device=training_device(args), report=progress)
    if args.stage == "freeze":
        from view import publish

        return publish.freeze(root)
    from view import testing

    return testing.run(
        root, args.stage, progress=lambda n: print(f"Compared {n} images.", flush=True)
    )


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # argparse includes offending arguments, which can be private paths.
        self.print_usage(sys.stderr)
        self.exit(2, "Invalid arguments. See --help for usage.\n")


def arguments() -> Arguments:
    from contract import TASKS, DeviceChoice
    from view.contract import SIDES

    parser = Parser(prog="training/run.py", description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="private experiment directory")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: Operation, description: str, hint: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=description)
        sub.set_defaults(hint=hint)
        return sub

    def device_option(sub: argparse.ArgumentParser) -> None:
        sub.set_defaults(
            hint="Check deterministic device support, available memory, run inputs and checkpoint."
        )
        sub.add_argument(
            "--device",
            choices=get_args(DeviceChoice),
            default="auto",
            help="auto requires MPS on Apple Silicon or NVIDIA CUDA. Select cpu explicitly.",
        )

    add(
        "fetch",
        "download and verify the two public archives",
        "Check directory permissions, access to Zenodo and archive integrity.",
    )
    add(
        "audit",
        "verify files and report isolated partitions",
        "Check the pinned archives and the split and pixel contracts.",
    )
    train = commands.add_parser("fit", help="fit or resume one estimator")
    train.add_argument("task", choices=TASKS)
    device_option(train)
    add(
        "freeze",
        "choose validation thresholds and export once",
        "Check the training records, environment and existing export.",
    )
    add(
        "verify",
        "compare PyTorch and Rust on generated PNGs",
        "Check the frozen run, digest and release build of check_quality.",
    )
    add(
        "stress",
        "probe the limits of the checks on non-radiograph patterns",
        "Check verification and the generated image contract.",
    )
    add(
        "evaluate",
        "run the frozen held-out evaluation once",
        "Check verification, archives and existing evaluation record.",
    )
    add(
        "bench",
        "benchmark the PyTorch reference on a generated image",
        "Check the frozen run and environment.",
    )
    add(
        "install",
        "install the reviewed export for this user",
        "Check the pinned export and any existing installation.",
    )
    view = add(
        "view",
        "develop or install the chest projection screen",
        "Check the private view run, pinned sources, environment and parity probe.",
    )
    stages = view.add_subparsers(dest="stage", required=True)
    stages.add_parser("fetch", help="download the pinned public research files")
    stages.add_parser("audit", help="build disjoint private partitions")
    view_fit = stages.add_parser("fit", help="train or resume one resolution")
    view_fit.add_argument("side", type=int, choices=SIDES)
    device_option(view_fit)
    stages.add_parser("freeze", help="select, calibrate and export once")
    stages.add_parser("verify", help="check parity and generated stress patterns")
    stages.add_parser("evaluate", help="compare each held-out image once")
    stages.add_parser("bench", help="time the PyTorch reference on a generated image")
    stages.add_parser("install", help="install the reviewed view graph locally")
    return parser.parse_args(namespace=Arguments())


def main() -> int:
    os.umask(0o077)
    try:
        args = arguments()
    except PipelineError, OSError:
        # Loading the contract can fail before there is a safe command name.
        print(f"{Reason.INVALID_CONTRACT.value}.", file=sys.stderr)
        return 1
    try:
        result = execute(args)
        if result is not None:
            print(
                result if isinstance(result, str) else json.dumps(result, indent=2, allow_nan=False)
            )
        return 0
    except KeyboardInterrupt:
        print("Cancelled. Run the same fit command to resume a saved epoch.", file=sys.stderr)
        return 130
    except PipelineError as error:
        print(f"{args.command} stopped. {error.reason.value}.", file=sys.stderr)
        return 1
    except Exception:  # noqa: BLE001
        # Both third-party exception text and dynamically created class names
        # can contain private data. Only the selected command is safe to echo.
        print(f"{args.command} failed. {args.hint}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
