"""Reproduce Strata's quality checks in a private directory outside the checkout."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import NoReturn

from artifact import exclusive, install, private_directory
from contract import CONTRACT, TASKS
from errors import PipelineError


def execute(args: argparse.Namespace) -> object:
    root = private_directory(args.root)
    with exclusive(root):
        return command(root, args)


def command(root: Path, args: argparse.Namespace) -> object:
    if args.command == "install":
        install(root / CONTRACT.filename, Path.home() / ".strata/models")
        return "Installed the pinned quality v1 model."

    import data

    if args.command == "fetch":
        for task, dataset in data.RELEASES.items():
            dataset.fetch(root)
            print(f"Verified the {task} archive.", flush=True)
    elif args.command == "audit":
        return {task: data.summary(rows) for task, rows in data.audit(root, report=True).items()}
    elif args.command == "fit":
        import fit

        fit.fit(root, args.task)
    else:
        import release

        if args.command == "freeze":
            return release.freeze(root)
        if args.command == "bench":
            return release.benchmark(root)
        return release.verify(root, args.command)
    return None


class Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # argparse includes offending arguments, which can be private paths.
        self.print_usage(sys.stderr)
        self.exit(2, "Invalid arguments. See --help for usage.\n")


def main() -> int:
    os.umask(0o077)
    parser = Parser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="private experiment directory")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="download and verify the two public archives")
    commands.add_parser("audit", help="verify files and report isolated partitions")
    train = commands.add_parser("fit", help="fit or resume one estimator on CPU")
    train.add_argument("task", choices=TASKS)
    commands.add_parser("freeze", help="choose validation thresholds and export once")
    commands.add_parser("verify", help="compare PyTorch and Rust on generated PNGs")
    commands.add_parser("stress", help="probe the limits of the checks on non-radiograph patterns")
    commands.add_parser("evaluate", help="run the frozen held-out evaluation once")
    commands.add_parser("bench", help="benchmark the PyTorch reference on a generated image")
    commands.add_parser("install", help="install the reviewed export for this user")
    args = parser.parse_args()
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
        print(f"{args.command} stopped. {error}.", file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001
        # Third-party errors can contain archive member names, paths or data.
        hint = {
            "fetch": "Check directory permissions, access to Zenodo and archive integrity.",
            "audit": "Check the pinned archives and the split and pixel contracts.",
            "fit": "Check the environment, archives, existing checkpoint and resume signature.",
            "freeze": "Check the training records, environment and existing export.",
            "verify": "Check the frozen run, digest and release build of check_quality.",
            "stress": "Check verification and the generated image contract.",
            "evaluate": "Check verification, archives and existing evaluation record.",
            "bench": "Check the frozen run and environment.",
            "install": "Check the pinned export and any existing installation.",
        }[args.command]
        print(f"{args.command} failed ({type(error).__name__}). {hint}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
