"""Command-line interface for local-file inspection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import __version__
from .adapters import observe_payload
from .engine import StructuralVision


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="structural-vision",
        description="Inspect local data as structure and build a latent observation field.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)
    inspect_parser = subparsers.add_parser("inspect", help="inspect a local file")
    inspect_parser.add_argument("path", type=Path)
    inspect_parser.add_argument(
        "--modality",
        choices=("auto", "bytes", "text", "html", "table", "json", "image"),
        default="auto",
    )
    inspect_parser.add_argument("--top-k", type=int, default=5)
    inspect_parser.add_argument("--latent-dim", type=int, default=64)
    inspect_parser.add_argument("--compact", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "inspect":
        if args.top_k < 0 or args.latent_dim < 1:
            parser.error("--top-k must be non-negative and --latent-dim must be positive")
        try:
            payload = args.path.read_bytes()
            observation = observe_payload(
                payload,
                source=str(args.path),
                modality=args.modality,
            )
            result = StructuralVision(latent_dim=args.latent_dim).inspect(
                observation,
                top_k=args.top_k,
            )
            print(json.dumps(
                result.to_dict(),
                indent=None if args.compact else 2,
                ensure_ascii=False,
            ))
            return 0
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"structural-vision: {exc}", file=sys.stderr)
            return 2
    parser.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
