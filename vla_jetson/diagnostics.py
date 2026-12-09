"""Print a system inventory as JSON."""

import argparse
import json
import logging
from pathlib import Path

from .system_info import collect_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--storage-path",
        type=Path,
        default=Path.cwd(),
        help="check the filesystem containing this directory (default: current directory)",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="set the stderr logging threshold (default: INFO)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level, format="%(levelname)s %(name)s %(message)s")

    try:
        report = collect_report(args.storage_path)
    except OSError as error:
        parser.error(f"cannot inspect storage at {args.storage_path}: {error}")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
