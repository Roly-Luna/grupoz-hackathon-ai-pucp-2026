from __future__ import annotations

import logging
import sys
from collections.abc import Callable

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


class CLIError(RuntimeError):
    """An error the user can fix; the message says how. Printed without a traceback."""


def configure_logging() -> None:
    """Send INFO logs to stdout with timestamps (replaces any previous configuration)."""
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stdout, force=True)


def run_cli(
    main: Callable[[list[str] | None], int],
    argv: list[str] | None = None,
) -> None:
    """Run a CLI ``main`` and exit with its code; a :class:`CLIError` exits with code 2 and its message.

    Args:
        main: The CLI function (parses ``argv`` itself).
        argv: Arguments (None = ``sys.argv[1:]``).

    Raises:
        SystemExit: Always, with the exit code.
    """
    try:
        code = main(argv)
    except CLIError as error:
        print(f"\nERROR: {error}", file=sys.stdout, flush=True)
        raise SystemExit(2) from None
    raise SystemExit(code)
