"""Run the local bridge with private protocol descriptors."""

import os
import sys


def main() -> None:
    """Keep provider output on stderr and prevent workers consuming client frames."""
    with os.fdopen(os.dup(0), "rb") as reader, os.fdopen(os.dup(1), "wb") as writer:
        with open(os.devnull, "rb") as empty:
            os.dup2(empty.fileno(), 0)
        os.dup2(2, 1)
        from .bridge import serve

        try:
            serve(reader, writer)
        except BrokenPipeError:
            sys.exit(0)


if __name__ == "__main__":
    main()
