"""Command-line entry point: ``henonda <command>``."""

import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(prog="henonda", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("version", help="print the package version")
    args = parser.parse_args(argv)
    if args.command == "version":
        from henonda import __version__

        print(__version__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
