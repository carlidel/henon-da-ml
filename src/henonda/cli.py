"""Command-line entry point: ``henonda <command>``."""

import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(prog="henonda", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("version", help="print the package version")
    p_hash = sub.add_parser("hash", help="validate a preset and print its config hash")
    p_hash.add_argument("--config", required=True)
    p_design = sub.add_parser("design", help="write pairs.parquet")
    p_design.add_argument("--config", required=True)
    p_design.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.command == "version":
        from henonda import __version__

        print(__version__)
    elif args.command == "hash":
        from henonda.config import config_hash, load_config

        cfg = load_config(args.config)
        print(f"{cfg.name} {config_hash(cfg)}")
    elif args.command == "design":
        from henonda.config import load_config
        from henonda.design import write_pairs

        write_pairs(load_config(args.config), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
