#!/usr/bin/env python3
"""Train CoRA-OVD from a JSON configuration."""

import argparse

from lrcpe.engine import load_config, train


def main():
    parser = argparse.ArgumentParser(description="Train CoRA-OVD")
    parser.add_argument("--config", required=True, help="JSON config path")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument(
        "--skip-evaluation",
        action="store_true",
        help="Skip inline AP evaluation (useful for a smoke test)",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if args.iterations is not None:
        config["training"]["iterations"] = args.iterations
    if args.output_dir is not None:
        config["output_dir"] = args.output_dir
    train(config, skip_evaluation=args.skip_evaluation)


if __name__ == "__main__":
    main()
