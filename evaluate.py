#!/usr/bin/env python3
"""Evaluate a trained CoRA-OVD checkpoint."""

import argparse

from lrcpe.engine import evaluate, load_config


def main():
    parser = argparse.ArgumentParser(description="Evaluate CoRA-OVD")
    parser.add_argument("--config", required=True, help="JSON config path")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--box-threshold", type=float)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.box_threshold is not None:
        config.setdefault("evaluation", {})[
            "box_threshold"
        ] = args.box_threshold
    evaluate(config, args.checkpoint)


if __name__ == "__main__":
    main()
