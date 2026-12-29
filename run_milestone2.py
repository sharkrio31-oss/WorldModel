"""CLI entrypoint to run the WORLDMODEL Milestone 2 experiment suite."""

from __future__ import annotations

import argparse

from backend.experiments.milestone2_runner import Milestone2Config, run_milestone2_suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run WORLDMODEL Milestone 2: Active Learning, Generalization & Robustness."
    )
    parser.add_argument("--run-name", type=str, default="milestone2")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=36)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Milestone2Config(
        run_name=args.run_name,
        al_num_rounds=args.rounds,
        al_num_candidates=args.candidates,
        max_epochs=args.max_epochs,
        prefer_cuda=not args.cpu,
    )
    run_milestone2_suite(cfg)


if __name__ == "__main__":
    main()
