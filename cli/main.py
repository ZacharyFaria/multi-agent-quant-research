"""Unified CLI entrypoint (`quantagents`) for the Autonomous Multi-Agent Quant Research System."""

from __future__ import annotations

import argparse
import json
import sys
import yaml

from agents.orchestrator import (
    run_autonomous_research_campaign,
    run_critic_ablation_and_stress_tests,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantagents",
        description=(
            "Autonomous Multi-Agent Quant Research System (quantagents) — "
            "Deterministic LangGraph State Machine, SQLite Pre-Registration Ledger, "
            "Network-Gapped AST Sandbox, Human Review Gate, and CPCV/PBO + DSR Falsification."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_p = subparsers.add_parser(
        "run",
        help="Execute the 250-trial Autonomous Multi-Agent Quant Research campaign with Ledger, Sandbox, HIL Gate, and Critic.",
    )
    run_p.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )

    ablate_p = subparsers.add_parser(
        "ablate",
        help="Run Critic Agent Ablation, Transaction-Cost/Latency Sensitivity, and Shuffled-Label Falsification tests.",
    )
    ablate_p.add_argument(
        "--config",
        type=str,
        default="configs/ablation.yaml",
        help="Path to YAML ablation configuration file.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    with open(args.config, "r") as fp:
        cfg = yaml.safe_load(fp)

    seed = int(cfg.get("seed", 42))
    orch_cfg = cfg.get("orchestration", {})
    val_cfg = cfg.get("validation", {})

    total_hyp = int(orch_cfg.get("max_iterations", 250))
    cost_bps = float(val_cfg.get("transaction_cost_bps", 10.0))

    if args.command == "run":
        res = run_autonomous_research_campaign(
            total_hypotheses=total_hyp,
            cost_bps=cost_bps,
            seed=seed,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "ablate":
        res = run_critic_ablation_and_stress_tests(
            total_hypotheses=total_hyp,
            cost_bps=cost_bps,
            seed=seed,
        )
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
