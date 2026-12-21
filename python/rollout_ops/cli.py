"""Command-line interface for Rollout Ops."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

from .eval_gate import EVAL_SCENARIOS, evaluate_scenario, format_markdown_report
from .fleet_sim import FLEET_PRESETS, compare_policies, get_preset_config
from .repro_audit import (
    DEFAULT_RUNS,
    REPRO_PRESETS,
    audit_reproducibility,
    compute_gpu_attribution,
)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rollout-ops",
        description="World-Model MLOps Control Plane, Distributional CI Gate & Reproducibility CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fleet = sub.add_parser("fleet-sim", help="Run stateful world-model inference fleet control plane simulation")
    p_fleet.add_argument(
        "--preset",
        choices=[p["id"] for p in FLEET_PRESETS],
        default="rl_policy_sweep",
    )
    p_fleet.add_argument("--workers", type=int, default=None)
    p_fleet.add_argument("--kv-budget", type=float, default=None)
    p_fleet.add_argument("--sla-ms", type=float, default=None)
    p_fleet.add_argument("--format", choices=["json", "text"], default="text")

    p_eval = sub.add_parser("eval-gate", help="Run distributional seeded-rollout checkpoint CI gate")
    p_eval.add_argument(
        "--scenario",
        choices=[s["id"] for s in EVAL_SCENARIOS],
        default="fp8_vae_outlier",
    )
    p_eval.add_argument("--format", choices=["json", "markdown"], default="markdown")

    p_repro = sub.add_parser("repro-audit", help="Classify training pipeline stages by bit-reproducibility")
    p_repro.add_argument(
        "--preset",
        choices=list(REPRO_PRESETS.keys()),
        default="production_frontier",
    )
    p_repro.add_argument("--manifest", action="store_true", help="Print generated Slurm/torchrun manifest")
    p_repro.add_argument("--format", choices=["json", "text"], default="text")

    p_gpu = sub.add_parser("gpu-spend", help="Compute GPU-hour and wasted-compute attribution by team and run")
    p_gpu.add_argument("--rate", type=float, default=4.80)
    p_gpu.add_argument("--format", choices=["json", "text"], default="text")

    p_gold = sub.add_parser("export-golden", help="Export golden parity fixtures for TypeScript cross-language tests")
    p_gold.add_argument("--out", default="fixtures/parity_golden.json")

    args = parser.parse_args(argv)

    if args.cmd == "fleet-sim":
        cfg = get_preset_config(args.preset)
        if args.workers is not None:
            cfg["workerCount"] = args.workers
        if args.kv_budget is not None:
            cfg["kvBudgetGb"] = args.kv_budget
        if args.sla_ms is not None:
            cfg["slaBudgetMs"] = args.sla_ms
        res = compare_policies(cfg)
        if args.format == "json":
            print(json.dumps(res, indent=2))
        else:
            print(f"Fleet Control Plane Comparison ({cfg['presetId']}, {cfg['workerCount']} workers, SLA {cfg['slaBudgetMs']} ms)")
            print(f"{'Policy':<34} {'Hit%':>7} {'TTFF P99':>10} {'Step P99':>10} {'SLA Miss':>9} {'Evict':>6} {'Stall':>6}")
            for p in res["policies"]:
                print(
                    f"{p['label']:<34} {p['cacheHitRate']*100:6.1f}% {p['ttffP99Ms']:8.1f}ms "
                    f"{p['stepP99Ms']:8.1f}ms {p['slaMissRate']*100:8.1f}% {p['kvEvictions']:6d} {p['stalledSessions']:6d}"
                )
        return 0

    if args.cmd == "eval-gate":
        res = evaluate_scenario(args.scenario)
        if args.format == "json":
            print(json.dumps(res, indent=2))
        else:
            print(format_markdown_report(res))
        return 1 if res["verdict"] == "BLOCK" else 0

    if args.cmd == "repro-audit":
        cfg = dict(REPRO_PRESETS[args.preset]["config"])
        res = audit_reproducibility(cfg)
        if args.manifest:
            print(res["slurmManifest"])
        elif args.format == "json":
            print(json.dumps(res, indent=2))
        else:
            s = res["summary"]
            print(
                f"Reproducibility Audit ({args.preset}): {s['overallVerdict']} "
                f"(score {s['reproScore']}/100 | bit={s['bitReproCount']} stat={s['statReproCount']} non_det={s['nonDetCount']})"
            )
            for st in res["stages"]:
                print(f"  - [{st['status']:<25}] {st['name']}: {st['why']}")
        return 0

    if args.cmd == "gpu-spend":
        res = compute_gpu_attribution(DEFAULT_RUNS, args.rate)
        if args.format == "json":
            print(json.dumps(res, indent=2))
        else:
            t = res["totals"]
            print(
                f"Cluster GPU-Hour Attribution (${args.rate:.2f}/B200-hr): "
                f"{t['totalGpuHours']:,.0f} GPU-hrs (${t['totalCostUsd']:,.0f}) | "
                f"Efficiency {t['efficiencyPct']:.1f}% | Waste {t['wastedGpuHours']:,.0f} GPU-hrs (${t['wastedCostUsd']:,.0f})"
            )
            for row in res["byTeam"]:
                print(
                    f"  - {row['team']:<16} {row['totalGpuHours']:8.1f} hrs | "
                    f"eff {row['efficiencyPct']:5.1f}% | waste {row['wastedGpuHours']:6.1f} hrs (${row['wastedCostUsd']:,.0f})"
                )
        return 0

    if args.cmd == "export-golden":
        payload = {
            "fleet": {
                p["id"]: compare_policies(dict(p["config"]))
                for p in FLEET_PRESETS
            },
            "evalGate": {
                s["id"]: evaluate_scenario(s["id"])
                for s in EVAL_SCENARIOS
            },
            "reproAudit": {
                k: audit_reproducibility(dict(v["config"]))
                for k, v in REPRO_PRESETS.items()
            },
            "gpuAttribution": compute_gpu_attribution(DEFAULT_RUNS, 4.80),
        }
        out_dir = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Wrote golden parity fixture to {args.out}")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
