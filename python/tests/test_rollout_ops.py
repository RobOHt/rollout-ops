"""Comprehensive test suite for rollout_ops Python engines and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rollout_ops.eval_gate import (
    EVAL_SCENARIOS,
    bootstrap_delta_ci,
    evaluate_scenario,
    format_markdown_report,
    ks_two_sample,
    mann_whitney_u,
    wasserstein_1d,
)
from rollout_ops.fleet_sim import FLEET_PRESETS, compare_policies, get_preset_config
from rollout_ops.prng import SeededRng
from rollout_ops.repro_audit import (
    DEFAULT_RUNS,
    REPRO_PRESETS,
    audit_reproducibility,
    compute_gpu_attribution,
    generate_slurm_manifest,
    get_ancestry_chain,
)


def test_prng_determinism_and_range() -> None:
    r1 = SeededRng(2026)
    r2 = SeededRng(2026)
    seq1 = [r1.next() for _ in range(100)]
    seq2 = [r2.next() for _ in range(100)]
    assert seq1 == seq2
    assert all(0.0 <= x < 1.0 for x in seq1)


@pytest.mark.parametrize("preset", [p["id"] for p in FLEET_PRESETS])
def test_fleet_sim_cache_aware_beats_round_robin_across_presets(preset: str) -> None:
    cfg = get_preset_config(preset)
    res = compare_policies(cfg)
    assert len(res["policies"]) == 4
    by_id = {p["policyId"]: p for p in res["policies"]}

    rr = by_id["round_robin"]
    ca = by_id["cache_aware"]

    assert ca["cacheHitRate"] > rr["cacheHitRate"]
    assert ca["stepP99Ms"] < rr["stepP99Ms"]
    assert ca["slaMissRate"] <= rr["slaMissRate"]
    assert len(ca["ecdfPoints"]) == 30
    assert len(ca["workers"]) == cfg["workerCount"]


def test_fleet_sim_card_freeze_survival() -> None:
    cfg = get_preset_config("card_freeze_failover")
    res = compare_policies(cfg)
    by_id = {p["policyId"]: p for p in res["policies"]}
    assert by_id["round_robin"]["stalledSessions"] > 0
    assert by_id["least_loaded"]["stalledSessions"] > 0
    assert by_id["cache_aware"]["stalledSessions"] == 0
    w2 = by_id["cache_aware"]["workers"][cfg["freezeWorkerId"]]
    assert w2["status"] == "drained"


def test_fleet_sim_vram_admission_prevents_eviction_storm() -> None:
    cfg = get_preset_config("vram_kv_storm")
    res = compare_policies(cfg)
    by_id = {p["policyId"]: p for p in res["policies"]}
    assert by_id["prefix_sticky"]["kvEvictions"] > by_id["cache_aware"]["kvEvictions"]
    assert by_id["cache_aware"]["stepP99Ms"] < by_id["prefix_sticky"]["stepP99Ms"]


def test_statistical_primitives_sanity() -> None:
    a = [0.10, 0.12, 0.14, 0.16, 0.18, 0.20]
    b = [0.10, 0.12, 0.14, 0.16, 0.18, 0.20]
    assert wasserstein_1d(a, b) == 0.0
    d_same, p_same = ks_two_sample(a, b)
    assert d_same == 0.0 and p_same == 1.0
    _, mw_same = mann_whitney_u(a, b)
    assert mw_same > 0.9

    shifted = [x + 0.50 for x in a]
    assert abs(wasserstein_1d(a, shifted) - 0.50) < 1e-9
    d_diff, p_diff = ks_two_sample(a, shifted)
    assert d_diff == 1.0 and p_diff < 0.01
    _, mw_diff = mann_whitney_u(a, shifted)
    assert mw_diff < 0.01

    ci = bootstrap_delta_ci(a, shifted, lambda xs: sum(xs) / len(xs), resamples=200, seed=123)
    assert abs(ci["pointEstimate"] - 0.5) < 1e-4
    assert ci["ciLow"] <= ci["pointEstimate"] <= ci["ciHigh"]


def test_eval_gate_verdicts_and_naive_mean_catch() -> None:
    fp8 = evaluate_scenario("fp8_vae_outlier")
    assert fp8["verdict"] == "BLOCK"
    assert fp8["naiveMeanVerdict"] == "PASS"
    assert fp8["naiveMeanMissedRegression"] is True
    assert fp8["stats"]["deltaP95Drift"]["pointEstimate"] > 0.08
    assert len(fp8["seeds"]) == 48
    assert len(fp8["horizonCurve"]) == 31

    bf16 = evaluate_scenario("bf16_vae_fix")
    assert bf16["verdict"] == "PROMOTE"
    assert bf16["naiveMeanMissedRegression"] is False

    cp = evaluate_scenario("cp_seam_regression")
    assert cp["verdict"] == "BLOCK"

    hw = evaluate_scenario("hw_trace_divergence")
    assert hw["verdict"] == "WARN"

    md = format_markdown_report(fp8)
    assert "ckpt-142k" in md
    assert "BLOCK" in md


def test_repro_audit_presets_and_manifest() -> None:
    strict = audit_reproducibility(REPRO_PRESETS["strict_debug"]["config"])
    prod = audit_reproducibility(REPRO_PRESETS["production_frontier"]["config"])
    fragile = audit_reproducibility(REPRO_PRESETS["fragile_ad_hoc"]["config"])

    assert strict["summary"]["overallVerdict"] == "BIT_REPRODUCIBLE"
    assert strict["summary"]["nonDetCount"] == 0
    assert prod["summary"]["overallVerdict"] == "STATISTICALLY_BOUNDED"
    assert fragile["summary"]["overallVerdict"] == "DRIFT_RISK"
    assert strict["summary"]["reproScore"] > prod["summary"]["reproScore"] > fragile["summary"]["reproScore"]

    manifest = generate_slurm_manifest(REPRO_PRESETS["strict_debug"]["config"], "bisect-142k")
    assert "#SBATCH --job-name=bisect-142k" in manifest
    assert "CUBLAS_WORKSPACE_CONFIG=:4096:8" in manifest
    assert "NCCL_ALGO=Ring" in manifest


def test_ancestry_chain_and_gpu_attribution_conservation() -> None:
    chain = get_ancestry_chain(DEFAULT_RUNS, "wm-sft-manip-145k")
    assert [r["runId"] for r in chain] == [
        "wm-pretrain-v1",
        "wm-midtrain-64k",
        "wm-bf16-vae-143k",
        "wm-sft-manip-145k",
    ]

    attr = compute_gpu_attribution(DEFAULT_RUNS, 4.80)
    t = attr["totals"]
    rebuilt = t["productiveGpuHours"] + t["evalGpuHours"] + t["checkpointIoGpuHours"] + t["wastedGpuHours"]
    assert abs(rebuilt - t["totalGpuHours"]) < 0.05
    team_sum = sum(row["totalGpuHours"] for row in attr["byTeam"])
    assert abs(team_sum - t["totalGpuHours"]) < 0.05
    assert t["asyncSavingsPotentialGpuHours"] > 0


def test_cli_exit_codes_and_json_output() -> None:
    env = {"PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    import os

    full_env = dict(os.environ, **env)

    p_block = subprocess.run(
        [sys.executable, "-m", "rollout_ops", "eval-gate", "--scenario", "fp8_vae_outlier", "--format", "json"],
        capture_output=True,
        text=True,
        env=full_env,
    )
    assert p_block.returncode == 1
    parsed = json.loads(p_block.stdout)
    assert parsed["verdict"] == "BLOCK"

    p_pass = subprocess.run(
        [sys.executable, "-m", "rollout_ops", "eval-gate", "--scenario", "bf16_vae_fix", "--format", "json"],
        capture_output=True,
        text=True,
        env=full_env,
    )
    assert p_pass.returncode == 0
    assert json.loads(p_pass.stdout)["verdict"] == "PROMOTE"
