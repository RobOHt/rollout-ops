"""Distributional model checkpoint CI evaluation gate for Physical AI world models.

Matches src/engine/evalGate.ts numerically for cross-language parity.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Tuple

from .prng import SeededRng


SUITES: List[str] = [
    "Pick-and-Place Manipulation",
    "Bipedal Locomotion",
    "Urban Intersections",
    "Multi-Contact Assembly",
]

DEFAULT_THRESHOLDS: Dict[str, float] = {
    "maxDeltaP95DriftM": 0.08,
    "warnDeltaP95DriftM": 0.045,
    "maxWassersteinM": 0.045,
    "warnWassersteinM": 0.028,
    "minDeltaSuccessPct": -4.0,
    "maxDeltaContactRatePct": 6.0,
    "warnDeltaContactRatePct": 3.0,
}

EVAL_SCENARIOS: List[Dict[str, Any]] = [
    {
        "id": "fp8_vae_outlier",
        "candidateId": "ckpt-142k",
        "baselineId": "ckpt-140k",
        "title": "FP8 Video Tokenizer Activation Outlier",
        "shortTitle": "ckpt-142k (FP8 VAE)",
        "commitSha": "9f2a4c1",
        "configSummary": "Blackwell B200 FP8 delayed scaling applied globally (DiT + Video VAE/Tokenizer)",
        "description": (
            "Quantizes both the DiT backbone and video VAE/tokenizer to FP8. Mean policy success "
            "and mean drift stay close enough to pass a naive mean gate, while 9 tail seeds hit "
            "activation-outlier saturation after step 34 and explode P95 rollout drift."
        ),
        "expectedVerdict": "BLOCK",
        "bisectCommand": (
            "rollout-ops eval-gate --scenario fp8_vae_outlier --compare ckpt-140k..ckpt-142k "
            "--override vae.dtype=bf16 --seeds 3,7,14,19,25,31,37,42,46"
        ),
    },
    {
        "id": "bf16_vae_fix",
        "candidateId": "ckpt-143k",
        "baselineId": "ckpt-140k",
        "title": "BF16 Tokenizer Override + FP8 DiT",
        "shortTitle": "ckpt-143k (BF16 VAE Fix)",
        "commitSha": "3e8d7b0",
        "configSummary": "BF16 video tokenizer & VAE layers + FP8 DiT backbone + FlashAttention-4",
        "description": (
            "Pins the video tokenizer and VAE decoder to BF16 while retaining FP8 on DiT blocks. "
            "Eliminates activation-outlier tail drift, improves policy success slightly, and cuts "
            "per-step rollout latency by 21%."
        ),
        "expectedVerdict": "PROMOTE",
        "bisectCommand": "rollout-ops eval-gate --scenario bf16_vae_fix --promote ckpt-143k",
    },
    {
        "id": "cp_seam_regression",
        "candidateId": "ckpt-144k",
        "baselineId": "ckpt-140k",
        "title": "Megatron-Core CP Chunk-Seam Regression",
        "shortTitle": "ckpt-144k (CP Seam Bug)",
        "commitSha": "c17b905",
        "configSummary": "Context-Parallel (CP=4) temporal chunk overlap off-by-one at t=16,32,48",
        "description": (
            "Introduces subtle temporal boundary discontinuities at 16-frame context-parallel "
            "chunk seams on high-contact manipulation and assembly rollouts, causing physics "
            "contact penetration violations on 10 of 48 seeds."
        ),
        "expectedVerdict": "BLOCK",
        "bisectCommand": (
            "git bisect run rollout-ops eval-gate --scenario cp_seam_regression "
            "--suite 'Multi-Contact Assembly' --check-seam-steps 16,32,48"
        ),
    },
    {
        "id": "hw_trace_divergence",
        "candidateId": "ckpt-145k",
        "baselineId": "ckpt-140k",
        "title": "High-Gain Policy Distillation",
        "shortTitle": "ckpt-145k (HW Drift Warn)",
        "commitSha": "6a51e2f",
        "configSummary": "4-step distilled rollout sampler + aggressive closed-loop reward shaping",
        "description": (
            "Boosts overall policy task success by +6.2 pp and cuts latency, but shifts 4 "
            "high-velocity cornering and bipedal seeds slightly off real-hardware telemetry "
            "traces—triggering a human visual review warning rather than a silent merge."
        ),
        "expectedVerdict": "WARN",
        "bisectCommand": (
            "rollout-ops eval-gate --scenario hw_trace_divergence --inspect-seeds 11,22,34,45 "
            "--compare-hw-trace"
        ),
    },
]


def _r3(v: float) -> float:
    return math.floor(v * 1000.0 + 0.5) / 1000.0


def _r4(v: float) -> float:
    return math.floor(v * 10000.0 + 0.5) / 10000.0


def _r2(v: float) -> float:
    return math.floor(v * 100.0 + 0.5) / 100.0


def _mean(vals: List[float]) -> float:
    return sum(vals) / max(1, len(vals))


def _quantile(vals: List[float], q: float) -> float:
    s = sorted(vals)
    if not s:
        return 0.0
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _erfc_as(x: float) -> float:
    """Abramowitz & Stegun 7.1.26 erfc approximation identical in Python and TypeScript."""
    z = abs(x)
    t = 1.0 / (1.0 + 0.5 * z)
    poly = (
        -1.26551223
        + t
        * (
            1.00002368
            + t
            * (
                0.37409196
                + t
                * (
                    0.09678418
                    + t
                    * (
                        -0.18628806
                        + t
                        * (
                            0.27886807
                            + t
                            * (
                                -1.13520398
                                + t
                                * (1.48851587 + t * (-0.82215223 + t * 0.17087277))
                            )
                        )
                    )
                )
            )
        )
    )
    ans = t * math.exp(-z * z + poly)
    return ans if x >= 0.0 else 2.0 - ans


def wasserstein_1d(a: List[float], b: List[float]) -> float:
    sa = sorted(a)
    sb = sorted(b)
    n = min(len(sa), len(sb))
    if n == 0:
        return 0.0
    return sum(abs(sa[i] - sb[i]) for i in range(n)) / n


def ks_two_sample(a: List[float], b: List[float]) -> Tuple[float, float]:
    sa = sorted(a)
    sb = sorted(b)
    na, nb = len(sa), len(sb)
    if na == 0 or nb == 0:
        return 0.0, 1.0
    i = 0
    j = 0
    d = 0.0
    while i < na and j < nb:
        if sa[i] < sb[j]:
            val = sa[i]
            while i < na and sa[i] == val:
                i += 1
        elif sb[j] < sa[i]:
            val = sb[j]
            while j < nb and sb[j] == val:
                j += 1
        else:
            val = sa[i]
            while i < na and sa[i] == val:
                i += 1
            while j < nb and sb[j] == val:
                j += 1
        diff = abs((i / na) - (j / nb))
        if diff > d:
            d = diff

    n_eff = (na * nb) / (na + nb)
    sqrt_n = math.sqrt(n_eff)
    lam = (sqrt_n + 0.12 + 0.11 / sqrt_n) * d
    if lam <= 1e-8:
        return d, 1.0
    total = 0.0
    for k in range(1, 101):
        term = math.exp(-2.0 * k * k * lam * lam)
        total += term if (k % 2 == 1) else -term
        if term < 1e-12:
            break
    p = max(0.0, min(1.0, 2.0 * total))
    return d, p


def mann_whitney_u(a: List[float], b: List[float]) -> Tuple[float, float]:
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return 0.0, 1.0
    combined: List[Tuple[float, int]] = [(v, 0) for v in a] + [(v, 1) for v in b]
    combined.sort(key=lambda x: x[0])

    rank_sum_a = 0.0
    tie_corr = 0.0
    idx = 0
    n_tot = na + nb
    while idx < n_tot:
        end = idx + 1
        while end < n_tot and combined[end][0] == combined[idx][0]:
            end += 1
        count = end - idx
        avg_rank = (idx + 1 + end) / 2.0
        for k in range(idx, end):
            if combined[k][1] == 0:
                rank_sum_a += avg_rank
        if count > 1:
            tie_corr += (count**3 - count)
        idx = end

    u_a = rank_sum_a - na * (na + 1) / 2.0
    u_b = na * nb - u_a
    u = min(u_a, u_b)
    mu = na * nb / 2.0
    denom = n_tot * (n_tot - 1)
    sigma_sq = (na * nb / 12.0) * ((n_tot + 1.0) - (tie_corr / denom if denom > 0 else 0.0))
    if sigma_sq <= 1e-12:
        return u, 1.0
    z = (abs(u_a - mu) - 0.5) / math.sqrt(sigma_sq)
    z = max(0.0, z)
    p = min(1.0, max(0.0, _erfc_as(z / math.sqrt(2.0))))
    return u, p


def bootstrap_delta_ci(
    base_vals: List[float],
    cand_vals: List[float],
    stat_fn: Callable[[List[float]], float],
    resamples: int = 1000,
    seed: int = 9001,
) -> Dict[str, float]:
    n = len(base_vals)
    point = stat_fn(cand_vals) - stat_fn(base_vals)
    rng = SeededRng(seed)
    deltas: List[float] = []
    for _ in range(resamples):
        b_sample: List[float] = []
        c_sample: List[float] = []
        for _ in range(n):
            idx = rng.rand_int(0, n)
            b_sample.append(base_vals[idx])
            c_sample.append(cand_vals[idx])
        deltas.append(stat_fn(c_sample) - stat_fn(b_sample))
    deltas.sort()
    return {
        "pointEstimate": _r4(point),
        "ciLow": _r4(_quantile(deltas, 0.025)),
        "ciHigh": _r4(_quantile(deltas, 0.975)),
    }


def _get_scenario_meta(scenario_id: str) -> Dict[str, Any]:
    for sc in EVAL_SCENARIOS:
        if sc["id"] == scenario_id:
            return sc
    return EVAL_SCENARIOS[0]


def evaluate_scenario(
    scenario_id: str = "fp8_vae_outlier",
    thresholds: Dict[str, float] | None = None,
) -> Dict[str, Any]:
    meta = _get_scenario_meta(scenario_id)
    th = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        th.update(thresholds)

    rng = SeededRng(4200 + sum(ord(c) for c in meta["id"]))
    num_seeds = 48
    horizon_steps = list(range(0, 61, 2))  # 31 points: 0..60 step 2

    fp8_tail_indices = {3, 7, 14, 19, 25, 31, 37, 42, 46}
    cp_seam_indices = {1, 5, 9, 13, 21, 27, 36, 39, 41, 44}
    hw_warn_indices = {8, 11, 22, 34, 45}

    base_final_drifts: List[float] = []
    cand_final_drifts: List[float] = []
    base_successes: List[float] = []
    cand_successes: List[float] = []
    base_contacts: List[int] = []
    cand_contacts: List[int] = []
    base_latencies: List[float] = []
    cand_latencies: List[float] = []
    cand_vae_peaks: List[float] = []

    base_horizon_matrix: List[List[float]] = [[] for _ in horizon_steps]
    cand_horizon_matrix: List[List[float]] = [[] for _ in horizon_steps]
    seed_records: List[Dict[str, Any]] = []

    for i in range(num_seeds):
        suite = SUITES[i // 12]
        suite_base_scale = [0.165, 0.195, 0.210, 0.178][i // 12]
        base_drift = max(0.065, suite_base_scale + rng.normal(0.0, 0.028))
        base_succ = 1.0 if (base_drift < 0.228 and rng.next() < 0.94) else 0.0
        base_contact = 1 if (base_drift > 0.235 and rng.next() < 0.55) else 0
        base_lat = 42.0 + rng.normal(0.0, 2.2)

        cand_drift = max(0.055, base_drift + rng.normal(-0.004, 0.011))
        cand_succ = base_succ
        cand_contact = base_contact
        cand_lat = base_lat
        vae_peak = 1.15 + abs(rng.normal(0.0, 0.22))
        failure_tag = "none"
        worst_step = 56

        if meta["id"] == "fp8_vae_outlier":
            cand_lat = 34.0 + rng.normal(0.0, 1.9)
            if i in fp8_tail_indices:
                # Severe tail drift after step 34 while non-tail seeds remain healthy;
                # most tail seeds still stumble into the coarse goal zone so mean success looks fine!
                extra = 0.155 + abs(rng.normal(0.035, 0.025))
                cand_drift = base_drift + extra
                vae_peak = 6.8 + abs(rng.normal(1.6, 0.6))
                cand_contact = 1
                cand_succ = 0.0 if (i == 7) else base_succ
                failure_tag = "fp8_vae_outlier"
                worst_step = 48 + (i % 11)
            else:
                # Non-tail seeds improve marginally, keeping mean drift & mean success deceptive!
                cand_drift = max(0.055, base_drift - 0.008 + rng.normal(0.0, 0.007))
                if base_succ == 0.0 and i in {2, 16}:
                    cand_succ = 1.0

        elif meta["id"] == "bf16_vae_fix":
            cand_lat = 33.2 + rng.normal(0.0, 1.8)
            cand_drift = max(0.055, base_drift - 0.005 + rng.normal(0.0, 0.009))
            vae_peak = 1.12 + abs(rng.normal(0.0, 0.18))
            if base_succ == 0.0 and i in {4, 28}:
                cand_succ = 1.0
            if base_contact == 1 and i % 3 == 0:
                cand_contact = 0

        elif meta["id"] == "cp_seam_regression":
            cand_lat = 39.5 + rng.normal(0.0, 2.0)
            if i in cp_seam_indices:
                cand_drift = base_drift + 0.125 + abs(rng.normal(0.028, 0.02))
                cand_contact = 1
                cand_succ = 0.0
                failure_tag = "cp_chunk_seam"
                worst_step = 32 if (i % 2 == 0) else 48
            else:
                cand_drift = max(0.058, base_drift - 0.002 + rng.normal(0.0, 0.008))

        elif meta["id"] == "hw_trace_divergence":
            cand_lat = 36.8 + rng.normal(0.0, 1.9)
            if i in hw_warn_indices:
                cand_drift = base_drift + 0.068 + abs(rng.normal(0.010, 0.007))
                cand_contact = 1 if i in {22, 45} else base_contact
                failure_tag = "hw_corner_drift"
                worst_step = 44 + (i % 10)
            else:
                cand_drift = max(0.055, base_drift - 0.009 + rng.normal(0.0, 0.008))
                if base_succ == 0.0 and i in {4, 15, 29}:
                    cand_succ = 1.0

        # Build horizon curve samples for this seed
        for h_idx, step in enumerate(horizon_steps):
            frac = step / 60.0
            b_at_t = base_drift * (0.12 + 0.88 * (frac**1.35))
            if failure_tag == "fp8_vae_outlier":
                spike = 0.0 if step < 34 else ((step - 34) / 26.0) ** 1.45 * (cand_drift - base_drift)
                c_at_t = b_at_t + spike
            elif failure_tag == "cp_chunk_seam":
                seam_bump = 0.0
                for s_mark in (16, 32, 48):
                    if step >= s_mark:
                        seam_bump += (cand_drift - base_drift) * 0.34
                c_at_t = b_at_t + seam_bump
            elif failure_tag == "hw_corner_drift":
                corner = 0.0 if step < 28 else ((step - 28) / 32.0) ** 1.2 * (cand_drift - base_drift)
                c_at_t = b_at_t + corner
            else:
                c_at_t = cand_drift * (0.12 + 0.88 * (frac**1.35))

            base_horizon_matrix[h_idx].append(b_at_t)
            cand_horizon_matrix[h_idx].append(c_at_t)

        base_final_drifts.append(base_drift)
        cand_final_drifts.append(cand_drift)
        base_successes.append(base_succ * 100.0)
        cand_successes.append(cand_succ * 100.0)
        base_contacts.append(base_contact)
        cand_contacts.append(cand_contact)
        base_latencies.append(base_lat)
        cand_latencies.append(cand_lat)
        cand_vae_peaks.append(vae_peak)

        seed_records.append(
            {
                "seedId": f"seed-{i:02d}",
                "seedIndex": i,
                "suite": suite,
                "baseFinalDriftM": _r4(base_drift),
                "candFinalDriftM": _r4(cand_drift),
                "driftDeltaM": _r4(cand_drift - base_drift),
                "baseSuccess": base_succ > 0.5,
                "candSuccess": cand_succ > 0.5,
                "candContactViolations": cand_contact,
                "vaeOutlierPeak": _r2(vae_peak),
                "failureTag": failure_tag,
                "worstStep": worst_step,
            }
        )

    # Statistical tests
    w1 = wasserstein_1d(base_final_drifts, cand_final_drifts)
    ks_d, ks_p = ks_two_sample(base_final_drifts, cand_final_drifts)
    _, mw_p = mann_whitney_u(base_final_drifts, cand_final_drifts)

    delta_mean = bootstrap_delta_ci(base_final_drifts, cand_final_drifts, _mean, 1000, 9001)
    delta_p95 = bootstrap_delta_ci(
        base_final_drifts, cand_final_drifts, lambda arr: _quantile(arr, 0.95), 1000, 9002
    )
    delta_succ = bootstrap_delta_ci(base_successes, cand_successes, _mean, 1000, 9003)

    base_contact_rate = (sum(base_contacts) / num_seeds) * 100.0
    cand_contact_rate = (sum(cand_contacts) / num_seeds) * 100.0
    delta_contact_rate = cand_contact_rate - base_contact_rate

    # Gate decision logic
    block_reasons: List[str] = []
    warn_reasons: List[str] = []

    if delta_p95["pointEstimate"] > th["maxDeltaP95DriftM"] or delta_p95["ciLow"] > 0.04:
        block_reasons.append(
            f"P95 rollout drift regressed by +{delta_p95['pointEstimate']:.3f}m "
            f"(95% CI [{delta_p95['ciLow']:+.3f}, {delta_p95['ciHigh']:+.3f}]m > +{th['maxDeltaP95DriftM']:.3f}m budget)"
        )
    elif delta_p95["pointEstimate"] > th["warnDeltaP95DriftM"]:
        warn_reasons.append(
            f"P95 rollout drift shifted by +{delta_p95['pointEstimate']:.3f}m "
            f"(exceeds +{th['warnDeltaP95DriftM']:.3f}m review band)"
        )

    if w1 > th["maxWassersteinM"]:
        block_reasons.append(
            f"Wasserstein-1 drift distance {w1:.4f}m exceeds {th['maxWassersteinM']:.3f}m distribution budget"
        )
    elif w1 > th["warnWassersteinM"]:
        warn_reasons.append(
            f"Wasserstein-1 drift distance {w1:.4f}m exceeds {th['warnWassersteinM']:.3f}m watch band"
        )

    if delta_succ["pointEstimate"] < th["minDeltaSuccessPct"]:
        block_reasons.append(
            f"Policy success rate dropped {delta_succ['pointEstimate']:+.1f} pp "
            f"(below {th['minDeltaSuccessPct']:+.1f} pp floor)"
        )

    if delta_contact_rate > th["maxDeltaContactRatePct"]:
        block_reasons.append(
            f"Contact violation rate rose +{delta_contact_rate:.1f} pp "
            f"(above +{th['maxDeltaContactRatePct']:.1f} pp ceiling)"
        )
    elif delta_contact_rate > th["warnDeltaContactRatePct"]:
        warn_reasons.append(
            f"Contact violation rate rose +{delta_contact_rate:.1f} pp "
            f"(above +{th['warnDeltaContactRatePct']:.1f} pp review band)"
        )

    if block_reasons:
        verdict = "BLOCK"
        reasons = block_reasons + warn_reasons
    elif warn_reasons:
        verdict = "WARN"
        reasons = warn_reasons
    else:
        verdict = "PROMOTE"
        reasons = [
            f"Distributional parity confirmed (P95 delta {delta_p95['pointEstimate']:+.3f}m, "
            f"W1={w1:.4f}m, KS p={ks_p:.3f}); safe to promote."
        ]

    # Compare against naive mean-only gate
    naive_pass = delta_mean["pointEstimate"] <= 0.05 and delta_succ["pointEstimate"] >= th["minDeltaSuccessPct"]
    naive_verdict = "PASS" if naive_pass else "FAIL"
    naive_missed = naive_verdict == "PASS" and verdict == "BLOCK"

    # Per-suite breakdown
    suite_breakdown: List[Dict[str, Any]] = []
    for s_idx, suite in enumerate(SUITES):
        lo = s_idx * 12
        hi = lo + 12
        sb_d = base_final_drifts[lo:hi]
        sc_d = cand_final_drifts[lo:hi]
        sb_s = base_successes[lo:hi]
        sc_s = cand_successes[lo:hi]
        suite_breakdown.append(
            {
                "suite": suite,
                "baseP95DriftM": _r4(_quantile(sb_d, 0.95)),
                "candP95DriftM": _r4(_quantile(sc_d, 0.95)),
                "baseSuccessPct": _r2(_mean(sb_s)),
                "candSuccessPct": _r2(_mean(sc_s)),
                "candContactCount": sum(cand_contacts[lo:hi]),
            }
        )

    # Horizon curve
    horizon_curve: List[Dict[str, float]] = []
    for h_idx, step in enumerate(horizon_steps):
        b_col = base_horizon_matrix[h_idx]
        c_col = cand_horizon_matrix[h_idx]
        horizon_curve.append(
            {
                "step": step,
                "baseP50": _r4(_quantile(b_col, 0.50)),
                "baseP95": _r4(_quantile(b_col, 0.95)),
                "candP10": _r4(_quantile(c_col, 0.10)),
                "candP50": _r4(_quantile(c_col, 0.50)),
                "candP95": _r4(_quantile(c_col, 0.95)),
            }
        )

    seed_records.sort(key=lambda r: (-r["driftDeltaM"], r["seedIndex"]))

    return {
        "scenarioId": meta["id"],
        "candidateId": meta["candidateId"],
        "baselineId": meta["baselineId"],
        "title": meta["title"],
        "commitSha": meta["commitSha"],
        "configSummary": meta["configSummary"],
        "description": meta["description"],
        "verdict": verdict,
        "naiveMeanVerdict": naive_verdict,
        "naiveMeanMissedRegression": naive_missed,
        "reasons": reasons,
        "bisectCommand": meta["bisectCommand"],
        "summary": {
            "baseMeanDriftM": _r4(_mean(base_final_drifts)),
            "candMeanDriftM": _r4(_mean(cand_final_drifts)),
            "baseP50DriftM": _r4(_quantile(base_final_drifts, 0.50)),
            "candP50DriftM": _r4(_quantile(cand_final_drifts, 0.50)),
            "baseP90DriftM": _r4(_quantile(base_final_drifts, 0.90)),
            "candP90DriftM": _r4(_quantile(cand_final_drifts, 0.90)),
            "baseP95DriftM": _r4(_quantile(base_final_drifts, 0.95)),
            "candP95DriftM": _r4(_quantile(cand_final_drifts, 0.95)),
            "basePolicySuccessPct": _r2(_mean(base_successes)),
            "candPolicySuccessPct": _r2(_mean(cand_successes)),
            "baseContactViolationPct": _r2(base_contact_rate),
            "candContactViolationPct": _r2(cand_contact_rate),
            "baseStepLatencyMs": _r2(_mean(base_latencies)),
            "candStepLatencyMs": _r2(_mean(cand_latencies)),
            "vaeOutlierRatePct": _r2(
                (sum(1 for v in cand_vae_peaks if v > 4.5) / num_seeds) * 100.0
            ),
        },
        "stats": {
            "deltaMeanDrift": delta_mean,
            "deltaP95Drift": delta_p95,
            "deltaSuccessPct": delta_succ,
            "wasserstein1M": _r4(w1),
            "ksStatistic": _r4(ks_d),
            "ksPValue": _r4(ks_p),
            "mannWhitneyPValue": _r4(mw_p),
        },
        "suiteBreakdown": suite_breakdown,
        "horizonCurve": horizon_curve,
        "seeds": seed_records,
    }


def format_markdown_report(result: Dict[str, Any]) -> str:
    s = result["summary"]
    st = result["stats"]
    lines = [
        f"## Rollout Ops CI Checkpoint Gate: `{result['candidateId']}` vs `{result['baselineId']}`",
        "",
        f"- **Verdict:** `{result['verdict']}` (Naive mean gate: `{result['naiveMeanVerdict']}`)",
        f"- **Scenario:** {result['title']} (`{result['commitSha']}`)",
        f"- **Config:** {result['configSummary']}",
        "",
        "| Metric | Baseline | Candidate | Delta / Stat |",
        "|---|---:|---:|---:|",
        f"| Mean Horizon Drift (m) | {s['baseMeanDriftM']:.4f} | {s['candMeanDriftM']:.4f} | {st['deltaMeanDrift']['pointEstimate']:+.4f} (95% CI [{st['deltaMeanDrift']['ciLow']:+.4f}, {st['deltaMeanDrift']['ciHigh']:+.4f}]) |",
        f"| P95 Horizon Drift (m) | {s['baseP95DriftM']:.4f} | {s['candP95DriftM']:.4f} | {st['deltaP95Drift']['pointEstimate']:+.4f} (95% CI [{st['deltaP95Drift']['ciLow']:+.4f}, {st['deltaP95Drift']['ciHigh']:+.4f}]) |",
        f"| Policy Success Rate (%) | {s['basePolicySuccessPct']:.2f}% | {s['candPolicySuccessPct']:.2f}% | {st['deltaSuccessPct']['pointEstimate']:+.2f} pp |",
        f"| Contact Violation Rate (%) | {s['baseContactViolationPct']:.2f}% | {s['candContactViolationPct']:.2f}% | {s['candContactViolationPct'] - s['baseContactViolationPct']:+.2f} pp |",
        f"| Mean Step Latency (ms) | {s['baseStepLatencyMs']:.2f} | {s['candStepLatencyMs']:.2f} | {s['candStepLatencyMs'] - s['baseStepLatencyMs']:+.2f} ms |",
        f"| Distributional Tests | — | — | W1={st['wasserstein1M']:.4f}m, KS D={st['ksStatistic']:.4f} (p={st['ksPValue']:.4f}), MW p={st['mannWhitneyPValue']:.4f} |",
        "",
        "### Gate Reasons",
    ]
    for r in result["reasons"]:
        lines.append(f"- {r}")
    lines.extend(["", "### Worst Tail Seeds"])
    for seed in result["seeds"][:5]:
        lines.append(
            f"- `{seed['seedId']}` ({seed['suite']}): {seed['baseFinalDriftM']:.3f}m -> {seed['candFinalDriftM']:.3f}m "
            f"(delta {seed['driftDeltaM']:+.3f}m, tag `{seed['failureTag']}`)"
        )
    lines.extend(["", "### Reproduce / Bisect", "```bash", result["bisectCommand"], "```"])
    return "\n".join(lines)
